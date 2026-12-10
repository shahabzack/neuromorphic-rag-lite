"""Online STDP, Multistate MRAM-8, Inhibitory Synapses, Quarantine Tier, Snapshots & Consolidation (SQLite WAL, v0.3.0).

Supports:
  1. ``float`` & ``mram_multistate`` plasticity modes (8-state hysteresis inspired by Nature Comm. Eng. Dec 2026).
  2. Inhibitory synapses (negative weights down to -1.0) + ``supersede(old_id, new_id)`` + temporal decay.
  3. External Quarantine Tier (``trust_tier='external_quarantine'``) with strict ``max_drift=0.08`` per update.
  4. Atomic WAL-safe ``snapshot(label)`` & reverse ``rollback(label)`` via ``sqlite3.Connection.backup()``.
  5. Offline ``consolidate()`` sleep cycle (homeostasis + decay + dead-edge pruning + quarantine promotion).
  6. Versioned SQLite migrations via ``PRAGMA user_version`` (= 3) + thread-safe ``RLock``.
"""

from __future__ import annotations

import json
import math
import sqlite3
import threading
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Literal, Optional, Sequence, Tuple

PlasticityMode = Literal["float", "mram_multistate"]
TrustTier = Literal["trusted", "external_quarantine", "admin_sovereign"]
SCHEMA_VERSION = 3


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class WeightChange:
    """Audit record of a single synaptic weight update."""

    src_id: str
    dst_id: str
    old_weight: float
    new_weight: float
    delta: float
    plasticity_mode: str
    state_index: Optional[int] = None
    drift_capped: bool = False


@dataclass
class ReinforceReport:
    """Summary of an online STDP reinforcement step."""

    trace_id: str
    reward: float
    plasticity_mode: str
    updated_synapses: List[WeightChange]
    agent_id: str = "default"


@dataclass
class HomeostasisReport:
    """Summary of a biological homeostatic synaptic scaling pass."""

    scaled_synapses: int
    mean_before: float
    mean_after: float
    max_before: float
    max_after: float
    target_mean: float
    plasticity_mode: str


@dataclass
class ConsolidationReport:
    """Summary of an offline memory consolidation (sleep) pass."""

    homeostasis_scaled: int
    decayed_synapses: int
    pruned_synapses: int
    promoted_from_quarantine: List[str] = field(default_factory=list)


class STDPPlasticityStore:
    """Thread-safe persistent SQLite WAL synaptic graph (v0.3.0)."""

    def __init__(
        self,
        db_path: str | Path = ":memory:",
        plasticity_mode: PlasticityMode = "mram_multistate",
        memristive_levels: int = 8,
        learning_rate: float = 0.085,
        w_min: float = 0.08,
        w_max: float = 0.98,
        w_inhib_min: float = -1.0,
        homeostatic_target: float = 0.55,
        quarantine_max_drift: float = 0.08,
    ) -> None:
        self.db_path = str(db_path)
        self.plasticity_mode: PlasticityMode = plasticity_mode
        self.memristive_levels = max(2, int(memristive_levels))
        self.learning_rate = float(learning_rate)
        self.w_min = float(w_min)
        self.w_max = float(w_max)
        self.w_inhib_min = float(w_inhib_min)
        self.homeostatic_target = float(homeostatic_target)
        self.quarantine_max_drift = float(quarantine_max_drift)
        self._lock = threading.RLock()
        self._mem_snapshots: Dict[str, sqlite3.Connection] = {}

        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)

        self._conn = sqlite3.connect(self.db_path, check_same_thread=False, timeout=15.0)
        self._conn.row_factory = sqlite3.Row
        if self.db_path != ":memory:":
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA synchronous=NORMAL;")
            self._conn.execute("PRAGMA busy_timeout=10000;")
        self._init_and_migrate_schema()
        self._seed_route_nodes()

    def _init_and_migrate_schema(self) -> None:
        with self._lock:
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS neuro_nodes (
                    id TEXT PRIMARY KEY,
                    node_type TEXT NOT NULL,
                    label TEXT NOT NULL,
                    keywords TEXT NOT NULL DEFAULT '[]',
                    potential REAL NOT NULL DEFAULT 0.0,
                    threshold REAL NOT NULL DEFAULT 0.50,
                    leak_rate REAL NOT NULL DEFAULT 0.08,
                    fire_count INTEGER NOT NULL DEFAULT 0,
                    last_fired_at TEXT NOT NULL DEFAULT '',
                    trust_tier TEXT NOT NULL DEFAULT 'trusted',
                    superseded_by TEXT NOT NULL DEFAULT '',
                    decay_factor REAL NOT NULL DEFAULT 1.0,
                    quarantine_hits INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL DEFAULT ''
                );

                CREATE TABLE IF NOT EXISTS neuro_synapses (
                    src_id TEXT NOT NULL,
                    dst_id TEXT NOT NULL,
                    weight REAL NOT NULL DEFAULT 0.45,
                    accumulator REAL NOT NULL DEFAULT 0.0,
                    plasticity_count INTEGER NOT NULL DEFAULT 0,
                    last_agent_id TEXT NOT NULL DEFAULT 'default',
                    is_inhibitory INTEGER NOT NULL DEFAULT 0,
                    last_stdp_at TEXT NOT NULL,
                    PRIMARY KEY (src_id, dst_id)
                );

                CREATE TABLE IF NOT EXISTS spike_traces (
                    trace_id TEXT PRIMARY KEY,
                    query TEXT NOT NULL,
                    route TEXT NOT NULL,
                    fired_node_ids TEXT NOT NULL,
                    doc_ids TEXT NOT NULL,
                    routing_ms REAL NOT NULL DEFAULT 0.0,
                    reward REAL,
                    agent_id TEXT NOT NULL DEFAULT 'default',
                    confidence TEXT NOT NULL DEFAULT 'medium',
                    coherence_r REAL NOT NULL DEFAULT 0.0,
                    rank_gap REAL NOT NULL DEFAULT 0.0,
                    recommended_action TEXT NOT NULL DEFAULT 'answer_direct',
                    created_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_syn_src ON neuro_synapses(src_id);
                CREATE INDEX IF NOT EXISTS idx_syn_dst ON neuro_synapses(dst_id);
                """
            )
            cur_ver = int(self._conn.execute("PRAGMA user_version;").fetchone()[0])
            if cur_ver < SCHEMA_VERSION:
                node_cols = {r[1] for r in self._conn.execute("PRAGMA table_info(neuro_nodes)").fetchall()}
                for col, ddl in (
                    ("trust_tier", "TEXT NOT NULL DEFAULT 'trusted'"),
                    ("superseded_by", "TEXT NOT NULL DEFAULT ''"),
                    ("decay_factor", "REAL NOT NULL DEFAULT 1.0"),
                    ("quarantine_hits", "INTEGER NOT NULL DEFAULT 0"),
                    ("created_at", "TEXT NOT NULL DEFAULT ''"),
                ):
                    if col not in node_cols:
                        self._conn.execute(f"ALTER TABLE neuro_nodes ADD COLUMN {col} {ddl}")

                syn_cols = {r[1] for r in self._conn.execute("PRAGMA table_info(neuro_synapses)").fetchall()}
                for col, ddl in (
                    ("last_agent_id", "TEXT NOT NULL DEFAULT 'default'"),
                    ("is_inhibitory", "INTEGER NOT NULL DEFAULT 0"),
                ):
                    if col not in syn_cols:
                        self._conn.execute(f"ALTER TABLE neuro_synapses ADD COLUMN {col} {ddl}")

                tr_cols = {r[1] for r in self._conn.execute("PRAGMA table_info(spike_traces)").fetchall()}
                for col, ddl in (
                    ("agent_id", "TEXT NOT NULL DEFAULT 'default'"),
                    ("confidence", "TEXT NOT NULL DEFAULT 'medium'"),
                    ("coherence_r", "REAL NOT NULL DEFAULT 0.0"),
                    ("rank_gap", "REAL NOT NULL DEFAULT 0.0"),
                    ("recommended_action", "TEXT NOT NULL DEFAULT 'answer_direct'"),
                ):
                    if col not in tr_cols:
                        self._conn.execute(f"ALTER TABLE spike_traces ADD COLUMN {col} {ddl}")

                self._conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION};")
            self._conn.commit()

    def schema_version(self) -> int:
        with self._lock:
            return int(self._conn.execute("PRAGMA user_version;").fetchone()[0])

    def _seed_route_nodes(self) -> None:
        from .lif_encoder import ROUTE_PROFILES

        for route_name, kws in ROUTE_PROFILES.items():
            self.upsert_node(
                node_id=f"route:{route_name}",
                node_type="route",
                label=route_name,
                keywords=list(kws),
                threshold=0.45,
            )

    def mram_states(self) -> List[float]:
        """Return discrete excitatory conductance states for multistate MRAM synapses."""
        step = (self.w_max - self.w_min) / float(self.memristive_levels - 1)
        return [round(self.w_min + i * step, 4) for i in range(self.memristive_levels)]

    def quantize_to_mram(self, weight: float) -> Tuple[float, int]:
        """Snap an excitatory weight to the nearest discrete MRAM conductance state."""
        states = self.mram_states()
        clamped = max(self.w_min, min(self.w_max, float(weight)))
        best_idx = min(range(len(states)), key=lambda i: abs(states[i] - clamped))
        return states[best_idx], best_idx

    def upsert_node(
        self,
        node_id: str,
        node_type: str,
        label: str,
        keywords: Sequence[str],
        threshold: float = 0.50,
        trust_tier: TrustTier = "trusted",
    ) -> None:
        kw_json = json.dumps(sorted(set(k.lower() for k in keywords if k)), ensure_ascii=False)
        now = _utc_now()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO neuro_nodes (id, node_type, label, keywords, threshold, trust_tier, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    label=excluded.label,
                    keywords=excluded.keywords,
                    threshold=excluded.threshold
                """,
                (node_id, node_type, label, kw_json, float(threshold), str(trust_tier), now),
            )
            self._conn.commit()

    def upsert_synapse(
        self,
        src_id: str,
        dst_id: str,
        weight: float = 0.45,
        is_inhibitory: bool = False,
    ) -> None:
        if src_id == dst_id:
            return
        inhib = bool(is_inhibitory or weight < 0.0)
        if inhib:
            w = round(max(self.w_inhib_min, min(-0.05, float(weight))), 4)
        else:
            w = max(self.w_min, min(self.w_max, float(weight)))
            if self.plasticity_mode == "mram_multistate":
                w, _ = self.quantize_to_mram(w)
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO neuro_synapses (src_id, dst_id, weight, accumulator, plasticity_count, is_inhibitory, last_stdp_at)
                VALUES (?, ?, ?, 0.0, 0, ?, ?)
                ON CONFLICT(src_id, dst_id) DO UPDATE SET
                    weight = CASE WHEN excluded.is_inhibitory = 1 THEN excluded.weight ELSE MAX(neuro_synapses.weight, excluded.weight) END,
                    is_inhibitory = excluded.is_inhibitory,
                    last_stdp_at = excluded.last_stdp_at
                """,
                (src_id, dst_id, w, 1 if inhib else 0, _utc_now()),
            )
            self._conn.commit()

    def supersede(
        self,
        old_doc_id: str,
        new_doc_id: str,
        reason: str = "",
        inhibitory_weight: float = -0.85,
        decay_factor: float = 0.25,
    ) -> Dict[str, object]:
        """Resolve contradiction by wiring inhibitory synapses against old_doc_id and applying decay."""
        old_node = f"doc:{old_doc_id}"
        new_node = f"doc:{new_doc_id}"
        inhib_w = round(max(self.w_inhib_min, min(-0.10, float(inhibitory_weight))), 4)
        dec = max(0.05, min(0.95, float(decay_factor)))
        now = _utc_now()
        with self._lock:
            self._conn.execute(
                "UPDATE neuro_nodes SET superseded_by = ?, decay_factor = ? WHERE id = ?",
                (new_doc_id, dec, old_node),
            )
            # Direct inhibitory synapse from newer fact -> outdated fact
            self._conn.execute(
                """
                INSERT INTO neuro_synapses (src_id, dst_id, weight, accumulator, plasticity_count, is_inhibitory, last_stdp_at)
                VALUES (?, ?, ?, 0.0, 1, 1, ?)
                ON CONFLICT(src_id, dst_id) DO UPDATE SET weight=excluded.weight, is_inhibitory=1, last_stdp_at=excluded.last_stdp_at
                """,
                (new_node, old_node, inhib_w, now),
            )
            # Convert incoming concept/route edges to old_node into inhibitory suppression edges
            in_rows = self._conn.execute(
                "SELECT src_id FROM neuro_synapses WHERE dst_id = ? AND src_id != ?",
                (old_node, new_node),
            ).fetchall()
            inhibited_edges = 1
            for r in in_rows:
                self._conn.execute(
                    "UPDATE neuro_synapses SET weight = ?, is_inhibitory = 1, last_stdp_at = ? WHERE src_id = ? AND dst_id = ?",
                    (round(inhib_w * 0.85, 4), now, r["src_id"], old_node),
                )
                inhibited_edges += 1
            # Boost incoming edges to new_node so new fact rises cleanly
            self._conn.execute(
                "UPDATE neuro_synapses SET weight = MIN(?, weight + 0.15), is_inhibitory = 0, last_stdp_at = ? WHERE dst_id = ? AND weight > 0",
                (self.w_max, now, new_node),
            )
            self._conn.commit()
        return {
            "old_doc_id": old_doc_id,
            "new_doc_id": new_doc_id,
            "inhibitory_weight": inhib_w,
            "decay_factor": dec,
            "inhibited_edges": inhibited_edges,
            "reason": reason,
        }

    def promote_from_quarantine(self, doc_id: str) -> bool:
        with self._lock:
            cur = self._conn.execute(
                "UPDATE neuro_nodes SET trust_tier = 'trusted' WHERE id = ? AND trust_tier = 'external_quarantine'",
                (f"doc:{doc_id}",),
            )
            self._conn.commit()
            return cur.rowcount > 0

    def get_all_nodes(self) -> List[Dict[str, object]]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM neuro_nodes").fetchall()
        out: List[Dict[str, object]] = []
        for r in rows:
            out.append(
                {
                    "id": r["id"],
                    "node_type": r["node_type"],
                    "label": r["label"],
                    "keywords": json.loads(r["keywords"] or "[]"),
                    "potential": float(r["potential"]),
                    "threshold": float(r["threshold"]),
                    "leak_rate": float(r["leak_rate"]),
                    "fire_count": int(r["fire_count"]),
                    "trust_tier": str(r["trust_tier"] or "trusted"),
                    "superseded_by": str(r["superseded_by"] or ""),
                    "decay_factor": float(r["decay_factor"] if r["decay_factor"] is not None else 1.0),
                }
            )
        return out

    def get_synapse_adjacency(self) -> Dict[str, List[Tuple[str, float]]]:
        with self._lock:
            rows = self._conn.execute("SELECT src_id, dst_id, weight FROM neuro_synapses").fetchall()
        adj: Dict[str, List[Tuple[str, float]]] = {}
        for r in rows:
            adj.setdefault(r["src_id"], []).append((r["dst_id"], float(r["weight"])))
        return adj

    def get_all_synapses(self) -> List[Dict[str, object]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT src_id, dst_id, weight, plasticity_count, is_inhibitory, last_agent_id, last_stdp_at "
                "FROM neuro_synapses ORDER BY weight DESC"
            ).fetchall()
        return [dict(r) for r in rows]

    def record_trace(
        self,
        query: str,
        route: str,
        fired_node_ids: Sequence[str],
        doc_ids: Sequence[str],
        routing_ms: float,
        agent_id: str = "default",
        confidence: str = "medium",
        coherence_r: float = 0.0,
        rank_gap: float = 0.0,
        recommended_action: str = "answer_direct",
    ) -> str:
        trace_id = f"tr_{uuid.uuid4().hex[:12]}"
        now = _utc_now()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO spike_traces (
                    trace_id, query, route, fired_node_ids, doc_ids, routing_ms,
                    agent_id, confidence, coherence_r, rank_gap, recommended_action, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    trace_id,
                    query,
                    route,
                    json.dumps(list(fired_node_ids)),
                    json.dumps(list(doc_ids)),
                    float(routing_ms),
                    str(agent_id or "default"),
                    str(confidence),
                    float(coherence_r),
                    float(rank_gap),
                    str(recommended_action),
                    now,
                ),
            )
            for nid in fired_node_ids:
                self._conn.execute(
                    "UPDATE neuro_nodes SET fire_count = fire_count + 1, last_fired_at = ? WHERE id = ?",
                    (now, nid),
                )
            self._conn.commit()
        return trace_id

    def reinforce(
        self,
        trace_id: str,
        reward: float,
        target_doc_id: Optional[str] = None,
        mode_override: Optional[PlasticityMode] = None,
        agent_id: Optional[str] = None,
    ) -> ReinforceReport:
        """Apply online STDP (LTP/LTD) with Quarantine max_drift=0.08 protection."""
        with self._lock:
            row = self._conn.execute("SELECT * FROM spike_traces WHERE trace_id = ?", (trace_id,)).fetchone()
            if row is None:
                raise KeyError(f"Unknown trace_id: {trace_id}")

            eff_agent = str(agent_id or row["agent_id"] or "default")
            mode: PlasticityMode = mode_override or self.plasticity_mode
            route_node = f"route:{row['route']}"
            fired_ids: List[str] = json.loads(row["fired_node_ids"])
            doc_ids: List[str] = json.loads(row["doc_ids"])
            if target_doc_id:
                doc_ids = [target_doc_id]

            pairs: List[Tuple[str, str, float]] = []
            concept_sources = [nid for nid in fired_ids if nid.startswith(("concept:", "route:"))]
            if route_node not in concept_sources:
                concept_sources.insert(0, route_node)

            for idx, did in enumerate(doc_ids):
                dst = f"doc:{did}"
                dt_factor = math.exp(-0.35 * idx)
                for src in concept_sources[:6]:
                    if src != dst:
                        pairs.append((src, dst, dt_factor))

            # Lookup trust_tier of target document nodes for Quarantine drift cap
            tier_map: Dict[str, str] = {}
            for did in doc_ids:
                nrow = self._conn.execute("SELECT trust_tier FROM neuro_nodes WHERE id = ?", (f"doc:{did}",)).fetchone()
                tier_map[f"doc:{did}"] = str(nrow["trust_tier"]) if nrow else "trusted"

            changes: List[WeightChange] = []
            now = _utc_now()
            step_size = (self.w_max - self.w_min) / float(self.memristive_levels - 1)
            mram_switch_threshold = step_size * 0.45

            for src, dst, dt_factor in pairs:
                srow = self._conn.execute(
                    "SELECT weight, accumulator, plasticity_count, is_inhibitory FROM neuro_synapses WHERE src_id=? AND dst_id=?",
                    (src, dst),
                ).fetchone()
                if srow is None:
                    init_w = 0.45
                    if mode == "mram_multistate":
                        init_w, _ = self.quantize_to_mram(init_w)
                    self._conn.execute(
                        "INSERT INTO neuro_synapses (src_id, dst_id, weight, accumulator, plasticity_count, is_inhibitory, last_stdp_at) "
                        "VALUES (?, ?, ?, 0.0, 0, 0, ?)",
                        (src, dst, init_w, now),
                    )
                    old_w, acc, pcount, is_inhib = init_w, 0.0, 0, 0
                else:
                    old_w = float(srow["weight"])
                    acc = float(srow["accumulator"])
                    pcount = int(srow["plasticity_count"])
                    is_inhib = int(srow["is_inhibitory"] or 0)

                if is_inhib or old_w < 0.0:
                    # Keep explicit inhibitory suppression edges intact
                    continue

                if reward >= 0:
                    raw_delta = self.learning_rate * float(reward) * dt_factor * (self.w_max - old_w + 0.25)
                else:
                    raw_delta = self.learning_rate * float(reward) * dt_factor * (old_w - self.w_min + 0.25)

                is_quarantined = tier_map.get(dst) == "external_quarantine"
                is_sovereign = tier_map.get(dst) == "admin_sovereign"
                if is_sovereign:
                    raw_delta *= 1.35
                drift_capped = False
                state_idx: Optional[int] = None

                if is_quarantined:
                    capped_delta = max(-self.quarantine_max_drift, min(self.quarantine_max_drift, raw_delta))
                    drift_capped = abs(capped_delta) < abs(raw_delta) or abs(raw_delta) > self.quarantine_max_drift
                    new_w = round(max(self.w_min, min(self.w_max, old_w + capped_delta)), 4)
                    acc = 0.0
                elif is_sovereign:
                    # Admin Sovereign Tier bypasses quarantine drift cap & applies direct authoritative update
                    new_w = round(max(self.w_min, min(self.w_max, old_w + raw_delta)), 4)
                    acc = 0.0
                elif mode == "mram_multistate":
                    acc = acc * 0.65 + raw_delta
                    if abs(acc) >= mram_switch_threshold:
                        proposed = max(self.w_min, min(self.w_max, old_w + acc))
                        new_w, state_idx = self.quantize_to_mram(proposed)
                        if new_w == old_w and abs(reward) >= 0.4:
                            states = self.mram_states()
                            _, cur_idx = self.quantize_to_mram(old_w)
                            next_idx = max(0, min(len(states) - 1, cur_idx + (1 if reward > 0 else -1)))
                            new_w, state_idx = states[next_idx], next_idx
                        acc = 0.0
                    else:
                        new_w, state_idx = self.quantize_to_mram(old_w)
                else:
                    new_w = round(max(self.w_min, min(self.w_max, old_w + raw_delta)), 4)
                    acc = 0.0

                self._conn.execute(
                    """
                    UPDATE neuro_synapses
                    SET weight = ?, accumulator = ?, plasticity_count = ?, last_agent_id = ?, last_stdp_at = ?
                    WHERE src_id = ? AND dst_id = ?
                    """,
                    (new_w, acc, pcount + 1, eff_agent, now, src, dst),
                )
                changes.append(
                    WeightChange(
                        src_id=src,
                        dst_id=dst,
                        old_weight=round(old_w, 4),
                        new_weight=round(new_w, 4),
                        delta=round(new_w - old_w, 4),
                        plasticity_mode="quarantine_capped" if is_quarantined else mode,
                        state_index=state_idx,
                        drift_capped=drift_capped or is_quarantined,
                    )
                )

            if reward > 0:
                for did in doc_ids:
                    if tier_map.get(f"doc:{did}") == "external_quarantine":
                        self._conn.execute(
                            "UPDATE neuro_nodes SET quarantine_hits = quarantine_hits + 1 WHERE id = ?",
                            (f"doc:{did}",),
                        )

            self._conn.execute("UPDATE spike_traces SET reward = ? WHERE trace_id = ?", (float(reward), trace_id))
            self._conn.commit()
            return ReinforceReport(
                trace_id=trace_id,
                reward=float(reward),
                plasticity_mode=mode,
                updated_synapses=changes,
                agent_id=eff_agent,
            )

    def apply_homeostasis(
        self,
        target_mean: Optional[float] = None,
        strength: float = 0.40,
    ) -> HomeostasisReport:
        """Biological multiplicative homeostatic scaling across excitatory synapses."""
        target = float(target_mean if target_mean is not None else self.homeostatic_target)
        alpha = max(0.05, min(1.0, float(strength)))
        with self._lock:
            rows = self._conn.execute(
                "SELECT src_id, dst_id, weight FROM neuro_synapses WHERE is_inhibitory = 0 AND weight > 0"
            ).fetchall()
            if not rows:
                return HomeostasisReport(0, 0.0, 0.0, 0.0, 0.0, target, self.plasticity_mode)

            weights_before = [float(r["weight"]) for r in rows]
            mean_before = sum(weights_before) / len(weights_before)
            max_before = max(weights_before)

            by_dst: Dict[str, List[Tuple[str, float]]] = {}
            for r in rows:
                by_dst.setdefault(str(r["dst_id"]), []).append((str(r["src_id"]), float(r["weight"])))

            scaled_count = 0
            new_weights: List[float] = []
            now = _utc_now()
            for dst, items in by_dst.items():
                dst_mean = sum(w for _, w in items) / len(items)
                scale = (target / dst_mean) if dst_mean > 1e-6 else 1.0
                blended_scale = 1.0 + alpha * (scale - 1.0)
                for src, old_w in items:
                    raw_new = max(self.w_min, min(self.w_max, old_w * blended_scale))
                    if self.plasticity_mode == "mram_multistate":
                        new_w, _ = self.quantize_to_mram(raw_new)
                    else:
                        new_w = round(raw_new, 4)
                    new_weights.append(new_w)
                    if abs(new_w - old_w) >= 1e-4:
                        self._conn.execute(
                            "UPDATE neuro_synapses SET weight = ?, last_stdp_at = ? WHERE src_id = ? AND dst_id = ?",
                            (new_w, now, src, dst),
                        )
                        scaled_count += 1
            self._conn.commit()
        return HomeostasisReport(
            scaled_synapses=scaled_count,
            mean_before=round(mean_before, 4),
            mean_after=round(sum(new_weights) / len(new_weights), 4),
            max_before=round(max_before, 4),
            max_after=round(max(new_weights), 4),
            target_mean=round(target, 4),
            plasticity_mode=self.plasticity_mode,
        )

    def consolidate(
        self,
        decay_rate: float = 0.03,
        prune_threshold: float = 0.05,
        promote_threshold: int = 2,
    ) -> ConsolidationReport:
        """Offline sleep/consolidation pass: homeostasis + leak decay + pruning + quarantine promotion."""
        hrep = self.apply_homeostasis()
        decayed = 0
        pruned = 0
        promoted: List[str] = []
        now = _utc_now()
        with self._lock:
            # Gentle temporal leak on unreinforced excitatory synapses
            rows = self._conn.execute(
                "SELECT src_id, dst_id, weight FROM neuro_synapses WHERE is_inhibitory = 0 AND plasticity_count = 0 AND weight > 0"
            ).fetchall()
            for r in rows:
                old_w = float(r["weight"])
                new_w = round(old_w * (1.0 - float(decay_rate)), 4)
                if new_w < float(prune_threshold):
                    self._conn.execute("DELETE FROM neuro_synapses WHERE src_id = ? AND dst_id = ?", (r["src_id"], r["dst_id"]))
                    pruned += 1
                elif abs(new_w - old_w) >= 1e-4:
                    self._conn.execute(
                        "UPDATE neuro_synapses SET weight = ?, last_stdp_at = ? WHERE src_id = ? AND dst_id = ?",
                        (max(self.w_min, new_w), now, r["src_id"], r["dst_id"]),
                    )
                    decayed += 1

            # Promote quarantine docs that earned repeated verified positive hits
            q_rows = self._conn.execute(
                "SELECT id FROM neuro_nodes WHERE trust_tier = 'external_quarantine' AND quarantine_hits >= ?",
                (int(promote_threshold),),
            ).fetchall()
            for r in q_rows:
                self._conn.execute("UPDATE neuro_nodes SET trust_tier = 'trusted' WHERE id = ?", (r["id"],))
                promoted.append(str(r["id"]).replace("doc:", "", 1))
            self._conn.commit()
        return ConsolidationReport(
            homeostasis_scaled=hrep.scaled_synapses,
            decayed_synapses=decayed,
            pruned_synapses=pruned,
            promoted_from_quarantine=promoted,
        )

    def snapshot(self, label: str) -> Dict[str, object]:
        """Create an atomic WAL-safe snapshot using sqlite3.Connection.backup()."""
        safe_label = "".join(c if c.isalnum() or c in "-_" else "_" for c in str(label)).strip() or "snap"
        with self._lock:
            if self.db_path == ":memory:":
                mem_dst = sqlite3.connect(":memory:", check_same_thread=False)
                self._conn.backup(mem_dst)
                self._mem_snapshots[safe_label] = mem_dst
                return {"label": safe_label, "storage": ":memory:", "integrity": "ok"}

            snap_dir = Path(self.db_path).parent / "snapshots"
            snap_dir.mkdir(parents=True, exist_ok=True)
            snap_file = snap_dir / f"{safe_label}.db"
            if snap_file.exists():
                snap_file.unlink()
            dst = sqlite3.connect(str(snap_file))
            try:
                self._conn.backup(dst)
                ic = dst.execute("PRAGMA integrity_check;").fetchone()[0]
            finally:
                dst.close()
            return {"label": safe_label, "path": str(snap_file), "integrity": str(ic)}

    def rollback(self, label: str) -> Dict[str, object]:
        """Atomically restore synaptic DB from a verified snapshot via reverse sqlite3.Connection.backup()."""
        safe_label = "".join(c if c.isalnum() or c in "-_" else "_" for c in str(label)).strip() or "snap"
        with self._lock:
            if self.db_path == ":memory:":
                src = self._mem_snapshots.get(safe_label)
                if src is None:
                    raise FileNotFoundError(f"Unknown in-memory snapshot: {safe_label}")
                src.backup(self._conn)
                return {"label": safe_label, "restored": True, "storage": ":memory:"}

            snap_file = Path(self.db_path).parent / "snapshots" / f"{safe_label}.db"
            if not snap_file.exists():
                raise FileNotFoundError(f"Snapshot not found: {snap_file}")
            src = sqlite3.connect(str(snap_file))
            try:
                ic = src.execute("PRAGMA integrity_check;").fetchone()[0]
                if str(ic).lower() != "ok":
                    raise RuntimeError(f"Corrupt snapshot {safe_label}: {ic}")
                src.backup(self._conn)
            finally:
                src.close()
            return {"label": safe_label, "restored": True, "path": str(snap_file)}

    def explain(self, trace_id: str) -> Dict[str, object]:
        """Return a complete causal audit explanation for a previous query trace."""
        with self._lock:
            row = self._conn.execute("SELECT * FROM spike_traces WHERE trace_id = ?", (trace_id,)).fetchone()
            if row is None:
                raise KeyError(f"Unknown trace_id: {trace_id}")
            doc_ids: List[str] = json.loads(row["doc_ids"])
            fired_ids: List[str] = json.loads(row["fired_node_ids"])
            paths = []
            inhibitions = []
            quarantined = []
            for did in doc_ids:
                dst = f"doc:{did}"
                nrow = self._conn.execute("SELECT trust_tier, superseded_by, decay_factor FROM neuro_nodes WHERE id = ?", (dst,)).fetchone()
                if nrow and nrow["trust_tier"] == "external_quarantine":
                    quarantined.append(did)
                if nrow and nrow["superseded_by"]:
                    inhibitions.append({"old_doc_id": did, "superseded_by": nrow["superseded_by"], "decay_factor": float(nrow["decay_factor"])})
                srows = self._conn.execute(
                    "SELECT src_id, dst_id, weight, is_inhibitory FROM neuro_synapses WHERE dst_id = ? ORDER BY ABS(weight) DESC LIMIT 6",
                    (dst,),
                ).fetchall()
                for sr in srows:
                    entry = {"src": sr["src_id"], "dst": sr["dst_id"], "weight": float(sr["weight"]), "inhibitory": bool(sr["is_inhibitory"])}
                    paths.append(entry)
                    if sr["is_inhibitory"]:
                        inhibitions.append(entry)
            return {
                "trace_id": trace_id,
                "query": row["query"],
                "route": row["route"],
                "agent_id": row["agent_id"],
                "routing_ms": float(row["routing_ms"]),
                "confidence": row["confidence"],
                "coherence_r": float(row["coherence_r"]),
                "rank_gap": float(row["rank_gap"]),
                "recommended_action": row["recommended_action"],
                "fired_neurons": fired_ids,
                "retrieved_docs": doc_ids,
                "synaptic_paths": paths,
                "inhibitory_suppressions": inhibitions,
                "quarantined_docs": quarantined,
                "reward": row["reward"],
            }

    def get_doc_synaptic_strength(self) -> Dict[str, float]:
        """Return effective incoming synaptic strength per document (incorporating inhibitory weights & decay_factor)."""
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT s.dst_id, AVG(s.weight) AS avg_w, COALESCE(n.decay_factor, 1.0) AS dec
                FROM neuro_synapses s
                LEFT JOIN neuro_nodes n ON n.id = s.dst_id
                WHERE s.dst_id LIKE 'doc:%'
                GROUP BY s.dst_id
                """
            ).fetchall()
        out: Dict[str, float] = {}
        for r in rows:
            did = str(r["dst_id"]).split(":", 1)[1]
            avg_w = float(r["avg_w"])
            dec = float(r["dec"])
            out[did] = round(avg_w * dec if avg_w > 0 else avg_w, 4)
        return out

    def get_agent_contributions(self) -> Dict[str, Dict[str, int]]:
        contrib: Dict[str, Dict[str, int]] = {}
        with self._lock:
            for r in self._conn.execute("SELECT agent_id, COUNT(*) AS cnt FROM spike_traces GROUP BY agent_id").fetchall():
                aid = str(r["agent_id"])
                contrib.setdefault(aid, {"traces": 0, "synapses_updated": 0})["traces"] = int(r["cnt"])
            for r in self._conn.execute(
                "SELECT last_agent_id, COUNT(*) AS cnt FROM neuro_synapses WHERE plasticity_count > 0 GROUP BY last_agent_id"
            ).fetchall():
                aid = str(r["last_agent_id"])
                contrib.setdefault(aid, {"traces": 0, "synapses_updated": 0})["synapses_updated"] = int(r["cnt"])
        return contrib

    def stats(self) -> Dict[str, object]:
        with self._lock:
            n_nodes = self._conn.execute("SELECT COUNT(*) FROM neuro_nodes").fetchone()[0]
            n_syn = self._conn.execute("SELECT COUNT(*) FROM neuro_synapses").fetchone()[0]
            n_inhib = self._conn.execute("SELECT COUNT(*) FROM neuro_synapses WHERE is_inhibitory = 1").fetchone()[0]
            n_quar = self._conn.execute("SELECT COUNT(*) FROM neuro_nodes WHERE trust_tier = 'external_quarantine'").fetchone()[0]
            n_traces = self._conn.execute("SELECT COUNT(*) FROM spike_traces").fetchone()[0]
            avg_w = self._conn.execute("SELECT COALESCE(AVG(weight), 0.0) FROM neuro_synapses WHERE is_inhibitory = 0").fetchone()[0]
            ver = self._conn.execute("PRAGMA user_version;").fetchone()[0]
        return {
            "schema_version": int(ver),
            "nodes": int(n_nodes),
            "synapses": int(n_syn),
            "inhibitory_synapses": int(n_inhib),
            "quarantined_nodes": int(n_quar),
            "traces": int(n_traces),
            "avg_synaptic_weight": round(float(avg_w), 4),
            "plasticity_mode": self.plasticity_mode,
            "memristive_levels": self.memristive_levels if self.plasticity_mode == "mram_multistate" else None,
        }

    def close(self) -> None:
        with self._lock:
            for snap_conn in self._mem_snapshots.values():
                snap_conn.close()
            self._mem_snapshots.clear()
            self._conn.close()
