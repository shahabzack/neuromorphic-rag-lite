"""Online STDP & Multistate MRAM-Inspired Synaptic Plasticity backed by SQLite WAL.

Supports two plasticity modes:
  1. ``float``: Continuous exponential STDP with homeostatic clamping.
  2. ``mram_multistate``: Discrete multi-state non-volatile memristive quantization
     inspired by multistate MRAM/vortex-STNO synapses (Nature Communications
     Engineering, Dec 2026, DOI: 10.1038/s44172-026-00821-2), dramatically
     improving resistance against noisy reward drift while preserving fast online
     learning.
"""

from __future__ import annotations

import json
import math
import sqlite3
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Literal, Optional, Sequence, Tuple

PlasticityMode = Literal["float", "mram_multistate"]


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


class STDPPlasticityStore:
    """Persistent SQLite WAL synaptic graph with online STDP & MRAM quantization."""

    def __init__(
        self,
        db_path: str | Path = ":memory:",
        plasticity_mode: PlasticityMode = "mram_multistate",
        memristive_levels: int = 8,
        learning_rate: float = 0.085,
        w_min: float = 0.08,
        w_max: float = 0.98,
        homeostatic_target: float = 0.55,
    ) -> None:
        self.db_path = str(db_path)
        self.plasticity_mode: PlasticityMode = plasticity_mode
        self.memristive_levels = max(2, int(memristive_levels))
        self.learning_rate = float(learning_rate)
        self.w_min = float(w_min)
        self.w_max = float(w_max)
        self.homeostatic_target = float(homeostatic_target)

        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)

        self._conn = sqlite3.connect(self.db_path, check_same_thread=False, timeout=15.0)
        self._conn.row_factory = sqlite3.Row
        if self.db_path != ":memory:":
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA synchronous=NORMAL;")
            self._conn.execute("PRAGMA busy_timeout=5000;")
        self._init_schema()
        self._seed_route_nodes()

    def _init_schema(self) -> None:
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
                last_fired_at TEXT NOT NULL DEFAULT ''
            );

            CREATE TABLE IF NOT EXISTS neuro_synapses (
                src_id TEXT NOT NULL,
                dst_id TEXT NOT NULL,
                weight REAL NOT NULL DEFAULT 0.45,
                accumulator REAL NOT NULL DEFAULT 0.0,
                plasticity_count INTEGER NOT NULL DEFAULT 0,
                last_agent_id TEXT NOT NULL DEFAULT 'default',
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
                created_at TEXT NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_syn_src ON neuro_synapses(src_id);
            CREATE INDEX IF NOT EXISTS idx_syn_dst ON neuro_synapses(dst_id);
            """
        )
        # Backward-compatible migration for existing v0.1.0 SQLite databases
        syn_cols = {r[1] for r in self._conn.execute("PRAGMA table_info(neuro_synapses)").fetchall()}
        if "last_agent_id" not in syn_cols:
            self._conn.execute("ALTER TABLE neuro_synapses ADD COLUMN last_agent_id TEXT NOT NULL DEFAULT 'default'")
        tr_cols = {r[1] for r in self._conn.execute("PRAGMA table_info(spike_traces)").fetchall()}
        if "agent_id" not in tr_cols:
            self._conn.execute("ALTER TABLE spike_traces ADD COLUMN agent_id TEXT NOT NULL DEFAULT 'default'")
        self._conn.commit()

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
        """Return the discrete conductance states for multistate MRAM synapses."""
        step = (self.w_max - self.w_min) / float(self.memristive_levels - 1)
        return [round(self.w_min + i * step, 4) for i in range(self.memristive_levels)]

    def quantize_to_mram(self, weight: float) -> Tuple[float, int]:
        """Snap a continuous weight to the nearest discrete MRAM conductance state."""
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
    ) -> None:
        kw_json = json.dumps(sorted(set(k.lower() for k in keywords if k)), ensure_ascii=False)
        self._conn.execute(
            """
            INSERT INTO neuro_nodes (id, node_type, label, keywords, threshold)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET
                label=excluded.label,
                keywords=excluded.keywords,
                threshold=excluded.threshold
            """,
            (node_id, node_type, label, kw_json, float(threshold)),
        )
        self._conn.commit()

    def upsert_synapse(self, src_id: str, dst_id: str, weight: float = 0.45) -> None:
        if src_id == dst_id:
            return
        w = max(self.w_min, min(self.w_max, float(weight)))
        if self.plasticity_mode == "mram_multistate":
            w, _ = self.quantize_to_mram(w)
        self._conn.execute(
            """
            INSERT INTO neuro_synapses (src_id, dst_id, weight, accumulator, plasticity_count, last_stdp_at)
            VALUES (?, ?, ?, 0.0, 0, ?)
            ON CONFLICT(src_id, dst_id) DO UPDATE SET
                weight=MAX(neuro_synapses.weight, excluded.weight)
            """,
            (src_id, dst_id, w, _utc_now()),
        )
        self._conn.commit()

    def get_all_nodes(self) -> List[Dict[str, object]]:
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
                }
            )
        return out

    def get_synapse_adjacency(self) -> Dict[str, List[Tuple[str, float]]]:
        adj: Dict[str, List[Tuple[str, float]]] = {}
        rows = self._conn.execute("SELECT src_id, dst_id, weight FROM neuro_synapses").fetchall()
        for r in rows:
            adj.setdefault(r["src_id"], []).append((r["dst_id"], float(r["weight"])))
        return adj

    def get_all_synapses(self) -> List[Dict[str, object]]:
        rows = self._conn.execute(
            "SELECT src_id, dst_id, weight, plasticity_count, last_stdp_at "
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
    ) -> str:
        trace_id = f"tr_{uuid.uuid4().hex[:12]}"
        now = _utc_now()
        self._conn.execute(
            """
            INSERT INTO spike_traces (trace_id, query, route, fired_node_ids, doc_ids, routing_ms, agent_id, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                trace_id,
                query,
                route,
                json.dumps(list(fired_node_ids)),
                json.dumps(list(doc_ids)),
                float(routing_ms),
                str(agent_id or "default"),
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
        """Apply online STDP (LTP for reward > 0, LTD for reward < 0) to trace pathways."""
        row = self._conn.execute(
            "SELECT * FROM spike_traces WHERE trace_id = ?", (trace_id,)
        ).fetchone()
        if row is None:
            raise KeyError(f"Unknown trace_id: {trace_id}")

        eff_agent = str(agent_id or row["agent_id"] or "default")
        mode: PlasticityMode = mode_override or self.plasticity_mode
        route_node = f"route:{row['route']}"
        fired_ids: List[str] = json.loads(row["fired_node_ids"])
        doc_ids: List[str] = json.loads(row["doc_ids"])
        if target_doc_id:
            doc_ids = [target_doc_id]

        # Build pre -> post pairs connecting active concepts/routes to retrieved docs
        pairs: List[Tuple[str, str, float]] = []
        concept_sources = [nid for nid in fired_ids if nid.startswith(("concept:", "route:"))]
        if route_node not in concept_sources:
            concept_sources.insert(0, route_node)

        for idx, did in enumerate(doc_ids):
            dst = f"doc:{did}"
            # Exponential STDP timing factor: top-ranked spikes have shorter delta_t
            dt_factor = math.exp(-0.35 * idx)
            for src in concept_sources[:6]:
                if src != dst:
                    pairs.append((src, dst, dt_factor))

        changes: List[WeightChange] = []
        now = _utc_now()
        step_size = (self.w_max - self.w_min) / float(self.memristive_levels - 1)
        # MRAM switching barrier: tiny sub-threshold noise is absorbed by hysteresis
        mram_switch_threshold = step_size * 0.45

        for src, dst, dt_factor in pairs:
            srow = self._conn.execute(
                "SELECT weight, accumulator, plasticity_count FROM neuro_synapses WHERE src_id=? AND dst_id=?",
                (src, dst),
            ).fetchone()
            if srow is None:
                init_w = 0.45
                if mode == "mram_multistate":
                    init_w, _ = self.quantize_to_mram(init_w)
                self._conn.execute(
                    "INSERT INTO neuro_synapses (src_id, dst_id, weight, accumulator, plasticity_count, last_stdp_at) "
                    "VALUES (?, ?, ?, 0.0, 0, ?)",
                    (src, dst, init_w, now),
                )
                old_w, acc, pcount = init_w, 0.0, 0
            else:
                old_w = float(srow["weight"])
                acc = float(srow["accumulator"])
                pcount = int(srow["plasticity_count"])

            # Soft-bound multiplicative STDP + homeostatic pull
            if reward >= 0:
                raw_delta = self.learning_rate * float(reward) * dt_factor * (self.w_max - old_w + 0.25)
            else:
                raw_delta = self.learning_rate * float(reward) * dt_factor * (old_w - self.w_min + 0.25)

            state_idx: Optional[int] = None
            if mode == "mram_multistate":
                acc = acc * 0.65 + raw_delta
                if abs(acc) >= mram_switch_threshold:
                    proposed = max(self.w_min, min(self.w_max, old_w + acc))
                    new_w, state_idx = self.quantize_to_mram(proposed)
                    if new_w == old_w and abs(reward) >= 0.4:
                        # Force a single discrete state jump for strong explicit feedback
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
                    plasticity_mode=mode,
                    state_index=state_idx,
                )
            )

        self._conn.execute(
            "UPDATE spike_traces SET reward = ? WHERE trace_id = ?",
            (float(reward), trace_id),
        )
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
        """Biological multiplicative homeostatic synaptic scaling (anti-saturation / anti-WTA).

        Normalizes incoming synaptic weights per postsynaptic neuron toward ``target_mean``
        while preserving relative rank order between pathways.
        """
        target = float(target_mean if target_mean is not None else self.homeostatic_target)
        alpha = max(0.05, min(1.0, float(strength)))
        rows = self._conn.execute("SELECT src_id, dst_id, weight FROM neuro_synapses").fetchall()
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

    def get_agent_contributions(self) -> Dict[str, Dict[str, int]]:
        """Summarize multi-agent shared graph participation (traces & synaptic updates per agent)."""
        contrib: Dict[str, Dict[str, int]] = {}
        for r in self._conn.execute(
            "SELECT agent_id, COUNT(*) AS cnt FROM spike_traces GROUP BY agent_id"
        ).fetchall():
            aid = str(r["agent_id"])
            contrib.setdefault(aid, {"traces": 0, "synapses_updated": 0})["traces"] = int(r["cnt"])
        for r in self._conn.execute(
            "SELECT last_agent_id, COUNT(*) AS cnt FROM neuro_synapses WHERE plasticity_count > 0 GROUP BY last_agent_id"
        ).fetchall():
            aid = str(r["last_agent_id"])
            contrib.setdefault(aid, {"traces": 0, "synapses_updated": 0})["synapses_updated"] = int(r["cnt"])
        return contrib

    def get_doc_synaptic_strength(self) -> Dict[str, float]:
        """Return average incoming synaptic weight per document node."""
        rows = self._conn.execute(
            "SELECT dst_id, AVG(weight) AS avg_w FROM neuro_synapses "
            "WHERE dst_id LIKE 'doc:%' GROUP BY dst_id"
        ).fetchall()
        return {str(r["dst_id"]).split(":", 1)[1]: round(float(r["avg_w"]), 4) for r in rows}

    def stats(self) -> Dict[str, object]:
        n_nodes = self._conn.execute("SELECT COUNT(*) FROM neuro_nodes").fetchone()[0]
        n_syn = self._conn.execute("SELECT COUNT(*) FROM neuro_synapses").fetchone()[0]
        n_traces = self._conn.execute("SELECT COUNT(*) FROM spike_traces").fetchone()[0]
        avg_w = self._conn.execute("SELECT COALESCE(AVG(weight), 0.0) FROM neuro_synapses").fetchone()[0]
        return {
            "nodes": int(n_nodes),
            "synapses": int(n_syn),
            "traces": int(n_traces),
            "avg_synaptic_weight": round(float(avg_w), 4),
            "plasticity_mode": self.plasticity_mode,
            "memristive_levels": self.memristive_levels if self.plasticity_mode == "mram_multistate" else None,
        }

    def close(self) -> None:
        self._conn.close()
