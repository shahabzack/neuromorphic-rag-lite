"""Unified NeuromorphicMemory facade combining LIF routing, STDP/MRAM plasticity, Qdrant Hybrid RRF, and 3D topology."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from .bio_bridge import CoherenceReport, KuramotoBridge
from .hybrid_retriever import EmbedderFn, HybridRetriever, RetrievedDoc
from .lif_encoder import (
    ROUTE_PROFILES,
    FiredNeuron,
    LIFSpikeGraph,
    extract_top_keywords,
    jaccard_overlap,
)
from .stdp_memory import (
    ConsolidationReport,
    HomeostasisReport,
    PlasticityMode,
    ReinforceReport,
    STDPPlasticityStore,
    TrustTier,
)
from .visualizer_3d import SynapticMap3D

_WIKILINK_RE = re.compile(r"\[\[([^\]|#]+)(?:#[^\]|]+)?(?:\|[^\]]+)?\]\]")
_HASHTAG_RE = re.compile(r"(?<!\w)#([A-Za-z0-9_\-\u0600-\u06FF]{2,40})")


@dataclass
class ObsidianIngestReport:
    """Summary of ingesting an Obsidian / Zettelkasten Markdown vault."""

    files_ingested: int
    wikilinks_wired: int
    tag_synapses_wired: int
    doc_ids: List[str] = field(default_factory=list)


@dataclass
class QueryResult:
    """Structured result from a neuromorphic spike-driven retrieval pass with Epistemic Confidence Gate."""

    query: str
    route: str
    routing_ms: float
    trace_id: str
    agent_id: str = "default"
    confidence: str = "medium"
    coherence_r: float = 0.0
    rank_gap: float = 0.0
    recommended_action: str = "answer_direct"
    fired_neurons: List[FiredNeuron] = field(default_factory=list)
    documents: List[RetrievedDoc] = field(default_factory=list)


class NeuromorphicMemory:
    """Plug-and-play event-driven RAG memory with online STDP / multistate MRAM plasticity.

    Example:
        >>> brain = NeuromorphicMemory(storage_path="./local_brain")
        >>> brain.ingest_texts(["STDP adjusts synaptic strength by spike timing."])
        >>> res = brain.query("How does synaptic timing work?", top_k=1)
        >>> brain.reinforce(res.trace_id, reward=+1.0)
        >>> brain.export_3d_map("synaptic_map_3d.html")
    """

    def __init__(
        self,
        storage_path: Optional[str | Path] = None,
        plasticity_mode: PlasticityMode = "mram_multistate",
        memristive_levels: int = 8,
        vector_dim: int = 128,
        embedder: Optional[EmbedderFn] = None,
        use_qdrant: bool = True,
        synaptic_alpha: float = 0.35,
    ) -> None:
        self.storage_path = Path(storage_path) if storage_path and str(storage_path) != ":memory:" else None
        self.synaptic_alpha = float(synaptic_alpha)

        db_path: str | Path = (self.storage_path / "synapses.db") if self.storage_path else ":memory:"
        self.lif = LIFSpikeGraph()
        self.store = STDPPlasticityStore(
            db_path=db_path,
            plasticity_mode=plasticity_mode,
            memristive_levels=memristive_levels,
        )
        self.retriever = HybridRetriever(
            storage_path=self.storage_path,
            vector_dim=vector_dim,
            embedder=embedder,
            use_qdrant=use_qdrant,
        )
        self._last_fired_ids: List[str] = []

    def ingest_texts(
        self,
        texts: Sequence[str],
        metadatas: Optional[Sequence[Dict[str, object]]] = None,
        doc_ids: Optional[Sequence[str]] = None,
        trust_tier: TrustTier = "trusted",
    ) -> List[str]:
        """Index texts into hybrid vector+BM25 storage and wire LIF concept/doc synapses."""
        created_ids: List[str] = []
        for i, text in enumerate(texts):
            clean = (text or "").strip()
            if not clean:
                continue
            did = (
                str(doc_ids[i])
                if doc_ids and i < len(doc_ids)
                else f"d_{hashlib.blake2b(clean.encode('utf-8'), digest_size=6).hexdigest()}"
            )
            meta = dict(metadatas[i]) if metadatas and i < len(metadatas) else {}
            meta.setdefault("trust_tier", trust_tier)
            self.retriever.add_document(did, clean, metadata=meta)

            kws = extract_top_keywords(clean, max_keywords=10)
            label = str(meta.get("title") or clean[:48])
            doc_node_id = f"doc:{did}"
            self.store.upsert_node(
                node_id=doc_node_id,
                node_type="doc",
                label=label,
                keywords=kws,
                threshold=0.48,
                trust_tier=trust_tier,
            )

            # Wire top semantic concepts to the document node (Admin Sovereign gets elevated priority weight 0.78)
            init_concept_w = 0.78 if trust_tier == "admin_sovereign" else 0.48
            for kw in kws[:4]:
                cid = f"concept:{kw}"
                self.store.upsert_node(
                    node_id=cid,
                    node_type="concept",
                    label=kw,
                    keywords=[kw],
                    threshold=0.45,
                )
                self.store.upsert_synapse(cid, doc_node_id, weight=init_concept_w)

            # Wire the most relevant route node(s) to the document node
            best_route = "fast"
            best_overlap = -1.0
            for rname, rwords in ROUTE_PROFILES.items():
                ov = jaccard_overlap(kws, rwords)
                if ov > best_overlap:
                    best_overlap = ov
                    best_route = rname
            self.store.upsert_synapse(
                f"route:{best_route}",
                doc_node_id,
                weight=0.78 if trust_tier == "admin_sovereign" else 0.46,
            )
            created_ids.append(did)

        return created_ids

    def ingest_obsidian_vault(
        self,
        vault_path: str | Path,
        wikilink_weight: float = 0.82,
        tag_weight: float = 0.64,
        max_files: int = 500,
    ) -> ObsidianIngestReport:
        """Ingest an Obsidian or Zettelkasten (`zk`) Markdown vault and wire [[Wikilinks]] as high-weight synapses."""
        root = Path(vault_path)
        if not root.exists():
            raise FileNotFoundError(f"Vault path not found: {root}")

        md_files = sorted(
            p for p in root.rglob("*.md")
            if ".obsidian" not in p.parts and ".zk" not in p.parts and ".trash" not in p.parts
        )[:max_files]

        parsed: List[Dict[str, object]] = []
        stem_to_docid: Dict[str, str] = {}
        title_to_docid: Dict[str, str] = {}

        for fp in md_files:
            raw = fp.read_text(encoding="utf-8", errors="ignore").strip()
            if not raw:
                continue
            title = fp.stem
            fm_tags: List[str] = []
            body = raw
            if raw.startswith("---"):
                parts = raw.split("---", 2)
                if len(parts) == 3:
                    fm = parts[1]
                    body = parts[2].strip()
                    m_title = re.search(r"(?m)^title:\s*['\"]?(.+?)['\"]?\s*$", fm)
                    if m_title:
                        title = m_title.group(1).strip()
                    m_tags = re.search(r"(?m)^tags:\s*\[([^\]]+)\]", fm)
                    if m_tags:
                        fm_tags = [t.strip().strip("'\"#") for t in m_tags.group(1).split(",") if t.strip()]

            inline_tags = _HASHTAG_RE.findall(body)
            all_tags = sorted(set(t.lower() for t in (fm_tags + inline_tags) if t))
            wikilinks = [w.strip() for w in _WIKILINK_RE.findall(body) if w.strip()]
            did = f"note_{hashlib.blake2b(str(fp.relative_to(root)).encode('utf-8'), digest_size=6).hexdigest()}"

            stem_to_docid[fp.stem.lower()] = did
            title_to_docid[title.lower()] = did
            parsed.append(
                {
                    "doc_id": did,
                    "title": title,
                    "stem": fp.stem,
                    "text": f"{title}\n{body}",
                    "tags": all_tags,
                    "wikilinks": wikilinks,
                    "rel_path": str(fp.relative_to(root)),
                }
            )

        texts = [str(item["text"]) for item in parsed]
        metas = [
            {
                "title": item["title"],
                "source": "obsidian_vault",
                "path": item["rel_path"],
                "tags": item["tags"],
                "modality": "text",
            }
            for item in parsed
        ]
        doc_ids = [str(item["doc_id"]) for item in parsed]
        ingested = self.ingest_texts(texts, metadatas=metas, doc_ids=doc_ids)

        wikilinks_wired = 0
        tag_synapses_wired = 0
        for item in parsed:
            src_doc = f"doc:{item['doc_id']}"
            for tag in item["tags"]:  # type: ignore[union-attr]
                tid = f"concept:{tag}"
                self.store.upsert_node(tid, "concept", str(tag), [str(tag)], threshold=0.42)
                self.store.upsert_synapse(tid, src_doc, weight=tag_weight)
                tag_synapses_wired += 1
            for link in item["wikilinks"]:  # type: ignore[union-attr]
                key = str(link).lower().removesuffix(".md")
                target_did = stem_to_docid.get(key) or title_to_docid.get(key)
                if target_did and target_did != item["doc_id"]:
                    dst_doc = f"doc:{target_did}"
                    self.store.upsert_synapse(src_doc, dst_doc, weight=wikilink_weight)
                    self.store.upsert_synapse(dst_doc, src_doc, weight=round(wikilink_weight * 0.9, 4))
                    wikilinks_wired += 1

        return ObsidianIngestReport(
            files_ingested=len(ingested),
            wikilinks_wired=wikilinks_wired,
            tag_synapses_wired=tag_synapses_wired,
            doc_ids=ingested,
        )

    def ingest_multimodal(
        self,
        items: Sequence[Dict[str, object]],
    ) -> List[str]:
        """Ingest multimodal spiking nodes (text, image, audio) with optional external embeddings.

        Each item dict supports:
          - ``text`` (str): description, OCR, or audio transcript
          - ``modality`` (str): ``"text"`` | ``"image"`` | ``"audio"`` (default ``"text"``)
          - ``vector`` (optional Sequence[float]): precomputed dense embedding (e.g., ``embeddinggemma-2``)
          - ``title`` (optional str), ``source_uri`` (optional str), ``tags`` (optional list[str])
        """
        created: List[str] = []
        for item in items:
            text = str(item.get("text", "")).strip()
            modality = str(item.get("modality", "text")).lower()
            if modality not in {"text", "image", "audio"}:
                modality = "text"
            if not text:
                continue
            did = str(
                item.get("doc_id")
                or f"{modality[0]}_{hashlib.blake2b((modality + ':' + text).encode('utf-8'), digest_size=6).hexdigest()}"
            )
            meta = {
                "title": str(item.get("title") or f"[{modality.upper()}] {text[:40]}"),
                "modality": modality,
                "source_uri": str(item.get("source_uri", "")),
                "tags": list(item.get("tags", [])),  # type: ignore[arg-type]
            }
            vec = item.get("vector")
            self.retriever.add_document(did, text, metadata=meta, vector=vec)  # type: ignore[arg-type]

            kws = extract_top_keywords(text, max_keywords=10)
            doc_node_id = f"doc:{did}"
            self.store.upsert_node(
                node_id=doc_node_id,
                node_type="doc",
                label=str(meta["title"]),
                keywords=kws + [modality],
                threshold=0.46,
            )
            mod_node = f"concept:modality_{modality}"
            self.store.upsert_node(mod_node, "concept", f"modality:{modality}", [modality], threshold=0.45)
            self.store.upsert_synapse(mod_node, doc_node_id, weight=0.62)
            for kw in kws[:4]:
                cid = f"concept:{kw}"
                self.store.upsert_node(cid, "concept", kw, [kw], threshold=0.45)
                self.store.upsert_synapse(cid, doc_node_id, weight=0.52)
            created.append(did)
        return created

    def ingest_external_quarantine(
        self,
        texts: Sequence[str],
        source: str = "external_web",
        doc_ids: Optional[Sequence[str]] = None,
    ) -> List[str]:
        """Ingest untrusted external content into Quarantine Tier (max STDP drift capped at 0.08)."""
        metas = [{"source": source, "trust_tier": "external_quarantine"} for _ in texts]
        return self.ingest_texts(texts, metadatas=metas, doc_ids=doc_ids, trust_tier="external_quarantine")

    def ingest_admin_sovereign(
        self,
        texts: Sequence[str],
        source: str = "owner_admin_directive",
        doc_ids: Optional[Sequence[str]] = None,
    ) -> List[str]:
        """Ingest owner's sovereign directives with highest priority (trust_tier='admin_sovereign', no quarantine cap)."""
        metas = [{"source": source, "trust_tier": "admin_sovereign"} for _ in texts]
        return self.ingest_texts(texts, metadatas=metas, doc_ids=doc_ids, trust_tier="admin_sovereign")

    def promote_from_quarantine(self, doc_id: str) -> bool:
        """Promote a verified external document out of Quarantine Tier into trusted memory."""
        return self.store.promote_from_quarantine(doc_id)

    def supersede(
        self,
        old_doc_id: str,
        new_doc_id: str,
        reason: str = "",
        inhibitory_weight: float = -0.85,
        decay_factor: float = 0.25,
    ) -> Dict[str, object]:
        """Resolve contradiction by suppressing old_doc_id with inhibitory synapses + temporal decay."""
        return self.store.supersede(
            old_doc_id=old_doc_id,
            new_doc_id=new_doc_id,
            reason=reason,
            inhibitory_weight=inhibitory_weight,
            decay_factor=decay_factor,
        )

    def query(self, text: str, top_k: int = 3, agent_id: str = "default") -> QueryResult:
        """Route a query via LIF spikes, retrieve hybrid RRF + STDP docs, and compute Epistemic Confidence Gate."""
        nodes = self.store.get_all_nodes()
        adj = self.store.get_synapse_adjacency()
        spike_res = self.lif.propagate(text, nodes=nodes, synapses=adj)

        syn_weights = self.store.get_doc_synaptic_strength()
        docs = self.retriever.search(
            query=text,
            top_k=top_k,
            synaptic_boosts=spike_res.document_boosts,
            synaptic_weights=syn_weights,
            synaptic_alpha=self.synaptic_alpha,
        )

        # Epistemic Confidence Gate (Collective Phase Coherence R(t) + Top-1/Top-2 rank gap)
        top1 = docs[0].score if docs else 0.0
        top2 = docs[1].score if len(docs) > 1 else 0.0
        rank_gap = round(max(0.0, top1 - top2), 4)
        coh_rep = KuramotoBridge.simulate(
            nodes=nodes[:48],
            synapses=self.store.get_all_synapses()[:160],
            steps=16,
            coupling=1.6,
            dissipation=0.15,
        )
        coh_r = float(coh_rep.order_parameter_r)
        # Strict Epistemic Confidence Gate (Audit #2 fix):
        # ANY result with coherence_r < 0.40 OR (len(docs) > 1 and rank_gap < 0.02) MUST return "low"!
        if coh_r < 0.40 or (len(docs) > 1 and rank_gap < 0.02) or top1 < 0.30:
            confidence = "low"
            recommended_action = "ask_clarification_or_retrieve_more"
        elif top1 >= 0.45 and coh_r >= 0.55 and (rank_gap >= 0.05 or len(docs) == 1):
            confidence = "high"
            recommended_action = "answer_direct"
        else:
            confidence = "medium"
            recommended_action = "verify_with_search"

        fired_ids = [fn.node_id for fn in spike_res.fired_neurons]
        self._last_fired_ids = fired_ids
        trace_id = self.store.record_trace(
            query=text,
            route=spike_res.route,
            fired_node_ids=fired_ids,
            doc_ids=[d.doc_id for d in docs],
            routing_ms=spike_res.routing_ms,
            agent_id=agent_id,
            confidence=confidence,
            coherence_r=coh_r,
            rank_gap=rank_gap,
            recommended_action=recommended_action,
        )
        return QueryResult(
            query=text,
            route=spike_res.route,
            routing_ms=spike_res.routing_ms,
            trace_id=trace_id,
            agent_id=agent_id,
            confidence=confidence,
            coherence_r=coh_r,
            rank_gap=rank_gap,
            recommended_action=recommended_action,
            fired_neurons=spike_res.fired_neurons,
            documents=docs,
        )

    def snapshot(self, label: str) -> Dict[str, object]:
        """Create an atomic WAL-safe synaptic snapshot via sqlite3.Connection.backup()."""
        return self.store.snapshot(label)

    def rollback(self, label: str) -> Dict[str, object]:
        """Restore synaptic graph atomically from a verified snapshot via reverse sqlite3.Connection.backup()."""
        return self.store.rollback(label)

    def explain(self, trace_id: str) -> Dict[str, object]:
        """Return full causal explanation (fired neurons, synaptic paths, inhibitions, confidence gate)."""
        return self.store.explain(trace_id)

    def consolidate(
        self,
        decay_rate: float = 0.03,
        prune_threshold: float = 0.05,
        promote_threshold: int = 2,
    ) -> ConsolidationReport:
        """Run offline memory consolidation (homeostasis + temporal leak + pruning + quarantine promotion)."""
        return self.store.consolidate(
            decay_rate=decay_rate,
            prune_threshold=prune_threshold,
            promote_threshold=promote_threshold,
        )

    def reinforce(
        self,
        trace_id: str,
        reward: float,
        doc_id: Optional[str] = None,
        mode_override: Optional[PlasticityMode] = None,
        agent_id: Optional[str] = None,
    ) -> ReinforceReport:
        """Update synaptic weights online via STDP (LTP for reward > 0, LTD for reward < 0)."""
        return self.store.reinforce(
            trace_id=trace_id,
            reward=reward,
            target_doc_id=doc_id,
            mode_override=mode_override,
            agent_id=agent_id,
        )

    def apply_homeostasis(
        self,
        target_mean: Optional[float] = None,
        strength: float = 0.40,
    ) -> HomeostasisReport:
        """Apply biological multiplicative homeostatic synaptic scaling to prevent weight saturation."""
        return self.store.apply_homeostasis(target_mean=target_mean, strength=strength)

    def measure_coherence(
        self,
        steps: int = 40,
        coupling: float = 1.6,
        dissipation: float = 0.15,
        use_brian2: bool = False,
    ) -> CoherenceReport:
        """Measure Collective Phase Coherence R(t) (Kuramoto) vs dissipation over the live synaptic graph."""
        return KuramotoBridge.simulate(
            nodes=self.store.get_all_nodes(),
            synapses=self.store.get_all_synapses(),
            steps=steps,
            coupling=coupling,
            dissipation=dissipation,
            use_brian2=use_brian2,
        )

    def get_agent_contributions(self) -> Dict[str, Dict[str, int]]:
        """Return multi-agent participation stats across the shared SQLite WAL synaptic graph."""
        return self.store.get_agent_contributions()

    def render_3d_html(
        self,
        title: str = "neuromorphic-rag-lite — 3D Synaptic & Vector Topology",
        height_px: int = 540,
    ) -> str:
        """Render an interactive 3D HTML topology string suitable for browsers or Gradio."""
        return SynapticMap3D.render_html(
            nodes=self.store.get_all_nodes(),
            synapses=self.store.get_all_synapses(),
            doc_coords=self.retriever.get_vectors_3d(),
            fired_ids=self._last_fired_ids,
            title=title,
            height_px=height_px,
        )

    def export_3d_map(
        self,
        output_path: str | Path = "synaptic_map_3d.html",
        title: str = "neuromorphic-rag-lite — 3D Synaptic & Vector Topology",
    ) -> Path:
        """Write an interactive standalone 3D HTML synaptic & vector map to disk."""
        return SynapticMap3D.export_html(
            output_path=output_path,
            nodes=self.store.get_all_nodes(),
            synapses=self.store.get_all_synapses(),
            doc_coords=self.retriever.get_vectors_3d(),
            fired_ids=self._last_fired_ids,
            title=title,
        )

    def stats(self) -> Dict[str, object]:
        s = self.store.stats()
        s["backend"] = self.retriever.backend
        s["documents"] = len(self.retriever._docs)
        return s

    def close(self) -> None:
        self.retriever.close()
        self.store.close()
