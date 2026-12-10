"""Unified NeuromorphicMemory facade combining LIF routing, STDP/MRAM plasticity, Qdrant Hybrid RRF, and 3D topology."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from .hybrid_retriever import EmbedderFn, HybridRetriever, RetrievedDoc
from .lif_encoder import (
    ROUTE_PROFILES,
    FiredNeuron,
    LIFSpikeGraph,
    extract_top_keywords,
    jaccard_overlap,
)
from .stdp_memory import PlasticityMode, ReinforceReport, STDPPlasticityStore
from .visualizer_3d import SynapticMap3D


@dataclass
class QueryResult:
    """Structured result from a neuromorphic spike-driven retrieval pass."""

    query: str
    route: str
    routing_ms: float
    trace_id: str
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
            )

            # Wire top semantic concepts to the document node
            for kw in kws[:4]:
                cid = f"concept:{kw}"
                self.store.upsert_node(
                    node_id=cid,
                    node_type="concept",
                    label=kw,
                    keywords=[kw],
                    threshold=0.45,
                )
                self.store.upsert_synapse(cid, doc_node_id, weight=0.48)

            # Wire the most relevant route node(s) to the document node
            best_route = "fast"
            best_overlap = -1.0
            for rname, rwords in ROUTE_PROFILES.items():
                ov = jaccard_overlap(kws, rwords)
                if ov > best_overlap:
                    best_overlap = ov
                    best_route = rname
            self.store.upsert_synapse(f"route:{best_route}", doc_node_id, weight=0.46)
            created_ids.append(did)

        return created_ids

    def query(self, text: str, top_k: int = 3) -> QueryResult:
        """Route a query via LIF spikes and retrieve hybrid RRF + STDP-weighted documents."""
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

        fired_ids = [fn.node_id for fn in spike_res.fired_neurons]
        self._last_fired_ids = fired_ids
        trace_id = self.store.record_trace(
            query=text,
            route=spike_res.route,
            fired_node_ids=fired_ids,
            doc_ids=[d.doc_id for d in docs],
            routing_ms=spike_res.routing_ms,
        )
        return QueryResult(
            query=text,
            route=spike_res.route,
            routing_ms=spike_res.routing_ms,
            trace_id=trace_id,
            fired_neurons=spike_res.fired_neurons,
            documents=docs,
        )

    def reinforce(
        self,
        trace_id: str,
        reward: float,
        doc_id: Optional[str] = None,
        mode_override: Optional[PlasticityMode] = None,
    ) -> ReinforceReport:
        """Update synaptic weights online via STDP (LTP for reward > 0, LTD for reward < 0)."""
        return self.store.reinforce(
            trace_id=trace_id,
            reward=reward,
            target_doc_id=doc_id,
            mode_override=mode_override,
        )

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
