"""neuromorphic-rag-lite: Event-driven LIF + STDP/MRAM + Homeostasis + Obsidian + Multi-Agent + Kuramoto + Qdrant Hybrid RAG."""

from .bio_bridge import CoherenceReport, KuramotoBridge, is_brian2_available
from .hybrid_retriever import HybridRetriever, RetrievedDoc
from .lif_encoder import FiredNeuron, LIFSpikeGraph, SpikeRoutingResult
from .memory import NeuromorphicMemory, ObsidianIngestReport, QueryResult
from .stdp_memory import (
    HomeostasisReport,
    PlasticityMode,
    ReinforceReport,
    STDPPlasticityStore,
    WeightChange,
)
from .visualizer_3d import SynapticMap3D

__version__ = "0.2.0"

__all__ = [
    "__version__",
    "NeuromorphicMemory",
    "QueryResult",
    "ObsidianIngestReport",
    "RetrievedDoc",
    "FiredNeuron",
    "LIFSpikeGraph",
    "SpikeRoutingResult",
    "STDPPlasticityStore",
    "ReinforceReport",
    "HomeostasisReport",
    "WeightChange",
    "PlasticityMode",
    "HybridRetriever",
    "SynapticMap3D",
    "KuramotoBridge",
    "CoherenceReport",
    "is_brian2_available",
]
