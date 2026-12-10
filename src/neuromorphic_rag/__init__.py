"""neuromorphic-rag-lite: Event-driven LIF + STDP/MRAM + Qdrant Hybrid RAG & 3D Topology."""

from .hybrid_retriever import HybridRetriever, RetrievedDoc
from .lif_encoder import FiredNeuron, LIFSpikeGraph, SpikeRoutingResult
from .memory import NeuromorphicMemory, QueryResult
from .stdp_memory import PlasticityMode, ReinforceReport, STDPPlasticityStore, WeightChange
from .visualizer_3d import SynapticMap3D

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "NeuromorphicMemory",
    "QueryResult",
    "RetrievedDoc",
    "FiredNeuron",
    "LIFSpikeGraph",
    "SpikeRoutingResult",
    "STDPPlasticityStore",
    "ReinforceReport",
    "WeightChange",
    "PlasticityMode",
    "HybridRetriever",
    "SynapticMap3D",
]
