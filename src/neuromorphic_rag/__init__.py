"""neuromorphic-rag-lite v0.3.0: LIF + MRAM-8 STDP + Inhibitory Synapses + Confidence Gate + Quarantine + Snapshots/Rollback + Collective Phase Coherence."""

from .bio_bridge import CoherenceReport, KuramotoBridge, is_brian2_available
from .hybrid_retriever import HybridRetriever, RetrievedDoc
from .lif_encoder import FiredNeuron, LIFSpikeGraph, SpikeRoutingResult
from .memory import NeuromorphicMemory, ObsidianIngestReport, QueryResult
from .stdp_memory import (
    SCHEMA_VERSION,
    ConsolidationReport,
    HomeostasisReport,
    PlasticityMode,
    ReinforceReport,
    STDPPlasticityStore,
    TrustTier,
    WeightChange,
)
from .visualizer_3d import SynapticMap3D

__version__ = "0.3.0"

__all__ = [
    "__version__",
    "SCHEMA_VERSION",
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
    "ConsolidationReport",
    "WeightChange",
    "PlasticityMode",
    "TrustTier",
    "HybridRetriever",
    "SynapticMap3D",
    "KuramotoBridge",
    "CoherenceReport",
    "is_brian2_available",
]
