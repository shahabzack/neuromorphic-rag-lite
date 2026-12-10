"""Leaky Integrate-and-Fire (LIF) spike encoder and 2-hop spreading activation router."""

from __future__ import annotations

import math
import re
import time
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Sequence, Tuple

_STOPWORDS = frozenset(
    {
        "the", "and", "for", "with", "that", "this", "from", "are", "was", "were",
        "have", "has", "had", "not", "but", "can", "into", "over", "how", "does",
        "what", "when", "where", "which", "who", "why", "will", "your", "their",
        "about", "using", "used", "between", "based", "into", "than", "also",
    }
)

ROUTE_PROFILES: Dict[str, Tuple[str, ...]] = {
    "code": (
        "python", "code", "function", "class", "api", "pytest", "bug", "debug",
        "sql", "qdrant", "mcp", "server", "cli", "script", "github", "docker",
        "package", "compile", "refactor", "algorithm", "benchmark",
    ),
    "deep": (
        "quantum", "non-markovian", "markovian", "thermodynamics", "entropy",
        "neuromorphic", "spiking", "stdp", "mram", "memristive", "synaptic",
        "brian2", "consciousness", "somatic", "neuroscience", "oscillation",
        "coherence", "dissipation", "dirac", "plasticity", "proof", "derive",
    ),
    "fast": (
        "summary", "quick", "list", "status", "check", "hello", "help",
        "overview", "brief", "define", "explain", "note", "remind",
    ),
}


def tokenize(text: str) -> List[str]:
    """Tokenize English and Arabic text into lowercase semantic terms."""
    tokens = re.findall(r"[\w\u0600-\u06FF]+", (text or "").lower())
    return [t for t in tokens if len(t) > 1 and t not in _STOPWORDS]


@dataclass
class FiredNeuron:
    """Represents a neuron whose membrane potential crossed its firing threshold."""

    node_id: str
    node_type: str
    label: str
    membrane_potential: float
    threshold: float
    hop: int = 1


@dataclass
class SpikeRoutingResult:
    """Outcome of a single LIF spike-propagation pass."""

    route: str
    routing_ms: float
    fired_neurons: List[FiredNeuron] = field(default_factory=list)
    document_boosts: Dict[str, float] = field(default_factory=dict)
    query_tokens: List[str] = field(default_factory=list)


class LIFSpikeGraph:
    """Lightweight CPU Leaky Integrate-and-Fire (LIF) neuron engine.

    Integrates lexical stimulus currents into membrane potentials with passive leak:
        V_m(t+1) = (1 - leak) * V_m(t) + I_stim
    Neurons whose potential reaches ``threshold`` fire and propagate weighted
    currents across directed synapses (2-hop spreading activation).
    """

    def __init__(
        self,
        threshold: float = 0.50,
        leak_rate: float = 0.08,
        hop2_decay: float = 0.62,
    ) -> None:
        self.threshold = float(threshold)
        self.leak_rate = float(leak_rate)
        self.hop2_decay = float(hop2_decay)

    def propagate(
        self,
        query: str,
        nodes: Sequence[Dict[str, object]],
        synapses: Dict[str, List[Tuple[str, float]]],
        top_n: int = 16,
    ) -> SpikeRoutingResult:
        """Run a 2-hop LIF spreading-activation pass over the synaptic graph."""
        t0 = time.perf_counter()
        q_tokens = tokenize(query)
        q_set = set(q_tokens)

        potentials: Dict[str, float] = {}
        node_map: Dict[str, Dict[str, object]] = {str(n["id"]): n for n in nodes}

        # Hop 1: Direct sensory current injection + membrane leak
        hop1_fired: List[str] = []
        for node in nodes:
            nid = str(node["id"])
            kws = set(node.get("keywords", ()))  # type: ignore[arg-type]
            base_v = float(node.get("potential", 0.0))
            leak = float(node.get("leak_rate", self.leak_rate))
            thresh = float(node.get("threshold", self.threshold))

            overlap = len(q_set & kws)
            if overlap == 0 and nid.startswith("route:"):
                route_name = nid.split(":", 1)[1]
                overlap = len(q_set & set(ROUTE_PROFILES.get(route_name, ())))

            if overlap > 0:
                norm = max(1.0, math.sqrt(len(q_set) * max(1, len(kws))))
                current = min(1.35, 0.42 + 0.85 * (overlap / norm) + 0.14 * min(overlap, 4))
            else:
                current = 0.0

            v_mem = ((1.0 - leak) * base_v + current) * float(node.get("decay_factor", 1.0))
            potentials[nid] = v_mem
            if v_mem >= thresh:
                hop1_fired.append(nid)

        # Hop 2: Synaptic spreading activation (supports excitatory > 0 AND inhibitory < 0 synapses!)
        hop2_fired: Dict[str, float] = {}
        for src_id in hop1_fired:
            src_strength = min(1.5, potentials[src_id])
            for dst_id, weight in synapses.get(src_id, ()):
                if dst_id not in node_map:
                    continue
                delta_i = src_strength * float(weight) * self.hop2_decay
                potentials[dst_id] = potentials.get(dst_id, 0.0) + delta_i
                dst_thresh = float(node_map[dst_id].get("threshold", self.threshold))
                if potentials[dst_id] >= dst_thresh and dst_id not in hop1_fired:
                    hop2_fired[dst_id] = potentials[dst_id]
                elif dst_id in hop2_fired and potentials[dst_id] < dst_thresh:
                    hop2_fired.pop(dst_id, None)

        # Collect fired neurons sorted by membrane potential
        fired: List[FiredNeuron] = []
        seen = set()
        for nid in hop1_fired:
            n = node_map[nid]
            fired.append(
                FiredNeuron(
                    node_id=nid,
                    node_type=str(n["node_type"]),
                    label=str(n["label"]),
                    membrane_potential=round(potentials[nid], 4),
                    threshold=float(n.get("threshold", self.threshold)),
                    hop=1,
                )
            )
            seen.add(nid)

        for nid, v_mem in hop2_fired.items():
            if nid in seen:
                continue
            n = node_map[nid]
            fired.append(
                FiredNeuron(
                    node_id=nid,
                    node_type=str(n["node_type"]),
                    label=str(n["label"]),
                    membrane_potential=round(v_mem, 4),
                    threshold=float(n.get("threshold", self.threshold)),
                    hop=2,
                )
            )
            seen.add(nid)

        fired.sort(key=lambda fn: fn.membrane_potential, reverse=True)

        # Determine winning route (code / deep / fast)
        route_scores = {"fast": 0.35, "deep": 0.0, "code": 0.0}
        for rname, rwords in ROUTE_PROFILES.items():
            hits = len(q_set & set(rwords))
            route_scores[rname] += hits * 0.45
        for fn in fired:
            if fn.node_type == "route" and fn.label in route_scores:
                route_scores[fn.label] += fn.membrane_potential
        selected_route = max(route_scores.items(), key=lambda kv: kv[1])[0]

        # Compute synaptic boost map for document nodes (preserves negative inhibitory suppression)
        doc_boosts: Dict[str, float] = {}
        for nid, v_mem in potentials.items():
            if nid.startswith("doc:") and abs(v_mem) > 0.05:
                doc_id = nid.split(":", 1)[1]
                doc_boosts[doc_id] = round(v_mem, 4)

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return SpikeRoutingResult(
            route=selected_route,
            routing_ms=round(elapsed_ms, 3),
            fired_neurons=fired[:top_n],
            document_boosts=doc_boosts,
            query_tokens=q_tokens,
        )


def extract_top_keywords(text: str, max_keywords: int = 12) -> List[str]:
    """Extract informative keywords for a document or concept node."""
    counts: Dict[str, int] = {}
    for tok in tokenize(text):
        counts[tok] = counts.get(tok, 0) + 1
    ranked = sorted(counts.items(), key=lambda kv: (-kv[1], -len(kv[0]), kv[0]))
    return [k for k, _ in ranked[:max_keywords]]


def jaccard_overlap(a: Iterable[str], b: Iterable[str]) -> float:
    sa, sb = set(a), set(b)
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / float(len(sa | sb))
