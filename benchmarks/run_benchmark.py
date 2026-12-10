"""Reproducible benchmark: Static Hybrid RAG vs Float STDP vs Multistate MRAM STDP."""

from __future__ import annotations

import json
import random
import statistics
import time

from neuromorphic_rag import NeuromorphicMemory

CORPUS = [
    "Non-Markovian open quantum systems exhibit structured memory backflow from the environment, exceeding Markovian thermal bounds.",
    "Reconfigurable multistate MRAM synapses with vortex STNO neurons achieve non-volatile noise-resilient neuromorphic weights.",
    "Spike-Timing-Dependent Plasticity (STDP) strengthens pre-to-post synaptic weights via Long-Term Potentiation (LTP) and decays noisy paths via LTD.",
    "Qdrant Reciprocal Rank Fusion (RRF) merges dense vector similarity with sparse BM25 keyword rankings for high technical precision.",
    "Leaky Integrate-and-Fire (LIF) neurons integrate input currents with passive leak and fire once membrane potential crosses threshold.",
    "Psychoneuroimmunology links chronic somatic stress cascades to autonomic signaling and immune regulation dynamics.",
    "Chiral magnetic conductivity in tight-binding Dirac semimetals depends strongly on orthogonal magnetic fields.",
    "Fluid computation explores adaptive, non-rigid biological information processing inspired by living distributed systems.",
]


def run() -> dict:
    rng = random.Random(42)

    # 1. Measure LIF Routing Latency over 50 queries
    brain_mram = NeuromorphicMemory(storage_path=":memory:", plasticity_mode="mram_multistate", memristive_levels=8)
    brain_float = NeuromorphicMemory(storage_path=":memory:", plasticity_mode="float")
    brain_static = NeuromorphicMemory(storage_path=":memory:", plasticity_mode="float", synaptic_alpha=0.0)

    for b in (brain_mram, brain_float, brain_static):
        b.ingest_texts(CORPUS)

    queries = [
        "How does non-Markovian memory backflow exceed thermal bounds?",
        "Compare multistate MRAM synapses with continuous STDP plasticity",
        "Combine Qdrant RRF hybrid search with Python LIF spike routing",
        "Explain somatic stress cascades in psychoneuroimmunology",
        "What is chiral magnetic conductivity in Dirac semimetals?",
    ]

    latencies = []
    for _ in range(10):
        for q in queries:
            res = brain_mram.query(q, top_k=3)
            latencies.append(res.routing_ms)

    # 2. Online Learning Adaptation + Noise Resilience Test
    # Teach target doc (MRAM paper) with 4 positive rewards, then inject 12 small noisy (+/-0.15) perturbations
    target_query = "neuromorphic hardware synaptic weights stability"
    res_m0 = brain_mram.query(target_query, top_k=4)
    res_f0 = brain_float.query(target_query, top_k=4)
    target_doc_m = [d.doc_id for d in res_m0.documents if "MRAM" in d.text][0]
    target_doc_f = [d.doc_id for d in res_f0.documents if "MRAM" in d.text][0]

    for _ in range(4):
        rm = brain_mram.query(target_query, top_k=4)
        brain_mram.reinforce(rm.trace_id, reward=+1.0, doc_id=target_doc_m)
        rf = brain_float.query(target_query, top_k=4)
        brain_float.reinforce(rf.trace_id, reward=+1.0, doc_id=target_doc_f)

    # Record trained synaptic strength before noise
    w_mram_trained = brain_mram.store.get_doc_synaptic_strength()[target_doc_m]
    w_float_trained = brain_float.store.get_doc_synaptic_strength()[target_doc_f]

    # Inject 16 sub-threshold noisy feedback events (simulating noisy implicit signals)
    mram_drifts = []
    float_drifts = []
    for _ in range(16):
        noise = rng.uniform(-0.22, -0.05)
        rm = brain_mram.query(target_query, top_k=4)
        brain_mram.reinforce(rm.trace_id, reward=noise, doc_id=target_doc_m)
        rf = brain_float.query(target_query, top_k=4)
        brain_float.reinforce(rf.trace_id, reward=noise, doc_id=target_doc_f)
        mram_drifts.append(abs(brain_mram.store.get_doc_synaptic_strength()[target_doc_m] - w_mram_trained))
        float_drifts.append(abs(brain_float.store.get_doc_synaptic_strength()[target_doc_f] - w_float_trained))

    # Measure final top-1 score lift vs static RAG
    final_static = brain_static.query(target_query, top_k=4)
    final_float = brain_float.query(target_query, top_k=4)
    final_mram = brain_mram.query(target_query, top_k=4)

    def _target_rank(res):
        for idx, d in enumerate(res.documents, start=1):
            if "MRAM" in d.text:
                return idx, d.score
        return 99, 0.0

    r_stat, s_stat = _target_rank(final_static)
    r_flt, s_flt = _target_rank(final_float)
    r_mram, s_mram = _target_rank(final_mram)

    report = {
        "backend": brain_mram.retriever.backend,
        "corpus_size": len(CORPUS),
        "routing_latency_ms": {
            "median": round(statistics.median(latencies), 3),
            "p95": round(sorted(latencies)[int(0.95 * len(latencies)) - 1], 3),
            "mean": round(statistics.mean(latencies), 3),
        },
        "noise_resilience": {
            "float_stdp_mean_weight_drift": round(statistics.mean(float_drifts), 4),
            "mram_8state_mean_weight_drift": round(statistics.mean(mram_drifts), 4),
            "drift_reduction_pct": round(
                (1.0 - (statistics.mean(mram_drifts) / max(1e-6, statistics.mean(float_drifts)))) * 100.0, 1
            ),
        },
        "retrieval_after_learning_and_noise": {
            "static_rag": {"rank": r_stat, "score": s_stat},
            "float_stdp": {"rank": r_flt, "score": s_flt},
            "mram_multistate_stdp": {"rank": r_mram, "score": s_mram},
        },
    }

    for b in (brain_mram, brain_float, brain_static):
        b.close()
    return report


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
