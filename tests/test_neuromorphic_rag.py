"""End-to-end unit tests for LIF routing, Float & MRAM STDP, Hybrid RRF, 3D Map, and MCP."""

from __future__ import annotations

import json
from pathlib import Path

from neuromorphic_rag import NeuromorphicMemory
from neuromorphic_rag.mcp_server import handle_rpc


SAMPLE_DOCS = [
    "Non-Markovian open quantum systems exhibit memory backflow from structured environments.",
    "STDP adjusts synaptic strength based on the relative timing of pre- and post-synaptic spikes.",
    "Qdrant Reciprocal Rank Fusion merges dense semantic scores with sparse BM25 keyword rankings.",
    "Multistate MRAM synapses quantize conductance into discrete non-volatile levels for noise resilience.",
]


def test_quickstart_end_to_end(tmp_path: Path) -> None:
    brain = NeuromorphicMemory(storage_path=tmp_path / "local_brain", plasticity_mode="mram_multistate")
    ids = brain.ingest_texts(SAMPLE_DOCS)
    assert len(ids) == 4

    res = brain.query("How does memory backflow relate to synaptic timing?", top_k=2)
    assert res.route in {"fast", "deep", "code"}
    assert res.routing_ms >= 0.0
    assert res.trace_id.startswith("tr_")
    assert len(res.documents) == 2
    assert len(res.fired_neurons) >= 1

    rep = brain.reinforce(res.trace_id, reward=+1.0)
    assert rep.plasticity_mode == "mram_multistate"
    assert len(rep.updated_synapses) >= 1

    out_html = brain.export_3d_map(tmp_path / "synaptic_map_3d.html")
    assert out_html.exists()
    html = out_html.read_text(encoding="utf-8")
    assert "nrag-canvas" in html and "DATA" in html
    brain.close()


def test_mram_multistate_quantization_and_ltp_ltd() -> None:
    brain = NeuromorphicMemory(storage_path=":memory:", plasticity_mode="mram_multistate", memristive_levels=8)
    ids = brain.ingest_texts(SAMPLE_DOCS)
    states = set(brain.store.mram_states())
    assert len(states) == 8

    res = brain.query("MRAM conductance discrete non-volatile synapses", top_k=3)
    target_id = ids[3]

    # Positive reinforcement moves weight up to a valid discrete MRAM state
    before = brain.store.get_doc_synaptic_strength()[target_id]
    rep_ltp = brain.reinforce(res.trace_id, reward=+1.0, doc_id=target_id)
    after_ltp = brain.store.get_doc_synaptic_strength()[target_id]
    assert after_ltp >= before
    assert all(ch.new_weight in states for ch in rep_ltp.updated_synapses)

    # Negative reinforcement depresses weight down to a valid discrete MRAM state
    rep_ltd = brain.reinforce(res.trace_id, reward=-1.0, doc_id=target_id)
    after_ltd = brain.store.get_doc_synaptic_strength()[target_id]
    assert after_ltd <= after_ltp
    assert all(ch.new_weight in states for ch in rep_ltd.updated_synapses)
    brain.close()


def test_float_stdp_reorders_after_reinforcement() -> None:
    brain = NeuromorphicMemory(storage_path=":memory:", plasticity_mode="float")
    brain.ingest_texts(
        [
            "Alpha note on general neural network graphs and vectors.",
            "Beta note on general neural network graphs and vectors with extra telemetry.",
        ]
    )
    q = "general neural network graphs vectors"
    r0 = brain.query(q, top_k=2)
    second_id = r0.documents[1].doc_id
    first_id = r0.documents[0].doc_id

    for _ in range(5):
        r = brain.query(q, top_k=2)
        brain.reinforce(r.trace_id, reward=+1.0, doc_id=second_id)
        brain.reinforce(r.trace_id, reward=-0.8, doc_id=first_id)

    r_after = brain.query(q, top_k=2)
    assert r_after.documents[0].doc_id == second_id
    brain.close()


def test_arabic_and_code_routing() -> None:
    brain = NeuromorphicMemory(storage_path=":memory:", use_qdrant=False)
    brain.ingest_texts(
        [
            "الحوسبة العصبية تحاكي النبضات الكهربائية في الدماغ البشري بكفاءة طاقة عالية.",
            "Write a Python FastAPI server with pytest unit tests and Qdrant client.",
        ]
    )
    r_ar = brain.query("كيف تعمل الحوسبة العصبية والنبضات الكهربائية؟", top_k=1)
    assert "العصبية" in r_ar.documents[0].text

    r_code = brain.query("debug Python pytest Qdrant API server", top_k=1)
    assert r_code.route == "code"
    brain.close()


def test_mcp_json_rpc_interface(tmp_path: Path) -> None:
    brain = NeuromorphicMemory(storage_path=":memory:", use_qdrant=False)
    init = handle_rpc(brain, {"jsonrpc": "2.0", "id": 1, "method": "initialize"})
    assert init is not None and init["result"]["serverInfo"]["name"] == "neuromorphic-rag-lite"

    tools = handle_rpc(brain, {"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
    assert tools is not None and len(tools["result"]["tools"]) == 8

    ing = handle_rpc(
        brain,
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {"name": "ingest_memory", "arguments": {"texts": SAMPLE_DOCS}},
        },
    )
    assert ing is not None and json.loads(ing["result"]["content"][0]["text"])["count"] == 4

    qres = handle_rpc(
        brain,
        {
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {"name": "spike_query", "arguments": {"query": "Qdrant RRF BM25", "top_k": 2}},
        },
    )
    data = json.loads(qres["result"]["content"][0]["text"])
    assert data["trace_id"].startswith("tr_")
    assert len(data["documents"]) == 2
    brain.close()


def test_obsidian_vault_ingestion_wires_wikilinks(tmp_path: Path) -> None:
    vault = tmp_path / "vault"
    vault.mkdir()
    (vault / "Quantum_Memory.md").write_text(
        "---\ntitle: Quantum Memory\ntags: [quantum, non_markovian]\n---\n"
        "Open quantum systems preserve coherence via [[Synaptic_Plasticity]] and #memory_backflow.",
        encoding="utf-8",
    )
    (vault / "Synaptic_Plasticity.md").write_text(
        "# Synaptic Plasticity\nSTDP and MRAM-8 weights link directly back to [[Quantum_Memory|QM]].",
        encoding="utf-8",
    )
    brain = NeuromorphicMemory(storage_path=tmp_path / "brain", use_qdrant=False)
    rep = brain.ingest_obsidian_vault(vault, wikilink_weight=0.84)
    assert rep.files_ingested == 2
    assert rep.wikilinks_wired == 2
    assert rep.tag_synapses_wired >= 3
    res = brain.query("Quantum coherence and memory backflow", top_k=2)
    assert len(res.documents) == 2
    brain.close()


def test_homeostatic_synaptic_scaling_prevents_saturation() -> None:
    brain = NeuromorphicMemory(storage_path=":memory:", plasticity_mode="float", use_qdrant=False)
    ids = brain.ingest_texts(SAMPLE_DOCS)
    # Saturate one pathway via repeated strong LTP
    for _ in range(8):
        r = brain.query("MRAM discrete conductance", top_k=2)
        brain.reinforce(r.trace_id, reward=+1.0, doc_id=ids[3])
    hrep = brain.apply_homeostasis(target_mean=0.52, strength=0.65)
    assert hrep.scaled_synapses >= 1
    assert hrep.max_after <= hrep.max_before
    brain.close()


def test_multi_agent_shared_synaptic_graph(tmp_path: Path) -> None:
    shared_dir = tmp_path / "shared_brain"
    research_agent = NeuromorphicMemory(storage_path=shared_dir, use_qdrant=False)
    research_agent.ingest_texts(SAMPLE_DOCS)
    r_res = research_agent.query("Non-Markovian quantum backflow", top_k=2, agent_id="research_agent")
    research_agent.reinforce(r_res.trace_id, reward=+1.0, agent_id="research_agent")

    # Second agent opens the exact same SQLite WAL graph and inherits learned weights immediately
    coder_agent = NeuromorphicMemory(storage_path=shared_dir, use_qdrant=False)
    c_res = coder_agent.query("Qdrant hybrid BM25 ranking", top_k=2, agent_id="coder_agent")
    coder_agent.reinforce(c_res.trace_id, reward=+1.0, agent_id="coder_agent")

    contrib = coder_agent.get_agent_contributions()
    assert "research_agent" in contrib and contrib["research_agent"]["traces"] >= 1
    assert "coder_agent" in contrib and contrib["coder_agent"]["traces"] >= 1
    research_agent.close()
    coder_agent.close()


def test_multimodal_spiking_nodes() -> None:
    brain = NeuromorphicMemory(storage_path=":memory:", vector_dim=16, use_qdrant=False)
    vec_img = [0.25] * 16
    vec_aud = [0.1] * 8 + [0.4] * 8
    ids = brain.ingest_multimodal(
        [
            {"text": "3D diagram of MRAM vortex synaptic array", "modality": "image", "vector": vec_img, "title": "MRAM Array Diagram"},
            {"text": "Lecture audio clip explaining STDP plasticity timing", "modality": "audio", "vector": vec_aud, "title": "STDP Lecture Audio"},
        ]
    )
    assert len(ids) == 2
    res = brain.query("STDP lecture audio timing", top_k=2)
    assert len(res.documents) == 2
    assert any(d.metadata.get("modality") == "audio" for d in res.documents)
    brain.close()


def test_kuramoto_biophysical_coherence_bridge() -> None:
    brain = NeuromorphicMemory(storage_path=":memory:", use_qdrant=False)
    brain.ingest_texts(SAMPLE_DOCS)
    crep = brain.measure_coherence(steps=30, coupling=2.2, dissipation=0.05)
    assert 0.0 <= crep.order_parameter_r <= 1.0
    assert 0.0 <= crep.dissipation_index <= 1.0
    assert crep.node_count >= 4
    assert len(crep.trajectory_r) == 31
    assert crep.engine == "numpy-kuramoto"
    brain.close()
