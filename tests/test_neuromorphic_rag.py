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
    assert tools is not None and len(tools["result"]["tools"]) == 5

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
