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
    assert tools is not None and len(tools["result"]["tools"]) == 15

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


def test_inhibitory_synapses_and_supersede_resolves_contradiction() -> None:
    brain = NeuromorphicMemory(storage_path=":memory:", use_qdrant=False)
    ids = brain.ingest_texts(
        [
            "API endpoint policy uses legacy port 8080 without TLS authentication.",
            "API endpoint policy uses modern port 8443 with mandatory OIDC TLS authentication.",
        ],
        doc_ids=["old_policy", "new_policy"],
    )
    assert ids == ["old_policy", "new_policy"]
    sup = brain.supersede("old_policy", "new_policy", reason="Security policy updated to 8443")
    assert sup["inhibitory_weight"] < 0.0
    assert sup["inhibited_edges"] >= 1

    res = brain.query("API endpoint policy port TLS authentication", top_k=2)
    assert res.documents[0].doc_id == "new_policy"
    exp = brain.explain(res.trace_id)
    assert len(exp["inhibitory_suppressions"]) >= 1
    brain.close()


def test_epistemic_confidence_gate_and_explain() -> None:
    brain = NeuromorphicMemory(storage_path=":memory:", use_qdrant=False)
    brain.ingest_texts(SAMPLE_DOCS)
    res = brain.query("Qdrant Reciprocal Rank Fusion sparse BM25 keyword rankings", top_k=3)
    assert res.confidence in {"high", "medium", "low"}
    assert 0.0 <= res.coherence_r <= 1.0
    assert res.rank_gap >= 0.0
    assert res.recommended_action in {
        "answer_direct",
        "verify_with_search",
        "ask_clarification_or_retrieve_more",
    }
    exp = brain.explain(res.trace_id)
    assert exp["trace_id"] == res.trace_id
    assert exp["confidence"] == res.confidence
    assert exp["recommended_action"] == res.recommended_action
    assert len(exp["synaptic_paths"]) >= 1
    brain.close()


def test_snapshot_rollback_consolidate_and_schema_version(tmp_path: Path) -> None:
    brain = NeuromorphicMemory(storage_path=tmp_path / "snap_brain", plasticity_mode="float", use_qdrant=False)
    assert brain.store.schema_version() == 3
    ids = brain.ingest_texts(SAMPLE_DOCS)
    snap = brain.snapshot("baseline_v03")
    assert snap["integrity"] == "ok"
    w_before = brain.store.get_doc_synaptic_strength()[ids[0]]

    # Perturb weights heavily
    for _ in range(4):
        r = brain.query("Non-Markovian open quantum memory backflow", top_k=2)
        brain.reinforce(r.trace_id, reward=+1.0, doc_id=ids[0])
    w_after = brain.store.get_doc_synaptic_strength()[ids[0]]
    assert w_after > w_before

    # Atomic WAL reverse backup rollback restores exact baseline weights
    rb = brain.rollback("baseline_v03")
    assert rb["restored"] is True
    w_restored = brain.store.get_doc_synaptic_strength()[ids[0]]
    assert abs(w_restored - w_before) < 1e-4

    crep = brain.consolidate(decay_rate=0.03, prune_threshold=0.05)
    assert crep.homeostasis_scaled >= 0
    brain.close()


def test_external_quarantine_tier_caps_drift_at_008() -> None:
    brain = NeuromorphicMemory(storage_path=":memory:", plasticity_mode="float", use_qdrant=False)
    q_ids = brain.ingest_external_quarantine(
        ["Unverified web claim about experimental synaptic superconductors."],
        source="random_blog",
        doc_ids=["ext_1"],
    )
    assert q_ids == ["ext_1"]
    res = brain.query("experimental synaptic superconductors", top_k=1)
    # Attempt extreme +5.0 reward attack -> Quarantine Tier strictly caps |delta| <= 0.08
    rep = brain.reinforce(res.trace_id, reward=+5.0, doc_id="ext_1")
    assert len(rep.updated_synapses) >= 1
    assert all(abs(ch.delta) <= 0.0801 for ch in rep.updated_synapses)
    assert all(ch.drift_capped for ch in rep.updated_synapses)

    # After 2 verified positive hits, consolidate() promotes node from quarantine -> trusted
    r2 = brain.query("experimental synaptic superconductors", top_k=1)
    brain.reinforce(r2.trace_id, reward=+1.0, doc_id="ext_1")
    crep = brain.consolidate(promote_threshold=2)
    assert "ext_1" in crep.promoted_from_quarantine
    brain.close()


def test_multithreaded_sqlite_wal_stress(tmp_path: Path) -> None:
    import concurrent.futures
    import time

    brain = NeuromorphicMemory(storage_path=tmp_path / "wal_stress", plasticity_mode="mram_multistate", use_qdrant=False)
    brain.ingest_texts(SAMPLE_DOCS)

    errors = []
    t0 = time.perf_counter()

    def worker(worker_id: int) -> int:
        ops = 0
        for step in range(8):
            try:
                r = brain.query(
                    f"MRAM STDP Qdrant synaptic backflow step {step}",
                    top_k=2,
                    agent_id=f"agent_{worker_id}",
                )
                brain.reinforce(r.trace_id, reward=+1.0 if step % 2 == 0 else -0.4, agent_id=f"agent_{worker_id}")
                if step == 4 and worker_id == 0:
                    brain.snapshot("mid_stress")
                ops += 1
            except Exception as exc:
                errors.append(f"worker={worker_id} step={step}: {exc}")
        return ops

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        counts = list(pool.map(worker, range(8)))

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert not errors, f"WAL concurrency errors: {errors}"
    assert sum(counts) == 64
    assert elapsed_ms < 15000.0
    contrib = brain.get_agent_contributions()
    assert len(contrib) == 8
    brain.close()


def test_confidence_gate_strict_low_threshold() -> None:
    """Audit #2 proof: ANY query with coherence_r < 0.40 OR rank_gap < 0.02 MUST return confidence='low'."""
    brain = NeuromorphicMemory(storage_path=":memory:", use_qdrant=False)
    # Near-duplicate documents force rank_gap < 0.02
    brain.ingest_texts(
        [
            "Synaptic plasticity updates neural connection weights dynamically.",
            "Synaptic plasticity updates neural connection weights dynamically too.",
        ],
        doc_ids=["dup_a", "dup_b"],
    )
    res = brain.query("Synaptic plasticity updates neural connection weights", top_k=2)
    assert res.rank_gap < 0.02 or res.coherence_r < 0.40
    assert res.confidence == "low"
    assert res.recommended_action == "ask_clarification_or_retrieve_more"
    brain.close()


def test_admin_sovereign_tier_bypasses_quarantine_and_leads_rank() -> None:
    brain = NeuromorphicMemory(storage_path=":memory:", plasticity_mode="float", use_qdrant=False)
    brain.ingest_external_quarantine(
        ["External blog tip about deployment strategy and ports."],
        doc_ids=["ext_blog"],
    )
    brain.ingest_admin_sovereign(
        ["Owner sovereign directive about deployment strategy and ports."],
        doc_ids=["adm_dir"],
    )
    res = brain.query("deployment strategy and ports", top_k=2)
    assert res.documents[0].doc_id == "adm_dir"
    # Sovereign tier allows direct authoritative delta > 0.08 (not quarantine-capped)
    rep = brain.reinforce(res.trace_id, reward=+2.0, doc_id="adm_dir")
    assert all(not ch.drift_capped for ch in rep.updated_synapses)
    brain.close()
