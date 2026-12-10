"""Zero-dependency JSON-RPC 2.0 MCP (Model Context Protocol) stdio server (v0.3.0 — 14 Tools).

Allows Hermes Desktop, Claude Desktop, Cursor, and Antigravity agents to plug directly
into a live NeuromorphicMemory v0.3.0 instance (Inhibitory Synapses, Epistemic Confidence Gate,
Quarantine Tier, Atomic Snapshots/Rollback, Explainability, Consolidation & Collective Phase Coherence).

Run:
    neuromorphic-rag-mcp --storage ./local_brain --mode mram_multistate
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any, Dict, List

from .memory import NeuromorphicMemory

TOOLS: List[Dict[str, Any]] = [
    {
        "name": "ingest_memory",
        "description": "Ingest trusted knowledge passages into the neuromorphic hybrid vector+synapse graph.",
        "inputSchema": {
            "type": "object",
            "properties": {"texts": {"type": "array", "items": {"type": "string"}}},
            "required": ["texts"],
        },
    },
    {
        "name": "ingest_external_quarantine",
        "description": "Ingest untrusted external web/agent texts into Quarantine Tier (max STDP drift capped at 0.08).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "texts": {"type": "array", "items": {"type": "string"}},
                "source": {"type": "string", "default": "external_web"},
            },
            "required": ["texts"],
        },
    },
    {
        "name": "ingest_admin_sovereign",
        "description": "Ingest owner's authoritative admin directives (trust_tier='admin_sovereign', no quarantine drift cap, priority weight 0.78).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "texts": {"type": "array", "items": {"type": "string"}},
                "source": {"type": "string", "default": "owner_admin_directive"},
            },
            "required": ["texts"],
        },
    },
    {
        "name": "ingest_obsidian_vault",
        "description": "Ingest an Obsidian or Zettelkasten Markdown vault and wire [[Wikilinks]] as high-weight synapses.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "vault_path": {"type": "string"},
                "wikilink_weight": {"type": "number", "default": 0.82},
            },
            "required": ["vault_path"],
        },
    },
    {
        "name": "spike_query",
        "description": "Route a query through LIF neurons, retrieve top-K docs via Qdrant Hybrid RRF, and return Epistemic Confidence Gate (high/medium/low + recommended_action).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "top_k": {"type": "integer", "default": 3},
                "agent_id": {"type": "string", "default": "default"},
            },
            "required": ["query"],
        },
    },
    {
        "name": "reinforce_synapse",
        "description": "Apply online STDP/MRAM reinforcement (LTP reward > 0, LTD reward < 0) to a previous trace_id.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "trace_id": {"type": "string"},
                "reward": {"type": "number"},
                "doc_id": {"type": "string"},
                "agent_id": {"type": "string"},
            },
            "required": ["trace_id", "reward"],
        },
    },
    {
        "name": "supersede_memory",
        "description": "Resolve contradictions by wiring negative inhibitory synapses (-0.85) + temporal decay against old_doc_id in favor of new_doc_id.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "old_doc_id": {"type": "string"},
                "new_doc_id": {"type": "string"},
                "reason": {"type": "string", "default": ""},
            },
            "required": ["old_doc_id", "new_doc_id"],
        },
    },
    {
        "name": "explain_trace",
        "description": "Return full causal explanation for a trace_id (fired neurons, synaptic paths, inhibitions, confidence gate).",
        "inputSchema": {
            "type": "object",
            "properties": {"trace_id": {"type": "string"}},
            "required": ["trace_id"],
        },
    },
    {
        "name": "snapshot_memory",
        "description": "Create an atomic SQLite WAL backup snapshot labeled with a string tag.",
        "inputSchema": {
            "type": "object",
            "properties": {"label": {"type": "string"}},
            "required": ["label"],
        },
    },
    {
        "name": "rollback_memory",
        "description": "Atomically restore synaptic state from a verified snapshot via reverse sqlite3.Connection.backup().",
        "inputSchema": {
            "type": "object",
            "properties": {"label": {"type": "string"}},
            "required": ["label"],
        },
    },
    {
        "name": "consolidate_memory",
        "description": "Run offline consolidation cycle (homeostasis + temporal leak + dead-edge pruning + quarantine promotion).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "decay_rate": {"type": "number", "default": 0.03},
                "prune_threshold": {"type": "number", "default": 0.05},
            },
        },
    },
    {
        "name": "apply_homeostasis",
        "description": "Apply biological homeostatic synaptic scaling to prevent Winner-Takes-All saturation.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "target_mean": {"type": "number", "default": 0.55},
                "strength": {"type": "number", "default": 0.4},
            },
        },
    },
    {
        "name": "measure_coherence",
        "description": "Measure Collective Phase Coherence R(t) (Kuramoto) and dissipation over the live synaptic graph.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "steps": {"type": "integer", "default": 40},
                "coupling": {"type": "number", "default": 1.6},
                "dissipation": {"type": "number", "default": 0.15},
            },
        },
    },
    {
        "name": "export_3d_map",
        "description": "Export the current 3D synaptic & vector topology map to an interactive HTML file.",
        "inputSchema": {
            "type": "object",
            "properties": {"output_path": {"type": "string", "default": "synaptic_map_3d.html"}},
        },
    },
    {
        "name": "get_memory_stats",
        "description": "Return schema_version, node, synapse, inhibitory, quarantine, trace, backend, and plasticity statistics.",
        "inputSchema": {"type": "object", "properties": {}},
    },
]


def handle_rpc(brain: NeuromorphicMemory, msg: Dict[str, Any]) -> Dict[str, Any] | None:
    """Process one JSON-RPC 2.0 MCP request."""
    req_id = msg.get("id")
    method = msg.get("method", "")
    params = msg.get("params") or {}

    if method == "notifications/initialized":
        return None

    if method == "initialize":
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": "2024-11-05",
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "neuromorphic-rag-lite", "version": "0.3.0"},
            },
        }

    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOLS}}

    if method == "tools/call":
        name = params.get("name")
        args = params.get("arguments") or {}
        try:
            if name == "ingest_memory":
                ids = brain.ingest_texts(args.get("texts", []))
                payload: Any = {"ingested_doc_ids": ids, "count": len(ids)}
            elif name == "ingest_external_quarantine":
                ids = brain.ingest_external_quarantine(args.get("texts", []), source=str(args.get("source", "external_web")))
                payload = {"quarantined_doc_ids": ids, "count": len(ids), "max_drift": 0.08}
            elif name == "ingest_admin_sovereign":
                ids = brain.ingest_admin_sovereign(args.get("texts", []), source=str(args.get("source", "owner_admin_directive")))
                payload = {"sovereign_doc_ids": ids, "count": len(ids), "trust_tier": "admin_sovereign"}
            elif name == "ingest_obsidian_vault":
                rep_v = brain.ingest_obsidian_vault(
                    vault_path=str(args["vault_path"]),
                    wikilink_weight=float(args.get("wikilink_weight", 0.82)),
                )
                payload = {
                    "files_ingested": rep_v.files_ingested,
                    "wikilinks_wired": rep_v.wikilinks_wired,
                    "tag_synapses_wired": rep_v.tag_synapses_wired,
                }
            elif name == "spike_query":
                res = brain.query(
                    str(args["query"]),
                    top_k=int(args.get("top_k", 3)),
                    agent_id=str(args.get("agent_id", "default")),
                )
                payload = {
                    "trace_id": res.trace_id,
                    "agent_id": res.agent_id,
                    "route": res.route,
                    "routing_ms": res.routing_ms,
                    "confidence": res.confidence,
                    "coherence_r": res.coherence_r,
                    "rank_gap": res.rank_gap,
                    "recommended_action": res.recommended_action,
                    "fired_neurons": [
                        {"id": n.node_id, "label": n.label, "v_m": n.membrane_potential, "hop": n.hop}
                        for n in res.fired_neurons[:8]
                    ],
                    "documents": [
                        {"doc_id": d.doc_id, "score": d.score, "text": d.text}
                        for d in res.documents
                    ],
                }
            elif name == "reinforce_synapse":
                rep = brain.reinforce(
                    trace_id=str(args["trace_id"]),
                    reward=float(args["reward"]),
                    doc_id=args.get("doc_id"),
                    agent_id=args.get("agent_id"),
                )
                payload = {
                    "trace_id": rep.trace_id,
                    "agent_id": rep.agent_id,
                    "plasticity_mode": rep.plasticity_mode,
                    "updated_count": len(rep.updated_synapses),
                    "changes": [
                        {
                            "src": c.src_id,
                            "dst": c.dst_id,
                            "old": c.old_weight,
                            "new": c.new_weight,
                            "delta": c.delta,
                            "state": c.state_index,
                            "drift_capped": c.drift_capped,
                        }
                        for c in rep.updated_synapses[:10]
                    ],
                }
            elif name == "supersede_memory":
                payload = brain.supersede(
                    old_doc_id=str(args["old_doc_id"]),
                    new_doc_id=str(args["new_doc_id"]),
                    reason=str(args.get("reason", "")),
                )
            elif name == "explain_trace":
                payload = brain.explain(str(args["trace_id"]))
            elif name == "snapshot_memory":
                payload = brain.snapshot(str(args["label"]))
            elif name == "rollback_memory":
                payload = brain.rollback(str(args["label"]))
            elif name == "consolidate_memory":
                crep_c = brain.consolidate(
                    decay_rate=float(args.get("decay_rate", 0.03)),
                    prune_threshold=float(args.get("prune_threshold", 0.05)),
                )
                payload = {
                    "homeostasis_scaled": crep_c.homeostasis_scaled,
                    "decayed_synapses": crep_c.decayed_synapses,
                    "pruned_synapses": crep_c.pruned_synapses,
                    "promoted_from_quarantine": crep_c.promoted_from_quarantine,
                }
            elif name == "apply_homeostasis":
                hrep = brain.apply_homeostasis(
                    target_mean=float(args.get("target_mean", 0.55)),
                    strength=float(args.get("strength", 0.40)),
                )
                payload = {
                    "scaled_synapses": hrep.scaled_synapses,
                    "mean_before": hrep.mean_before,
                    "mean_after": hrep.mean_after,
                    "max_before": hrep.max_before,
                    "max_after": hrep.max_after,
                }
            elif name == "measure_coherence":
                crep = brain.measure_coherence(
                    steps=int(args.get("steps", 40)),
                    coupling=float(args.get("coupling", 1.6)),
                    dissipation=float(args.get("dissipation", 0.15)),
                )
                payload = {
                    "order_parameter_r": crep.order_parameter_r,
                    "initial_r": crep.initial_r,
                    "dissipation_index": crep.dissipation_index,
                    "node_count": crep.node_count,
                    "edge_count": crep.edge_count,
                    "engine": crep.engine,
                }
            elif name == "export_3d_map":
                out = brain.export_3d_map(args.get("output_path", "synaptic_map_3d.html"))
                payload = {"exported_path": str(out)}
            elif name == "get_memory_stats":
                payload = brain.stats()
            else:
                raise ValueError(f"Unknown tool: {name}")

            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"content": [{"type": "text", "text": json.dumps(payload, ensure_ascii=False)}]},
            }
        except Exception as exc:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"isError": True, "content": [{"type": "text", "text": f"Error: {exc}"}]},
            }

    return {
        "jsonrpc": "2.0",
        "id": req_id,
        "error": {"code": -32601, "message": f"Method not found: {method}"},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="neuromorphic-rag-lite v0.3.0 MCP stdio server")
    parser.add_argument("--storage", default="./local_brain", help="Storage directory (or :memory:)")
    parser.add_argument("--mode", default="mram_multistate", choices=["mram_multistate", "float"])
    args = parser.parse_args()

    brain = NeuromorphicMemory(storage_path=args.storage, plasticity_mode=args.mode)
    try:
        for line in sys.stdin:
            line = line.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except json.JSONDecodeError:
                continue
            resp = handle_rpc(brain, msg)
            if resp is not None:
                sys.stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
                sys.stdout.flush()
    finally:
        brain.close()


if __name__ == "__main__":
    main()
