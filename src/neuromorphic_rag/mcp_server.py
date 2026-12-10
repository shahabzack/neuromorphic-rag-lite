"""Zero-dependency JSON-RPC 2.0 MCP (Model Context Protocol) stdio server.

Allows Hermes, Claude Desktop, Cursor, and Antigravity agents to plug directly
into a live NeuromorphicMemory instance with zero external MCP SDK required.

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
        "description": "Ingest one or more knowledge passages into the neuromorphic hybrid vector+synapse graph.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "texts": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["texts"],
        },
    },
    {
        "name": "spike_query",
        "description": "Route a query through LIF neurons and retrieve top-K documents via Qdrant Hybrid RRF + STDP weights.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "top_k": {"type": "integer", "default": 3},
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
            },
            "required": ["trace_id", "reward"],
        },
    },
    {
        "name": "export_3d_map",
        "description": "Export the current 3D synaptic & vector topology map to an interactive HTML file.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "output_path": {"type": "string", "default": "synaptic_map_3d.html"},
            },
        },
    },
    {
        "name": "get_memory_stats",
        "description": "Return node, synapse, trace, backend, and plasticity mode statistics.",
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
                "serverInfo": {"name": "neuromorphic-rag-lite", "version": "0.1.0"},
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
            elif name == "spike_query":
                res = brain.query(str(args["query"]), top_k=int(args.get("top_k", 3)))
                payload = {
                    "trace_id": res.trace_id,
                    "route": res.route,
                    "routing_ms": res.routing_ms,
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
                )
                payload = {
                    "trace_id": rep.trace_id,
                    "plasticity_mode": rep.plasticity_mode,
                    "updated_count": len(rep.updated_synapses),
                    "changes": [
                        {"src": c.src_id, "dst": c.dst_id, "old": c.old_weight, "new": c.new_weight, "state": c.state_index}
                        for c in rep.updated_synapses[:10]
                    ],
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
                "result": {
                    "isError": True,
                    "content": [{"type": "text", "text": f"Error: {exc}"}],
                },
            }

    return {
        "jsonrpc": "2.0",
        "id": req_id,
        "error": {"code": -32601, "message": f"Method not found: {method}"},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="neuromorphic-rag-lite MCP stdio server")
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
