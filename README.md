# 🧠 neuromorphic-rag-lite

**Event-driven, self-organizing RAG memory powered by Leaky Integrate-and-Fire (LIF) neurons, online STDP & multistate MRAM synaptic plasticity, Qdrant Hybrid RRF, native MCP tools, and interactive 3D topology maps.**

[![PyPI version](https://img.shields.io/pypi/v/neuromorphic-rag-lite.svg?color=brightgreen)](https://pypi.org/project/neuromorphic-rag-lite/)
[![CI Tests](https://github.com/engineerhossam5/neuromorphic-rag-lite/actions/workflows/ci.yml/badge.svg)](https://github.com/engineerhossam5/neuromorphic-rag-lite/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](https://opensource.org/licenses/MIT)
[![Qdrant](https://img.shields.io/badge/Vector%20DB-Qdrant%20Hybrid-red.svg)](https://qdrant.tech/)
[![Live Interactive Lab](https://img.shields.io/badge/Live%20Lab-rag.aether88.com-00d4ff)](https://rag.aether88.com)
[![Hugging Face Spaces](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Live%20Sandbox-yellow)](https://huggingface.co/spaces/engineerhossam5/neuromorphic-rag-lite)
[![Aether Ecosystem](https://img.shields.io/badge/Ecosystem-Aether369QSAM-purple)](https://aether88.com)

> **Static RAG forgets what works. Heavy SNN frameworks aren't built for retrieval.**  
> `neuromorphic-rag-lite` bridges both: it routes queries through a lightweight CPU spiking graph in sub-millisecond latency, retrieves via **Qdrant Hybrid search (Dense + BM25 RRF)**, and **rewires its own synaptic weights in real time** using continuous STDP or **8-state non-volatile MRAM-inspired quantized plasticity** — without retraining any LLM.

![3D Synaptic Vector Map Demo](docs/assets/synaptic_map_3d_preview.gif)

---

## ⚡ Why Neuromorphic RAG?

Traditional vector databases treat every retrieval from scratch with static cosine similarity. Meanwhile, academic Spiking Neural Network libraries (`snnTorch`, `SpikingJelly`) require heavy PyTorch training loops unsuitable for plug-and-play agent memory.

`neuromorphic-rag-lite` introduces a **biological memory layer** on top of Qdrant that runs comfortably on standard CPUs and leaves your 4 GB VRAM GPU completely free for local LLMs:

- **Sub-Millisecond Event-Driven Routing (LIF + 2-Hop Spreading Activation):** Incoming English or Arabic queries trigger membrane potential integration across concept and route nodes (`fast` / `deep` / `code`), activating relevant memory coalitions before invoking an LLM.
- **Online STDP + Multistate MRAM Quantized Plasticity (`mram_multistate`):** Inspired by December 2026 research on *reconfigurable multistate MRAM synapses with vortex STNO neurons* (*Nature Communications Engineering*, DOI: `10.1038/s44172-026-00821-2`), synapses can snap to discrete non-volatile conductance levels (`memristive_levels=8`). Strong feedback triggers Long-Term Potentiation (**LTP**) or Depression (**LTD**), while sub-threshold noise is suppressed by switching hysteresis.
- **Hybrid Retrieval (Qdrant Dense + Sparse BM25 RRF):** Combines semantic embeddings with exact BM25 keyword matching via Reciprocal Rank Fusion so equations, DOIs, and technical identifiers are never lost.
- **Native MCP Server Included (`neuromorphic-rag-mcp`):** Zero-dependency JSON-RPC 2.0 Model Context Protocol server ready for **Hermes Desktop**, **Claude Desktop**, **Cursor**, and **Antigravity**.
- **Zero-Dependency Interactive 3D Topology Explorer:** Exports a self-contained HTML 3D canvas visualizing document vectors, firing LIF neurons, and live synaptic weights offline or inside Gradio.

---

## 🏗️ Architecture

```mermaid
flowchart LR
    Q[Incoming Query] --> LIF[LIF Spike Encoder & 2-Hop Spreading]
    LIF -->|Activated Coalition| QR[Qdrant Hybrid Search: Dense + BM25 RRF]
    LIF -->|Route Selection: fast / deep / code| LLM[Local or Cloud LLM]
    QR --> CTX[Synapse-Weighted Context]
    CTX --> LLM
    LLM --> OUT[Response / Tool Execution]
    OUT -->|LTP / LTD Reward| STDP[Online STDP / 8-State MRAM Plasticity]
    STDP -.->|Rewires SQLite WAL Synapses| LIF
    LIF --> MAP[Interactive 3D Synaptic Map]
    STDP --> MCP[Native MCP Server: Hermes / Claude / Cursor]
```

---

## 🚀 60-Second Quickstart

### Installation

```bash
pip install git+https://github.com/engineerhossam5/neuromorphic-rag-lite.git
```

*(Install with embedded Qdrant support — recommended)*
```bash
pip install "neuromorphic-rag-lite[qdrant] @ git+https://github.com/engineerhossam5/neuromorphic-rag-lite.git"
```

### Index, Route, Learn & Visualize in 20 Lines

```python
from neuromorphic_rag import NeuromorphicMemory

# 1. Initialize lightweight local memory (embedded Qdrant + SQLite WAL synapses)
brain = NeuromorphicMemory(
    storage_path="./local_brain",
    plasticity_mode="mram_multistate",  # or "float" for continuous STDP
    memristive_levels=8,
)

# 2. Ingest knowledge (builds hybrid dense+BM25 index & LIF concept/doc synapses)
brain.ingest_texts([
    "Non-Markovian open quantum systems exhibit memory backflow from structured environments.",
    "Multistate MRAM synapses quantize conductance into discrete non-volatile levels for noise resilience.",
    "Qdrant Reciprocal Rank Fusion merges dense semantic scores with sparse BM25 rankings.",
])

# 3. Spike-driven retrieval & routing (~0.1–2 ms CPU routing)
result = brain.query("How does memory backflow relate to multistate MRAM synapses?", top_k=2)
print("Selected Route:", result.route)
print("Spike Latency (ms):", round(result.routing_ms, 3))
for doc in result.documents:
    print(f"- [{doc.score:.3f}] {doc.text}")

# 4. Online STDP / MRAM reinforcement (strengthens useful synaptic pathways immediately)
report = brain.reinforce(result.trace_id, reward=+1.0)
print("Synapses rewired:", len(report.updated_synapses))

# 5. Export standalone interactive 3D synaptic & vector map
brain.export_3d_map("synaptic_map_3d.html")
```

---

## Using local Ollama embeddings

Run `ollama pull qwen3-embedding:0.6b`, then:

```python
from neuromorphic_rag.embedders import OllamaEmbedder
from neuromorphic_rag.memory import NeuromorphicMemory

embedder = OllamaEmbedder(model="qwen3-embedding:0.6b")
memory = NeuromorphicMemory(embedder=embedder, vector_dim=1024)
```

Set `vector_dim` to your model's output size (`len(embedder("test"))`).
--- 

## 🔌 Use as a Native MCP Server (Hermes / Claude / Cursor)

```json
{
  "mcpServers": {
    "neuromorphic-rag-lite": {
      "command": "neuromorphic-rag-mcp",
      "args": ["--storage", "./local_brain", "--mode", "mram_multistate"]
    }
  }
}
```

Exposes **14 tools** out of the box (`v0.3.0`): `ingest_memory`, `ingest_external_quarantine`, `ingest_obsidian_vault`, `spike_query` (with Epistemic Confidence Gate), `reinforce_synapse`, `supersede_memory`, `explain_trace`, `snapshot_memory`, `rollback_memory`, `consolidate_memory`, `apply_homeostasis`, `measure_coherence`, `export_3d_map`, and `get_memory_stats`.

---

## ✨ What's New in `v0.3.0`

1. **Inhibitory Synapses & Contradiction Resolution (`supersede`):** Negative synaptic weights down to `-1.0` plus temporal decay suppress outdated facts cleanly in favor of verified updates.
2. **Epistemic Confidence Gate (`confidence`, `coherence_r`, `rank_gap`, `recommended_action`):** Every `query()` computes **Collective Phase Coherence** (Kuramoto $R(t)$) and top-rank separation to emit `high` / `medium` / `low` confidence guidance.
3. **Atomic WAL Snapshots, Rollback, Explainability & Consolidation (`snapshot`, `rollback`, `explain`, `consolidate`):** Online `sqlite3.Connection.backup()` state travel, full causal trace auditing, and offline sleep consolidation.
4. **External Quarantine Tier (`ingest_external_quarantine`, `max_drift=0.08`):** Untrusted external inputs cannot hijack synaptic weights until verified and promoted.
5. **Versioned SQLite Migrations (`PRAGMA user_version = 3`) & Multi-Threaded WAL Locking.**

## ✨ Previous `v0.2.0` Highlights

1. **Obsidian & Zettelkasten Vault Ingestion (`ingest_obsidian_vault`):** Parses `.md` notes, frontmatter, `#tags`, and `[[Wikilinks]]`, automatically wiring high-weight bidirectional synapses so your agent inherits your personal knowledge graph instantly.
2. **Biological Homeostatic Synaptic Scaling (`apply_homeostasis`):** Multiplicative normalization prevents Winner-Takes-All weight saturation across months of 24/7 operation.
3. **Multi-Agent Shared Synaptic Graph (`agent_id` + SQLite WAL):** Multiple specialized agents (`research_agent`, `coder_agent`, `marketing_agent`) share and reinforce one concurrent-safe synaptic graph (`get_agent_contributions()`).
4. **Multimodal Spiking Nodes (`ingest_multimodal`):** Combine `text`, `image`, and `audio` memory nodes with custom embeddings (e.g., `embeddinggemma-2` or CLIP).
5. **Biophysical Collective Phase Coherence Bridge (`measure_coherence`):** Computes live **Collective Phase Coherence** $R(t)$ (Kuramoto coupled oscillators) vs. dissipation directly over your synaptic graph (pure NumPy out of the box, optional `Brian2` via `pip install "neuromorphic-rag-lite[bio]"`).

---

## 📊 Verified Local Benchmark (`benchmarks/run_benchmark.py`)

Measured locally on consumer hardware (embedded `qdrant-hybrid` backend, CPU-only routing, 0% GPU load):

| Metric | Static Hybrid RAG | Continuous Float STDP | **Multistate MRAM-8 STDP** |
| :--- | :---: | :---: | :---: |
| **LIF Routing Latency (Median / P95)** | N/A | `0.12 ms` / `0.16 ms` | **`0.12 ms` / `0.16 ms`** |
| **Mean Weight Drift under 16 Sub-Threshold Noise Events** | Static (`0.0` adaptation) | `0.0360` | **`0.0000` (100% hysteresis suppression)** |
| **Target Retrieval Score (After Learning + Noise)** | `0.7688` | `0.8815` | **`0.9163` (+19.2% over static)** |
| **GPU VRAM Required** | 0 MB | 0 MB | **0 MB (leaves 4 GB GPU free for LLMs)** |

Reproduce locally:
```bash
python benchmarks/run_benchmark.py
```

---

## 🌐 Try It Live Without Installing

Launch the **3-Tab Interactive Sandbox** directly in your browser (zero install):
👉 **[Live Interactive Lab — rag.aether88.com](https://rag.aether88.com)** | **[Hugging Face Spaces Mirror](https://huggingface.co/spaces/engineerhossam5/neuromorphic-rag-lite)**

1. **Live Spike & Retrieval Playground** — Watch LIF neurons fire and Qdrant Hybrid RRF rank passages in milliseconds.
2. **Online STDP & MRAM Plasticity Lab** — Click `👍 Helpful (LTP)` or `👎 Irrelevant (LTD)` and watch synaptic weights and rankings shift instantly with zero retraining.
3. **Interactive 3D Synaptic Map** — Drag, zoom, and inspect live glowing synaptic edges.

---

## 🗺️ Roadmap

- [x] **v0.1.0:** LIF 2-hop router, online Float STDP & 8-state MRAM quantized plasticity, Qdrant Hybrid RRF, native MCP stdio server, 3D interactive HTML canvas, Live Browser Sandbox.
- [x] **v0.2.0:** PyPI OIDC Trusted Publishing (`pip install neuromorphic-rag-lite`), `ingest_obsidian_vault` (`[[Wikilinks]]`), Homeostatic Synaptic Scaling, Multi-Agent Shared SQLite WAL Graph, Multimodal Spiking Nodes, and Kuramoto / `Brian2` Biophysical Coherence Bridge (`8` MCP tools + `https://rag.aether88.com`).
- [ ] **v0.3.0:** Encrypted Cloud Synaptic Sync (`aether369QSAM` Enterprise), real-time WebSocket 3D spike telemetry, and DSPy self-optimizing routing prompts.

---

## 🌟 Ecosystem & Contact

Part of the sovereign local AI & quantum-neuromorphic research ecosystem by **Hossam Mohieldien**:

- **Research & AI Learning Platform:** [aether88.com](https://aether88.com)
- **Sovereign Local Core Portal:** [aether0.com](https://aether0.com)
- **GitHub Organization:** [github.com/aether369QSAM](https://github.com/aether369QSAM)
- **Contact:** `aether@limitless369world.com`

Released under the **MIT License**. Contributions, benchmarks, and issues are warmly welcome!
