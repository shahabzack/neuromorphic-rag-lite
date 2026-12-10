"""Interactive 3-Tab Hugging Face Spaces Gradio Sandbox for neuromorphic-rag-lite.

Tabs:
  1. Live Spike & Retrieval Playground (LIF routing latency, fired neurons, Qdrant Hybrid RRF)
  2. Online STDP & Multistate MRAM Plasticity Lab (LTP/LTD buttons + live weight delta table)
  3. Interactive 3D Synaptic & Vector Topology Map (live-updating 3D canvas)
"""

from __future__ import annotations

import sys
from pathlib import Path

# Support running directly on Hugging Face Spaces without editable pip install
SRC_DIR = Path(__file__).resolve().parent / "src"
if SRC_DIR.exists() and str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import gradio as gr
from neuromorphic_rag import NeuromorphicMemory

SEED_CORPUS = [
    "Non-Markovian open quantum systems exhibit structured memory backflow from the environment, exceeding classical Markovian thermal bounds.",
    "Reconfigurable multistate MRAM synapses with vortex STNO neurons quantize synaptic weights into discrete non-volatile levels for superior noise resilience.",
    "Spike-Timing-Dependent Plasticity (STDP) strengthens useful pathways via Long-Term Potentiation (LTP) and suppresses irrelevant paths via Long-Term Depression (LTD).",
    "Qdrant Reciprocal Rank Fusion (RRF) merges dense semantic vector search with sparse BM25 keyword rankings so technical formulas are never missed.",
    "Leaky Integrate-and-Fire (LIF) neurons integrate sensory currents with passive membrane leak and propagate 2-hop spreading activation in under 5 ms on CPU.",
    "Psychoneuroimmunology models chronic somatic stress cascades as coupled neural-autonomic-immune feedback loops.",
    "Chiral magnetic conductivity in tight-binding Dirac semimetals reveals strong orthogonal magnetic field coupling.",
    "Native Model Context Protocol (MCP) tools allow Hermes, Claude, Cursor, and local LLMs to read and reinforce biological synaptic memory directly.",
]

EXAMPLE_QUERIES = [
    "How does non-Markovian memory backflow relate to multistate MRAM synaptic timing?",
    "Combine Qdrant RRF hybrid search with Python LIF spike routing and MCP",
    "Explain somatic stress cascades in psychoneuroimmunology",
]


def _make_brain(mode: str = "mram_multistate") -> NeuromorphicMemory:
    brain = NeuromorphicMemory(
        storage_path=":memory:",
        plasticity_mode="mram_multistate" if mode == "mram_multistate" else "float",
        memristive_levels=8,
        use_qdrant=True,
    )
    brain.ingest_texts(SEED_CORPUS)
    return brain


BRAIN = _make_brain("mram_multistate")
LAST_STATE = {"trace_id": "", "top_doc_id": "", "last_query": EXAMPLE_QUERIES[0]}


def run_query(query: str, top_k: int, plasticity_mode: str):
    BRAIN.store.plasticity_mode = "mram_multistate" if plasticity_mode == "mram_multistate" else "float"
    res = BRAIN.query(query, top_k=int(top_k))
    LAST_STATE["trace_id"] = res.trace_id
    LAST_STATE["last_query"] = query
    LAST_STATE["top_doc_id"] = res.documents[0].doc_id if res.documents else ""

    summary = (
        f"### ⚡ Spike Routing Summary\n"
        f"- **Selected Route:** `{res.route}`\n"
        f"- **LIF Routing Latency:** `{res.routing_ms:.2f} ms` (CPU-only)\n"
        f"- **Trace ID:** `{res.trace_id}`\n"
        f"- **Backend:** `{BRAIN.retriever.backend}` | **Plasticity Mode:** `{BRAIN.store.plasticity_mode}`"
    )

    neuron_rows = [
        [n.node_id, n.node_type, n.label[:42], f"{n.membrane_potential:.3f}", f"{n.threshold:.2f}", f"Hop {n.hop}"]
        for n in res.fired_neurons[:10]
    ]
    doc_rows = [
        [idx + 1, d.doc_id, f"{d.score:.4f}", f"{d.dense_score:.3f}", f"{d.bm25_score:.3f}", f"{d.synaptic_boost:+.3f}", d.text]
        for idx, d in enumerate(res.documents)
    ]
    doc_choices = [f"{d.doc_id} — {d.text[:65]}..." for d in res.documents]
    selected_choice = doc_choices[0] if doc_choices else None
    map_html = BRAIN.render_3d_html(height_px=540)
    return (
        summary,
        neuron_rows,
        doc_rows,
        gr.update(choices=doc_choices, value=selected_choice),
        map_html,
    )


def apply_feedback(selected_doc: str, reward: float, plasticity_mode: str):
    if not LAST_STATE["trace_id"]:
        return "Run a query in Tab 1 first to generate a spike trace.", [], [], BRAIN.render_3d_html(height_px=540)

    target_doc_id = selected_doc.split(" — ", 1)[0].strip() if selected_doc else LAST_STATE["top_doc_id"]
    mode = "mram_multistate" if plasticity_mode == "mram_multistate" else "float"
    rep = BRAIN.reinforce(
        trace_id=LAST_STATE["trace_id"],
        reward=float(reward),
        doc_id=target_doc_id,
        mode_override=mode,
    )
    delta_rows = [
        [
            c.src_id,
            c.dst_id,
            f"{c.old_weight:.4f}",
            f"{c.new_weight:.4f}",
            f"{c.delta:+.4f}",
            f"State {c.state_index}/7" if c.state_index is not None else "Continuous",
        ]
        for c in rep.updated_synapses
    ]
    # Re-run last query immediately so user sees live re-ranking!
    res = BRAIN.query(LAST_STATE["last_query"], top_k=4)
    LAST_STATE["trace_id"] = res.trace_id
    reranked_rows = [
        [idx + 1, d.doc_id, f"{d.score:.4f}", f"{d.synaptic_boost:+.3f}", d.text]
        for idx, d in enumerate(res.documents)
    ]
    kind = "LTP (Strengthened)" if reward > 0 else "LTD (Suppressed)"
    msg = (
        f"### 🧬 Online Plasticity Applied: `{kind}` ({reward:+.1f})\n"
        f"- **Target Document:** `{target_doc_id}` | **Mode:** `{rep.plasticity_mode}`\n"
        f"- **Synapses Rewired:** `{len(rep.updated_synapses)}` (No model retraining required!)"
    )
    return msg, delta_rows, reranked_rows, BRAIN.render_3d_html(height_px=540)


def ingest_custom_doc(new_text: str):
    clean = (new_text or "").strip()
    if not clean:
        return "Enter a passage to ingest.", BRAIN.render_3d_html(height_px=540)
    ids = BRAIN.ingest_texts([clean])
    st = BRAIN.stats()
    return (
        f"✅ Ingested `{ids[0]}` into `{st['backend']}` — Total Docs: **{st['documents']}**, Nodes: **{st['nodes']}**, Synapses: **{st['synapses']}**.",
        BRAIN.render_3d_html(height_px=540),
    )


def build_demo() -> gr.Blocks:
    with gr.Blocks(title="neuromorphic-rag-lite — Live Sandbox", theme=gr.themes.Soft()) as demo:
        gr.Markdown(
            """
            # 🧠 `neuromorphic-rag-lite` — Live Neuromorphic RAG Sandbox
            **Sub-5ms CPU LIF Spike Routing • Online STDP & Multistate MRAM Plasticity • Qdrant Hybrid RRF • Interactive 3D Topology**  
            Built by [Hossam Mohieldien](https://github.com/engineerhossam5/neuromorphic-rag-lite) · [Aether369QSAM](https://github.com/aether369QSAM) · [aether88.com](https://aether88.com) · [aether0.com](https://aether0.com)
            """
        )

        with gr.Row():
            mode_radio = gr.Radio(
                choices=["mram_multistate", "float"],
                value="mram_multistate",
                label="Synaptic Plasticity Mode",
                info="mram_multistate uses 8 discrete non-volatile conductance states (Nature Comm. Eng., Dec 2026) for noise resilience.",
            )

        with gr.Tabs():
            with gr.Tab("1. ⚡ Live Spike & Retrieval Playground"):
                with gr.Row():
                    query_box = gr.Textbox(
                        value=EXAMPLE_QUERIES[0],
                        label="Query Stimulus",
                        placeholder="Ask a technical, quantum, neuromorphic, or coding question...",
                        scale=4,
                    )
                    topk_slider = gr.Slider(1, 6, value=4, step=1, label="Top-K", scale=1)
                gr.Examples(examples=[[q] for q in EXAMPLE_QUERIES], inputs=[query_box])
                run_btn = gr.Button("⚡ Fire LIF Spikes & Retrieve", variant="primary")
                summary_md = gr.Markdown()
                fired_tbl = gr.Dataframe(
                    headers=["Node ID", "Type", "Label", "V_m", "Threshold", "Hop"],
                    label="Fired LIF Neurons (2-Hop Spreading Activation)",
                )
                docs_tbl = gr.Dataframe(
                    headers=["Rank", "Doc ID", "Final Score", "Dense", "BM25", "Synaptic Boost", "Passage"],
                    label="Retrieved Documents (Qdrant Hybrid RRF + Synaptic Modulation)",
                )
                with gr.Accordion("➕ Add Your Own Knowledge Passage Live", open=False):
                    custom_txt = gr.Textbox(label="New Knowledge Passage", lines=2)
                    add_btn = gr.Button("Ingest into Hybrid Memory + Synaptic Graph")
                    add_status = gr.Markdown()

            with gr.Tab("2. 🧬 Online STDP & MRAM Plasticity Lab"):
                gr.Markdown("Select a retrieved document and send an online reward signal. Watch synaptic weights shift and the live ranking adapt **without retraining**.")
                doc_dropdown = gr.Dropdown(label="Target Document from Latest Query", choices=[])
                with gr.Row():
                    ltp_btn = gr.Button("👍 Helpful (LTP +1.0)", variant="primary")
                    ltd_btn = gr.Button("👎 Irrelevant (LTD -0.6)", variant="stop")
                fb_status = gr.Markdown()
                delta_tbl = gr.Dataframe(
                    headers=["Pre-Synaptic", "Post-Synaptic", "Old Weight", "New Weight", "Delta", "MRAM State"],
                    label="Live Synaptic Weight Changes",
                )
                rerank_tbl = gr.Dataframe(
                    headers=["New Rank", "Doc ID", "Updated Score", "Synaptic Boost", "Passage"],
                    label="Immediate Re-Ranked Results for Same Query",
                )

            with gr.Tab("3. 🌐 Interactive 3D Synaptic Map"):
                gr.Markdown("Drag to rotate • Scroll to zoom • Hover nodes for spike counts. Golden edges glow where LIF spikes fired and thicken after STDP LTP.")
                map_html_view = gr.HTML(value=BRAIN.render_3d_html(height_px=540))

        run_btn.click(
            fn=run_query,
            inputs=[query_box, topk_slider, mode_radio],
            outputs=[summary_md, fired_tbl, docs_tbl, doc_dropdown, map_html_view],
        )
        ltp_btn.click(
            fn=lambda sel, m: apply_feedback(sel, +1.0, m),
            inputs=[doc_dropdown, mode_radio],
            outputs=[fb_status, delta_tbl, rerank_tbl, map_html_view],
        )
        ltd_btn.click(
            fn=lambda sel, m: apply_feedback(sel, -0.6, m),
            inputs=[doc_dropdown, mode_radio],
            outputs=[fb_status, delta_tbl, rerank_tbl, map_html_view],
        )
        add_btn.click(
            fn=ingest_custom_doc,
            inputs=[custom_txt],
            outputs=[add_status, map_html_view],
        )
        demo.load(
            fn=run_query,
            inputs=[query_box, topk_slider, mode_radio],
            outputs=[summary_md, fired_tbl, docs_tbl, doc_dropdown, map_html_view],
        )
    return demo


if __name__ == "__main__":
    build_demo().launch()
