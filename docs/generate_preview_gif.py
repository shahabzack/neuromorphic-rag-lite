"""Generate an animated 3D rotating synaptic topology preview GIF using pure NumPy + Pillow."""

from __future__ import annotations

import math
import sys
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from neuromorphic_rag import NeuromorphicMemory
from neuromorphic_rag.visualizer_3d import SynapticMap3D


def main() -> None:
    brain = NeuromorphicMemory(storage_path=":memory:", plasticity_mode="mram_multistate", use_qdrant=False)
    brain.ingest_texts(
        [
            "Non-Markovian open quantum systems exhibit structured memory backflow.",
            "Multistate MRAM synapses with vortex STNO neurons stabilize synaptic weights.",
            "STDP adjusts synaptic strength dynamically via LTP and LTD spike timing.",
            "Qdrant Reciprocal Rank Fusion merges dense embeddings with sparse BM25.",
            "Leaky Integrate-and-Fire neurons route queries on CPU in milliseconds.",
            "Psychoneuroimmunology models somatic stress as coupled neural-immune signals.",
        ]
    )
    res = brain.query("How do multistate MRAM synapses improve STDP memory backflow?", top_k=3)
    brain.reinforce(res.trace_id, reward=+1.0)

    payload = SynapticMap3D.build_graph_payload(
        nodes=brain.store.get_all_nodes(),
        synapses=brain.store.get_all_synapses(),
        doc_coords=brain.retriever.get_vectors_3d(),
        fired_ids=[n.node_id for n in res.fired_neurons],
    )
    brain.close()

    w, h = 760, 420
    n_frames = 36
    frames = []

    for f in range(n_frames):
        img = Image.new("RGB", (w, h), (7, 11, 20))
        draw = ImageDraw.Draw(img, "RGBA")

        # Subtle background grid rings
        cx_bg, cy_bg = w // 2, h // 2
        for rad in (75, 145, 215):
            draw.ellipse(
                (cx_bg - rad, cy_bg - int(rad * 0.52), cx_bg + rad, cy_bg + int(rad * 0.52)),
                outline=(30, 41, 59, 90),
                width=1,
            )

        rot_y = (f / n_frames) * 2.0 * math.pi
        rot_x = 0.34 + 0.08 * math.sin(rot_y)
        cy, sy = math.cos(rot_y), math.sin(rot_y)
        cx, sx = math.cos(rot_x), math.sin(rot_x)
        pulse = 0.5 + 0.5 * math.sin(f * 0.55)

        proj = []
        for n in payload["nodes"]:
            x1 = n["x"] * cy - n["z"] * sy
            z1 = n["x"] * sy + n["z"] * cy
            y2 = n["y"] * cx - z1 * sx
            z2 = n["y"] * sx + z1 * cx + 5.8
            scale = 128.0 / max(1.6, z2)
            proj.append((w * 0.5 + x1 * scale, h * 0.53 - y2 * scale, z2, scale, n))

        # Draw synaptic edges
        for e in payload["edges"]:
            ax, ay, _, _, an = proj[e["s"]]
            bx, by, _, _, bn = proj[e["t"]]
            hot = an["fired"] or bn["fired"]
            weight = float(e["w"])
            if hot:
                col = (245, 158, 11, int(90 + 140 * weight))
                lw = max(1, int(round(1 + weight * 2.6)))
            else:
                col = (56, 189, 248, int(35 + 95 * weight))
                lw = max(1, int(round(weight * 1.8)))
            draw.line((ax, ay, bx, by), fill=col, width=lw)

        # Draw nodes back-to-front
        for px, py, _, sc, n in sorted(proj, key=lambda t: t[2], reverse=True):
            ntype = n["type"]
            color = (56, 189, 248, 255)
            if ntype == "route":
                color = (168, 85, 247, 255)
            elif ntype == "concept":
                color = (34, 197, 94, 255)
            if n["fired"]:
                color = (245, 158, 11, 255)

            base_r = 8.0 if ntype == "route" else (6.5 if ntype == "doc" else 4.5)
            r = max(3.0, base_r * (sc / 24.0))
            if n["fired"]:
                gr = r * (1.8 + 0.7 * pulse)
                draw.ellipse((px - gr, py - gr, px + gr, py + gr), fill=(245, 158, 11, 65))
            draw.ellipse((px - r, py - r, px + r, py + r), fill=color, outline=(15, 23, 42, 255))

        # HUD header bar
        draw.rounded_rectangle((14, 12, 470, 62), radius=10, fill=(15, 23, 42, 210), outline=(56, 189, 248, 120))
        draw.text((26, 20), "neuromorphic-rag-lite | 3D Synaptic & Vector Topology", fill=(56, 189, 248, 255))
        draw.text(
            (26, 39),
            f"LIF CPU Routing: {res.routing_ms:.2f} ms | Mode: MRAM 8-State STDP | Nodes: {len(payload['nodes'])} | Synapses: {len(payload['edges'])}",
            fill=(203, 213, 225, 255),
        )
        # Legend footer
        draw.text((20, h - 24), "Amber: Fired LIF Spike   |   Cyan: Document Vector   |   Purple: Route   |   Green: Concept", fill=(148, 163, 184, 255))
        frames.append(img.convert("P", palette=Image.ADAPTIVE, colors=128))

    out_path = ROOT / "docs" / "assets" / "synaptic_map_3d_preview.gif"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(
        out_path,
        save_all=True,
        append_images=frames[1:],
        duration=85,
        loop=0,
        optimize=True,
    )
    print(f"Generated {out_path} ({out_path.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
