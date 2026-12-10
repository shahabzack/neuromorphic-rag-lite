"""Zero-dependency interactive 3D HTML Synaptic & Vector Topology Explorer."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, List, Sequence, Tuple


class SynapticMap3D:
    """Renders a self-contained interactive 3D HTML canvas of neurons and STDP synapses.

    Requires zero external CDN scripts so it renders reliably offline, in local
    browsers, and embedded inside Hugging Face Spaces Gradio ``gr.HTML`` blocks.
    """

    @staticmethod
    def build_graph_payload(
        nodes: Sequence[Dict[str, object]],
        synapses: Sequence[Dict[str, object]],
        doc_coords: Dict[str, Tuple[float, float, float]],
        fired_ids: Sequence[str] = (),
    ) -> Dict[str, object]:
        fired_set = set(fired_ids)
        positioned_nodes: List[Dict[str, object]] = []
        id_to_index: Dict[str, int] = {}

        non_doc_idx = 0
        for n in nodes:
            nid = str(n["id"])
            ntype = str(n["node_type"])
            if nid.startswith("doc:") and nid.split(":", 1)[1] in doc_coords:
                x, y, z = doc_coords[nid.split(":", 1)[1]]
            elif ntype == "route":
                angle = {"fast": 0.0, "deep": 2.094, "code": 4.188}.get(str(n["label"]), 0.0)
                x, y, z = round(2.5 * math.cos(angle), 3), 1.6, round(2.5 * math.sin(angle), 3)
            else:
                golden = non_doc_idx * 2.39996
                r = 1.6 + (non_doc_idx % 4) * 0.35
                x = round(r * math.cos(golden), 3)
                y = round(((non_doc_idx % 5) - 2) * 0.45, 3)
                z = round(r * math.sin(golden), 3)
                non_doc_idx += 1

            id_to_index[nid] = len(positioned_nodes)
            positioned_nodes.append(
                {
                    "id": nid,
                    "type": ntype,
                    "label": str(n["label"])[:54],
                    "x": x,
                    "y": y,
                    "z": z,
                    "fired": nid in fired_set,
                    "fires": int(n.get("fire_count", 0)),
                }
            )

        edges: List[Dict[str, object]] = []
        for s in synapses:
            src, dst = str(s["src_id"]), str(s["dst_id"])
            if src in id_to_index and dst in id_to_index:
                edges.append(
                    {
                        "s": id_to_index[src],
                        "t": id_to_index[dst],
                        "w": round(float(s["weight"]), 3),
                        "p": int(s.get("plasticity_count", 0)),
                    }
                )

        return {"nodes": positioned_nodes, "edges": edges}

    @classmethod
    def render_html(
        cls,
        nodes: Sequence[Dict[str, object]],
        synapses: Sequence[Dict[str, object]],
        doc_coords: Dict[str, Tuple[float, float, float]],
        fired_ids: Sequence[str] = (),
        title: str = "neuromorphic-rag-lite — 3D Synaptic & Vector Topology",
        height_px: int = 560,
    ) -> str:
        payload = cls.build_graph_payload(nodes, synapses, doc_coords, fired_ids=fired_ids)
        data_json = json.dumps(payload, ensure_ascii=False)
        return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>{title}</title>
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{ background: #070b14; color: #e2e8f0; font-family: ui-sans-serif, system-ui, -apple-system, sans-serif; overflow: hidden; }}
  .wrap {{ position: relative; width: 100%; height: {height_px}px; background: radial-gradient(circle at 50% 45%, #111c33 0%, #070b14 75%); border-radius: 12px; border: 1px solid #1e293b; overflow: hidden; }}
  canvas {{ width: 100%; height: 100%; display: block; cursor: grab; }}
  canvas:active {{ cursor: grabbing; }}
  .hud {{ position: absolute; top: 12px; left: 14px; background: rgba(7,11,20,0.78); border: 1px solid rgba(56,189,248,0.3); padding: 10px 14px; border-radius: 10px; backdrop-filter: blur(8px); font-size: 12px; pointer-events: none; }}
  .hud h3 {{ font-size: 13px; color: #38bdf8; margin-bottom: 4px; }}
  .legend {{ display: flex; gap: 10px; margin-top: 6px; font-size: 11px; color: #cbd5e1; flex-wrap: wrap; }}
  .dot {{ display: inline-block; width: 9px; height: 9px; border-radius: 50%; margin-right: 4px; vertical-align: middle; }}
  .tip {{ position: absolute; display: none; background: rgba(15,23,42,0.95); border: 1px solid #38bdf8; color: #f8fafc; padding: 6px 10px; border-radius: 8px; font-size: 12px; pointer-events: none; max-width: 280px; z-index: 10; }}
</style>
</head>
<body>
<div class="wrap" id="nrag-wrap">
  <canvas id="nrag-canvas"></canvas>
  <div class="hud">
    <h3>{title}</h3>
    <div>Drag to rotate &bull; Scroll to zoom &bull; Nodes: <b>{len(payload["nodes"])}</b> &bull; Synapses: <b>{len(payload["edges"])}</b></div>
    <div class="legend">
      <span><i class="dot" style="background:#f59e0b"></i>Fired Spike</span>
      <span><i class="dot" style="background:#38bdf8"></i>Document Vector</span>
      <span><i class="dot" style="background:#a855f7"></i>Route Node</span>
      <span><i class="dot" style="background:#22c55e"></i>Concept Node</span>
    </div>
  </div>
  <div class="tip" id="nrag-tip"></div>
</div>
<script>
(function() {{
  const DATA = {data_json};
  const canvas = document.getElementById("nrag-canvas");
  const tip = document.getElementById("nrag-tip");
  const ctx = canvas.getContext("2d");
  let w = 0, h = 0, rotY = 0.45, rotX = 0.28, zoom = 115, dragging = false, lx = 0, ly = 0, autoSpin = true;

  function resize() {{
    const rect = canvas.parentElement.getBoundingClientRect();
    w = canvas.width = Math.max(320, rect.width);
    h = canvas.height = Math.max(320, rect.height);
  }}
  resize();
  window.addEventListener("resize", resize);

  canvas.addEventListener("mousedown", e => {{ dragging = true; autoSpin = false; lx = e.clientX; ly = e.clientY; }});
  window.addEventListener("mouseup", () => {{ dragging = false; }});
  window.addEventListener("mousemove", e => {{
    if (dragging) {{
      rotY += (e.clientX - lx) * 0.008;
      rotX += (e.clientY - ly) * 0.008;
      lx = e.clientX; ly = e.clientY;
    }}
    updateHover(e);
  }});
  canvas.addEventListener("wheel", e => {{
    e.preventDefault();
    zoom = Math.max(55, Math.min(240, zoom - e.deltaY * 0.08));
  }}, {{ passive: false }});

  let projected = [];
  function project(n) {{
    const cy = Math.cos(rotY), sy = Math.sin(rotY);
    const cx = Math.cos(rotX), sx = Math.sin(rotX);
    const x1 = n.x * cy - n.z * sy;
    const z1 = n.x * sy + n.z * cy;
    const y2 = n.y * cx - z1 * sx;
    const z2 = n.y * sx + z1 * cx + 6.2;
    const scale = zoom / Math.max(1.5, z2);
    return {{ px: w * 0.5 + x1 * scale, py: h * 0.5 - y2 * scale, z: z2, s: scale, node: n }};
  }}

  function updateHover(e) {{
    const rect = canvas.getBoundingClientRect();
    const mx = e.clientX - rect.left, my = e.clientY - rect.top;
    let best = null, bestD = 16;
    for (const p of projected) {{
      const d = Math.hypot(p.px - mx, p.py - my);
      if (d < bestD) {{ best = p; bestD = d; }}
    }}
    if (best) {{
      tip.style.display = "block";
      tip.style.left = Math.min(w - 220, best.px + 12) + "px";
      tip.style.top = Math.max(12, best.py - 12) + "px";
      tip.innerHTML = "<b>" + best.node.label + "</b><br/>Type: " + best.node.type + " &bull; Fires: " + best.node.fires + (best.node.fired ? " &bull; ⚡ FIRED" : "");
    }} else {{
      tip.style.display = "none";
    }}
  }}

  let tick = 0;
  function draw() {{
    tick += 0.025;
    if (autoSpin) rotY += 0.0045;
    ctx.clearRect(0, 0, w, h);
    projected = DATA.nodes.map(project);

    // Draw synapses (thickness + opacity scale with STDP weight)
    for (const e of DATA.edges) {{
      const a = projected[e.s], b = projected[e.t];
      if (!a || !b) continue;
      const hot = a.node.fired || b.node.fired;
      ctx.beginPath();
      ctx.moveTo(a.px, a.py);
      ctx.lineTo(b.px, b.py);
      ctx.strokeStyle = hot
        ? `rgba(245, 158, 11, ${{Math.min(0.95, 0.25 + e.w * 0.7)}})`
        : `rgba(56, 189, 248, ${{Math.min(0.65, 0.08 + e.w * 0.5)}})`;
      ctx.lineWidth = Math.max(0.7, e.w * (hot ? 3.2 : 2.1));
      ctx.stroke();
    }}

    // Draw nodes sorted back-to-front
    const ordered = projected.slice().sort((a, b) => b.z - a.z);
    for (const p of ordered) {{
      const n = p.node;
      let color = "#38bdf8";
      if (n.type === "route") color = "#a855f7";
      else if (n.type === "concept") color = "#22c55e";
      if (n.fired) color = "#f59e0b";
      const baseR = n.type === "route" ? 8.5 : (n.type === "doc" ? 6.5 : 4.8);
      const r = Math.max(3, baseR * (p.s / 24));
      if (n.fired) {{
        const pulse = r * (1.8 + 0.45 * Math.sin(tick * 3.0));
        ctx.beginPath();
        ctx.arc(p.px, p.py, pulse, 0, Math.PI * 2);
        ctx.fillStyle = "rgba(245, 158, 11, 0.22)";
        ctx.fill();
      }}
      ctx.beginPath();
      ctx.arc(p.px, p.py, r, 0, Math.PI * 2);
      ctx.fillStyle = color;
      ctx.fill();
      ctx.strokeStyle = "#0f172a";
      ctx.lineWidth = 1.2;
      ctx.stroke();

      if (n.type === "route" || n.fired) {{
        ctx.font = "11px ui-sans-serif, system-ui, sans-serif";
        ctx.fillStyle = "#e2e8f0";
        ctx.fillText(n.label.slice(0, 26), p.px + r + 5, p.py + 4);
      }}
    }}
    requestAnimationFrame(draw);
  }}
  draw();
}})();
</script>
</body>
</html>
"""

    @classmethod
    def export_html(
        cls,
        output_path: str | Path,
        nodes: Sequence[Dict[str, object]],
        synapses: Sequence[Dict[str, object]],
        doc_coords: Dict[str, Tuple[float, float, float]],
        fired_ids: Sequence[str] = (),
        title: str = "neuromorphic-rag-lite — 3D Synaptic & Vector Topology",
    ) -> Path:
        html = cls.render_html(
            nodes=nodes,
            synapses=synapses,
            doc_coords=doc_coords,
            fired_ids=fired_ids,
            title=title,
        )
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(html, encoding="utf-8")
        return out
