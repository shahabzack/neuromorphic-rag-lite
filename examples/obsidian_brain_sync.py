"""Example: Sync an Obsidian / Zettelkasten vault directly into a live NeuromorphicMemory brain."""

from pathlib import Path
from neuromorphic_rag import NeuromorphicMemory


def main() -> None:
    brain = NeuromorphicMemory(storage_path="./obsidian_brain", plasticity_mode="mram_multistate")
    vault_dir = Path("./my_obsidian_vault")  # Replace with your Obsidian or zk folder
    if not vault_dir.exists():
        vault_dir.mkdir(parents=True)
        (vault_dir / "Coherence.md").write_text(
            "---\ntitle: Coherence vs Dissipation\ntags: [physics, consciousness]\n---\n"
            "Living memory balances stability and plasticity through [[STDP_Memory]].",
            encoding="utf-8",
        )
        (vault_dir / "STDP_Memory.md").write_text(
            "# STDP Memory\nOnline synaptic updates reinforce pathways linked with [[Coherence]].",
            encoding="utf-8",
        )

    report = brain.ingest_obsidian_vault(vault_dir)
    print(f"Ingested {report.files_ingested} notes | Wired {report.wikilinks_wired} [[Wikilinks]]")

    res = brain.query("How does living memory balance stability and plasticity?", top_k=2)
    print(f"Route: {res.route} ({res.routing_ms:.2f} ms)")
    brain.reinforce(res.trace_id, reward=+1.0)

    coherence = brain.measure_coherence()
    print(f"Kuramoto Coherence R(t): {coherence.order_parameter_r} | Dissipation: {coherence.dissipation_index}")
    brain.export_3d_map("obsidian_synaptic_3d.html")
    brain.close()


if __name__ == "__main__":
    main()
