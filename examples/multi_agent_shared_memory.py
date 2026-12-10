"""Example: Multi-Agent Shared Synaptic Graph (Research Agent + Coder Agent sharing one WAL brain)."""

from neuromorphic_rag import NeuromorphicMemory


def main() -> None:
    shared_path = "./shared_multi_agent_brain"

    # Morning: Research Agent discovers and reinforces a key architectural insight
    researcher = NeuromorphicMemory(storage_path=shared_path, plasticity_mode="mram_multistate")
    researcher.ingest_texts([
        "MRAM-8 quantized STDP eliminates sub-threshold reward noise drift in local agent memory.",
        "Homeostatic synaptic scaling normalizes post-synaptic weights to prevent Winner-Takes-All saturation.",
    ])
    r_res = researcher.query("How to prevent noisy reward drift in local agent memory?", agent_id="research_agent")
    researcher.reinforce(r_res.trace_id, reward=+1.0, agent_id="research_agent")

    # Evening: Coder Agent queries the exact same shared graph and benefits from Research Agent's LTP
    coder = NeuromorphicMemory(storage_path=shared_path, plasticity_mode="mram_multistate")
    c_res = coder.query("Best plasticity rule for local memory stability", agent_id="coder_agent")
    coder.reinforce(c_res.trace_id, reward=+1.0, agent_id="coder_agent")

    # Periodic homeostatic balance across the shared colony
    h_rep = coder.apply_homeostasis(target_mean=0.55)
    print("Agent Contributions:", coder.get_agent_contributions())
    print("Homeostasis:", h_rep)

    researcher.close()
    coder.close()


if __name__ == "__main__":
    main()
