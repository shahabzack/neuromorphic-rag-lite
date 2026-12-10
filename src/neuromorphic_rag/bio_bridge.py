"""Biophysical Collective Phase Coherence & Dissipation Bridge (Kuramoto + optional Brian2).

Measures Collective Phase Coherence R(t) = |(1/N) sum_j exp(i * theta_j)| directly over the
live synaptic graph of a NeuromorphicMemory instance (a classical coupled-oscillator metric,
distinct from quantum coherence):
  - Pure-NumPy Kuramoto oscillator engine (zero extra dependencies, runs in milliseconds on CPU).
  - Optional Brian2 biophysical validation hook when installed via `pip install "neuromorphic-rag-lite[bio]"`.
"""

from __future__ import annotations

import importlib.util
from dataclasses import dataclass, field
from typing import Dict, List, Sequence, Tuple

import numpy as np


def is_brian2_available() -> bool:
    """Return True if optional `brian2` biophysical simulator is installed."""
    return importlib.util.find_spec("brian2") is not None


@dataclass
class CoherenceReport:
    """Biophysical Kuramoto synchronization & dissipation analysis of a synaptic graph."""

    order_parameter_r: float
    initial_r: float
    dissipation_index: float
    mean_phase_rad: float
    node_count: int
    edge_count: int
    engine: str
    trajectory_r: List[float] = field(default_factory=list)


class KuramotoBridge:
    """Simulate phase synchronization and dissipation over a live synaptic adjacency graph."""

    @staticmethod
    def simulate(
        nodes: Sequence[Dict[str, object]],
        synapses: Sequence[Dict[str, object]],
        steps: int = 40,
        dt: float = 0.08,
        coupling: float = 1.6,
        dissipation: float = 0.15,
        seed: int = 42,
        use_brian2: bool = False,
    ) -> CoherenceReport:
        node_ids = [str(n["id"]) for n in nodes]
        n = len(node_ids)
        if n == 0:
            return CoherenceReport(
                order_parameter_r=0.0,
                initial_r=0.0,
                dissipation_index=float(dissipation),
                mean_phase_rad=0.0,
                node_count=0,
                edge_count=0,
                engine="numpy-kuramoto",
                trajectory_r=[],
            )

        id_to_idx = {nid: i for i, nid in enumerate(node_ids)}
        W = np.zeros((n, n), dtype=np.float64)
        edge_count = 0
        for s in synapses:
            i = id_to_idx.get(str(s["src_id"]))
            j = id_to_idx.get(str(s["dst_id"]))
            if i is not None and j is not None and i != j:
                w = float(s.get("weight", 0.45))
                W[i, j] = max(W[i, j], w)
                W[j, i] = max(W[j, i], w * 0.65)
                edge_count += 1

        rng = np.random.default_rng(seed)
        # Natural frequencies driven by node firing activity + mild heterogeneity
        fire_counts = np.array([float(nd.get("fire_count", 0)) for nd in nodes], dtype=np.float64)
        omega = 0.35 + 0.08 * np.log1p(fire_counts) + rng.normal(0.0, 0.12, size=n)
        theta = rng.uniform(-np.pi, np.pi, size=n)

        engine = "numpy-kuramoto"
        if use_brian2 and is_brian2_available():
            try:
                return KuramotoBridge._simulate_brian2(
                    W=W,
                    omega=omega,
                    theta0=theta,
                    steps=steps,
                    dt=dt,
                    coupling=coupling,
                    dissipation=dissipation,
                    edge_count=edge_count,
                )
            except Exception:
                engine = "numpy-kuramoto-fallback"

        def order_param(phases: np.ndarray) -> Tuple[float, float]:
            z = np.mean(np.exp(1j * phases))
            return float(np.abs(z)), float(np.angle(z))

        r0, _ = order_param(theta)
        traj: List[float] = [round(r0, 4)]
        norm_factor = max(1.0, float(np.mean(W.sum(axis=1))))

        for _ in range(max(1, int(steps))):
            diff = theta[None, :] - theta[:, None]
            interaction = np.sum(W * np.sin(diff), axis=1) / norm_factor
            # Stochastic thermal/environmental dissipation vs synaptic coupling coherence
            noise = rng.normal(0.0, float(dissipation), size=n)
            dtheta = omega + float(coupling) * interaction + noise
            theta = (theta + float(dt) * dtheta + np.pi) % (2 * np.pi) - np.pi
            r_t, _ = order_param(theta)
            traj.append(round(r_t, 4))

        final_r, mean_phase = order_param(theta)
        # Ratio of effective disorder to coherence (0 = full lock, 1 = pure dissipation)
        diss_idx = round(max(0.0, min(1.0, 1.0 - final_r)), 4)
        return CoherenceReport(
            order_parameter_r=round(final_r, 4),
            initial_r=round(r0, 4),
            dissipation_index=diss_idx,
            mean_phase_rad=round(mean_phase, 4),
            node_count=n,
            edge_count=edge_count,
            engine=engine,
            trajectory_r=traj,
        )

    @staticmethod
    def _simulate_brian2(
        W: np.ndarray,
        omega: np.ndarray,
        theta0: np.ndarray,
        steps: int,
        dt: float,
        coupling: float,
        dissipation: float,
        edge_count: int,
    ) -> CoherenceReport:
        import brian2 as b2

        b2.start_scope()
        n = len(theta0)
        norm_factor = max(1.0, float(np.mean(W.sum(axis=1))))
        eqs = """
        dtheta/dt = (omega_i + K_cpl * I_syn) / second + sigma_d * xi / sqrt(second) : 1
        omega_i : 1
        I_syn : 1
        K_cpl : 1
        sigma_d : 1
        """
        G = b2.NeuronGroup(n, eqs, method="euler")
        G.theta = theta0
        G.omega_i = omega
        G.K_cpl = float(coupling) / norm_factor
        G.sigma_d = float(dissipation)

        src_idx, dst_idx = np.where(W > 0)
        if len(src_idx) > 0:
            S = b2.Synapses(G, G, "w : 1\nI_syn_post = w * sin(theta_pre - theta_post) : 1 (summed)")
            S.connect(i=src_idx, j=dst_idx)
            S.w = W[src_idx, dst_idx]

        M = b2.StateMonitor(G, "theta", record=True)
        b2.defaultclock.dt = dt * b2.second
        b2.run(steps * dt * b2.second)

        phases_mat = np.asarray(M.theta)
        traj = [round(float(np.abs(np.mean(np.exp(1j * phases_mat[:, k])))), 4) for k in range(phases_mat.shape[1])]
        final_z = np.mean(np.exp(1j * phases_mat[:, -1]))
        final_r = float(np.abs(final_z))
        return CoherenceReport(
            order_parameter_r=round(final_r, 4),
            initial_r=traj[0] if traj else 0.0,
            dissipation_index=round(max(0.0, min(1.0, 1.0 - final_r)), 4),
            mean_phase_rad=round(float(np.angle(final_z)), 4),
            node_count=n,
            edge_count=edge_count,
            engine="brian2-kuramoto",
            trajectory_r=traj,
        )
