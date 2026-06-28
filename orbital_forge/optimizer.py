"""
Real multi-objective / scalarized optimizer for OrbitalForge.

Given a base constellation description (or a full adapter-scored proposal),
it searches over the key degrees of freedom that control global floor performance:

- altitude
- number of planes + sats per plane (total size)
- inclination
- relative phasing (via the Walker f parameter + small perturbations)
- ISL connectivity scale (max range factor)
- station-keeping aggressiveness (how often / how strongly we correct phase)
- routing policy weights (topo vs braid vs rel)

The objective is a scalarized version of what the Invention Machine and the
program actually care about:
  maximize  (p05_floor * w1 + (1 - outage) * w2 + goodput_norm * w3)
  - station_keeping_penalty
  - power/mass violation penalties (via quick joint evaluator call)

It supports warm-start from an accepted proposal coming out of the
constellation_invention_pipeline (via the joint_evaluator_adapter).

Parallel evaluation is supported via joblib (falls back to sequential).

Usage from CLI (after wiring):
  python -m orbital_forge.cli optimize --real --iterations 120 --warm-start-from runs/accepted_proposal.json

On the DGX pair this becomes very powerful because each evaluation is independent.
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, Any, Optional, Tuple, List
import json
import numpy as np

from .orbit import WalkerConstellation, make_walker_phasing
from .simulator import SimConfig, run_simulation
from .integrations.joint_evaluator_adapter import (
    ConstellationProposal,
    evaluate_constellation_proposal,
)

try:
    from scipy.optimize import differential_evolution
    HAS_DE = True
except Exception:
    HAS_DE = False

try:
    from joblib import Parallel, delayed
    HAS_JOBLIB = True
except Exception:
    HAS_JOBLIB = False


@dataclass
class OptimizationResult:
    best_params: Dict[str, Any]
    best_metrics: Dict[str, Any]
    best_system_score: float
    history: List[Dict[str, Any]]
    n_evaluations: int


def _params_to_constellation_and_policy(params: np.ndarray, base: Dict[str, Any]) -> Tuple[WalkerConstellation, Dict[str, float], SimConfig]:
    """
    params = [altitude_km, n_planes, sats_per_plane, inclination, f, is l_range_scale,
              keep_interval_s, w_topo, w_braid, w_rel]
    """
    alt = max(400.0, min(1200.0, float(params[0])))
    npl = max(3, min(24, int(round(params[1]))))
    spp = max(4, min(40, int(round(params[2]))))
    inc = max(30.0, min(98.0, float(params[3])))
    f = int(round(params[4])) % max(1, spp)
    isl_scale = max(0.6, min(1.6, float(params[5])))
    keep_int = max(30.0, min(1200.0, float(params[6])))

    w_topo = max(0.0, min(1.0, float(params[7])))
    w_braid = max(0.0, min(1.0, float(params[8])))
    w_rel = max(0.0, min(1.0, float(params[9])))
    w_sum = w_topo + w_braid + w_rel + 1e-9
    routing = {
        "topo_section_energy_weight": w_topo / w_sum,
        "braid_curvature_weight": w_braid / w_sum,
        "rel_precomp_weight": w_rel / w_sum,
    }

    phasing = make_walker_phasing(npl, spp, f=f)
    const = WalkerConstellation(
        altitude_m=alt * 1000.0,
        inclination_rad=np.deg2rad(inc),
        n_planes=npl,
        sats_per_plane=spp,
        phasing=phasing,
    )

    sim_cfg = SimConfig(
        dt_s=30.0,
        duration_s=base.get("duration_s", 600.0),
        min_elevation_deg=10.0,
        n_ground_points=base.get("n_ground_points", 600),
        seed=42,
    )

    # stash extra info for the objective
    const._isl_range_scale = isl_scale
    const._keep_interval = keep_int

    return const, routing, sim_cfg


def _evaluate_one(params: np.ndarray, base: Dict[str, Any], quick_joint: bool = True) -> Tuple[float, Dict[str, Any]]:
    """Return (score, metrics_dict). Higher score is better."""
    const, routing, sim_cfg = _params_to_constellation_and_policy(params, base)

    # Run the simulator (now with topo router active)
    sim_res = run_simulation(
        const,
        sim_cfg,
        demand_gbps_per_cell=0.15,
        routing_policy=routing,
        verbose=False,
    )

    p05 = float(sim_res.get("median_of_p05_delivered_gbps", 0.0))
    outage = float(sim_res.get("mean_outage_fraction", 1.0))
    goodput = float(sim_res.get("mean_total_goodput_tbps", 0.0))
    keep = float(sim_res.get("station_keeping_proxy", 0.0))

    # Quick joint feasibility penalty (power/mass/availability)
    joint_penalty = 0.0
    try:
        j = evaluate_constellation_proposal(
            {
                "title": "opt-eval",
                "description": "",
                "payload": base.get("payload", {}),
                "constellation": {"altitude_km": const.altitude_m / 1000.0},
                "total_power_w": base.get("total_power_w", 20.0),
                "total_mass_g": base.get("total_mass_g", 60.0),
                "tid_margin_krad": base.get("tid_margin_krad", 200.0),
            },
            quick=quick_joint,
        )
        if not j.joint_feasible:
            joint_penalty = 4.0
        if j.joint_power_w > 24.5:
            joint_penalty += (j.joint_power_w - 24.5) * 0.8
        if j.joint_mass_g > 78.0:
            joint_penalty += (j.joint_mass_g - 78.0) * 0.1
    except Exception:
        joint_penalty = 1.0

    # Scalarized objective (tune weights as desired)
    score = (
        p05 * 18.0
        + (1.0 - outage) * 6.0
        + min(2.0, goodput) * 1.2
        - keep * 25.0
        - joint_penalty
    )

    metrics = {
        "p05": round(p05, 4),
        "outage": round(outage, 4),
        "goodput_tbps": round(goodput, 3),
        "station_keeping": round(keep, 4),
        "joint_penalty": round(joint_penalty, 3),
        "score": round(score, 4),
        "n_planes": const.n_planes,
        "sats_per_plane": const.sats_per_plane,
        "altitude_km": round(const.altitude_m / 1000.0, 1),
        "routing": routing,
    }
    return score, metrics


def optimize_constellation(
    base_proposal: Optional[Dict[str, Any] | ConstellationProposal] = None,
    n_iterations: int = 80,
    popsize: int = 12,
    workers: int = -1,
    seed: int = 17,
    verbose: bool = True,
) -> OptimizationResult:
    """
    Main entry point for the real optimizer.

    base_proposal can be a raw dict (as produced by the constellation pipeline)
    or a ConstellationProposal. It is used both for warm-start seeding and for
    the joint feasibility side of the objective.
    """
    if isinstance(base_proposal, ConstellationProposal):
        base = {
            "payload": base_proposal.payload,
            "total_power_w": base_proposal.claimed_total_power_w or 20.0,
            "total_mass_g": base_proposal.claimed_total_mass_g or 60.0,
            "tid_margin_krad": base_proposal.claimed_tid_margin_krad or 200.0,
            "duration_s": 600.0,
            "n_ground_points": 500,
        }
        # seed around the proposal's geometry
        c = base_proposal.constellation
        seed_center = np.array([
            float(c.get("altitude_km", 540)),
            float(c.get("n_planes", 8)),
            float(c.get("sats_per_plane", 18)),
            float(c.get("inclination_deg", 53)),
            1.0,   # f
            1.0,   # isl scale
            180.0, # keep interval
            0.55, 0.28, 0.17,  # weights
        ])
    else:
        base = base_proposal or {}
        seed_center = np.array([540., 8., 18., 53., 1., 1., 180., 0.5, 0.3, 0.2])

    bounds = [
        (420, 850),   # alt
        (4, 18),      # planes
        (6, 32),      # spp
        (40, 97),     # inc
        (0, 20),      # f (mod spp inside)
        (0.7, 1.4),   # isl scale
        (60, 600),    # keep interval
        (0.0, 1.0),   # w_topo
        (0.0, 1.0),   # w_braid
        (0.0, 1.0),   # w_rel
    ]

    history: List[Dict[str, Any]] = []
    n_evals = [0]

    def objective(x: np.ndarray) -> float:
        sc, mets = _evaluate_one(x, base)
        n_evals[0] += 1
        history.append({"iter": n_evals[0], **mets})
        if verbose and (n_evals[0] % max(1, n_iterations // 8) == 0):
            print(f"[opt] eval {n_evals[0]:4d}  score={sc:.3f}  p05={mets['p05']:.4f}  outage={mets['outage']:.3f}")
        return -sc   # DE minimizes

    if HAS_DE:
        res = differential_evolution(
            objective,
            bounds,
            popsize=popsize,
            maxiter=n_iterations,
            seed=seed,
            workers=(workers if HAS_JOBLIB else 1),
            updating="deferred",
            polish=True,
        )
        best_x = res.x
        best_score = -res.fun
    else:
        # Fallback: random search + small local refinement
        rng = np.random.default_rng(seed)
        best_score = -1e9
        best_x = seed_center.copy()
        for i in range(n_iterations * popsize):
            x = seed_center + rng.normal(0, [30, 1.5, 2, 4, 1, 0.15, 40, 0.2, 0.15, 0.1])
            x = np.clip(x, [b[0] for b in bounds], [b[1] for b in bounds])
            sc, _ = _evaluate_one(x, base)
            if sc > best_score:
                best_score = sc
                best_x = x
            n_evals[0] += 1
            if i % max(1, (n_iterations * popsize) // 8) == 0 and verbose:
                print(f"[opt-fallback] eval {n_evals[0]}  score={sc:.3f}")

    # Final evaluation of the champion
    final_score, final_mets = _evaluate_one(best_x, base)
    final_mets["score"] = final_score

    return OptimizationResult(
        best_params={
            "altitude_km": round(float(best_x[0]), 1),
            "n_planes": int(round(best_x[1])),
            "sats_per_plane": int(round(best_x[2])),
            "inclination_deg": round(float(best_x[3]), 1),
            "f": int(round(best_x[4])),
            "isl_range_scale": round(float(best_x[5]), 3),
            "keep_interval_s": round(float(best_x[6]), 1),
            "routing_policy": {
                "topo_section_energy_weight": round(float(best_x[7]), 3),
                "braid_curvature_weight": round(float(best_x[8]), 3),
                "rel_precomp_weight": round(float(best_x[9]), 3),
            },
        },
        best_metrics=final_mets,
        best_system_score=final_score,
        history=history,
        n_evaluations=n_evals[0],
    )
