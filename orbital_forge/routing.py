"""
Topological / field-theoretic aware router for OrbitalForge.

This module makes the routing_policy weights in a constellation proposal
actually affect simulated performance (p05 floor bandwidth, outage, latency).

It uses the exact same oracle hooks as link_model.py (and the joint evaluator)
for:
- T-FBARC section energy / anisotropic preference
- BTRF braid curvature / stability
- TDERF defect routing cost / protection
- HIEM homotopy class / state persistence across handovers
- Relativistic pre-compensation (effective margin / latency stability)

The simulator and link model call into this to compute:
- Effective ISL cost / capacity multiplier between two sats
- Effective "topo advantage" for a satellite (how well-connected it is
  in the current geometry under the chosen policy)
- Adjusted user-link delivered rate for a ground cell to a particular sat,
  biased by the sat's topo advantage and the routing weights.

This turns the routing_policy (e.g. high topo_section_energy_weight) into
a first-class driver of which orbital configurations and station-keeping
policies win in the optimizer.

The implementation is deliberately lightweight (vectorized numpy where possible)
so that full Monte-Carlo constellation simulations remain fast enough for
optimization on a laptop and explode nicely on the DGX pair.
"""

from __future__ import annotations
from typing import Dict, Any, List, Optional, Tuple
import numpy as np

from .orbit import SatState, R_EARTH, C
from .link_model import _try_import_oracles, enhanced_capacity_gbps, link_latency_ms

_ORACLES = _try_import_oracles()

def _get_oracle(name: str, fallback):
    return _ORACLES.get(name, fallback)

def compute_isl_topo_cost(
    sat_a: SatState,
    sat_b: SatState,
    routing_weights: Dict[str, float],
    range_m: float,
) -> Dict[str, float]:
    """
    Compute a weighted "topological cost" for an ISL between two satellites.

    Lower cost = more desirable path under the chosen policy.

    Returns a dict with:
      - effective_cost (scalar, used for routing preference)
      - capacity_multiplier
      - latency_multiplier
      - protection_factor
    """
    w_topo = float(routing_weights.get("topo_section_energy_weight", 0.5))
    w_braid = float(routing_weights.get("braid_curvature_weight", 0.3))
    w_rel = float(routing_weights.get("rel_precomp_weight", 0.2))
    w_tderf = float(routing_weights.get("defect_fabric_weight", 0.0))

    # Base geometric cost (normalized)
    dist_norm = min(1.0, range_m / (2 * R_EARTH + 1e6))  # rough LEO ISL scale

    # T-FBARC section energy
    tsec = _get_oracle("t_section_energy", lambda p: {"energy": 0.12, "latency_factor": 0.65})
    t_res = tsec({"range_km": range_m/1000.0, "is_isl": True, "beta": sat_a.speed / C}) if callable(tsec) else {"energy": 0.12}
    t_cost = float(t_res.get("energy", 0.12))
    t_lat = float(t_res.get("latency_factor", 0.65))

    # BTRF
    bstab = _get_oracle("btrf_stability", lambda p: {"survival_probability": 0.99, "curvature_energy": 1e-12})
    b_res = bstab({"range_km": range_m/1000, "rel_speed": abs(sat_a.speed - sat_b.speed)}) if callable(bstab) else {"survival_probability": 0.99}
    b_prot = float(b_res.get("survival_probability", 0.99))
    b_curv = float(b_res.get("curvature_energy", 1e-12))

    # Relativistic
    rd = _get_oracle("rel_doppler", lambda beta, los: {"doppler_factor": 1.0 + beta*0.3})
    beta_avg = (sat_a.speed + sat_b.speed) / (2 * C)
    r_res = rd(beta_avg, np.array([1.0,0,0])) if callable(rd) else {"doppler_factor": 1.0}
    r_stab = 1.0 / max(0.5, float(r_res.get("doppler_factor", 1.0)))

    # TDERF (if present)
    td = _get_oracle("tderf_routing", lambda p: {"energy_fj": 3.8, "topological_protection": True})
    td_res = td({"range": range_m/1000, "isl": True}) if callable(td) else {"energy_fj": 3.8, "topological_protection": True}
    td_prot = 1.2 if td_res.get("topological_protection") else 0.9
    td_cost = float(td_res.get("energy_fj", 3.8)) / 10.0   # normalize

    # Weighted cost (lower is better)
    cost = (
        w_topo * (0.3 + 1.5 * t_cost) +
        w_braid * (0.2 + 2.0 * (1.0 - b_prot) + 0.5 * min(1.0, b_curv * 1e10)) +
        w_rel * (0.1 + 1.2 * (1.0 - r_stab)) +
        w_tderf * td_cost
    )

    # Capacity and latency multipliers ( >1.0 is better )
    cap_mult = 1.0 + 0.8 * w_topo * (0.5 - t_cost) + 0.6 * w_braid * (b_prot - 0.9)
    lat_mult = t_lat * (0.7 + 0.3 * w_rel * r_stab)

    protection = 0.8 + 0.4 * w_braid * b_prot + 0.3 * w_tderf * td_prot

    return {
        "effective_cost": max(0.1, cost),
        "capacity_multiplier": max(0.6, min(2.5, cap_mult)),
        "latency_multiplier": max(0.5, min(1.8, lat_mult)),
        "protection_factor": max(0.7, min(1.4, protection)),
    }


def compute_sat_topo_advantage(
    sat: SatState,
    all_sats: List[SatState],
    routing_weights: Dict[str, float],
    max_isl_range_m: float = 4500e3,
) -> float:
    """
    How "well connected" is this satellite in the current geometry under the policy?
    Higher advantage = more desirable for user traffic to enter the constellation here.
    """
    if len(all_sats) < 2:
        return 1.0

    advantages = []
    for other in all_sats:
        if other is sat:
            continue
        r = float(np.linalg.norm(sat.r - other.r))
        if r > max_isl_range_m or r < 10:
            continue
        c = compute_isl_topo_cost(sat, other, routing_weights, r)
        # Lower cost + high protection → high advantage contribution
        adv = (1.0 / max(0.1, c["effective_cost"])) * c["protection_factor"]
        advantages.append(adv)

    if not advantages:
        return 0.85
    return float(np.mean(advantages))


def adjust_user_link_for_routing(
    base_capacity_gbps: float,
    base_latency_ms: float,
    sat_topo_advantage: float,
    routing_weights: Dict[str, float],
    elevation_deg: float,
) -> Tuple[float, float]:
    """
    Given a raw user link (S2G) capacity/latency to a sat, adjust it according to
    the sat's topological advantage in the constellation and the routing policy.

    This is how the proposal's routing_policy knobs move the global p05 number.
    """
    w_topo = float(routing_weights.get("topo_section_energy_weight", 0.5))
    w_braid = float(routing_weights.get("braid_curvature_weight", 0.3))

    # Sats that are topologically "central" or well-protected get a boost
    # for user traffic (the router will prefer to hand users to them).
    topo_boost = 1.0 + 0.35 * w_topo * (sat_topo_advantage - 1.0) + 0.25 * w_braid * (sat_topo_advantage - 0.95)
    topo_boost = max(0.75, min(1.9, topo_boost))

    # Low elevation links are penalized more if we value protection (braid)
    elev_penalty = 1.0 - 0.25 * w_braid * max(0.0, (35.0 - elevation_deg) / 30.0)

    eff_cap = base_capacity_gbps * topo_boost * elev_penalty
    eff_lat = base_latency_ms / max(0.6, min(1.4, topo_boost * 0.85 + 0.15))   # better topo → slightly lower effective latency

    return float(eff_cap), float(eff_lat)


def build_simple_constellation_graph(
    states: List[SatState],
    routing_weights: Dict[str, float],
    max_isl_range_m: float = 4500e3,
) -> Dict[int, List[Tuple[int, float]]]:
    """
    Very lightweight graph: for each sat, list of (neighbor_index, effective_cost).
    Used by the simulator for crude multi-hop awareness.
    """
    n = len(states)
    graph: Dict[int, List[Tuple[int, float]]] = {i: [] for i in range(n)}

    for i in range(n):
        for j in range(i+1, n):
            r = float(np.linalg.norm(states[i].r - states[j].r))
            if r > max_isl_range_m or r < 10:
                continue
            c = compute_isl_topo_cost(states[i], states[j], routing_weights, r)
            cost = c["effective_cost"]
            graph[i].append((j, cost))
            graph[j].append((i, cost))
    return graph
