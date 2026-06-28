"""
Core time-stepped simulator for OrbitalForge.

Given a constellation (with explicit phasing), a demand grid, and link/routing models,
it steps the system forward and accumulates the metrics that actually matter for
"significantly better internet over all of Earth":

- 5th-percentile delivered bandwidth across the surface (the floor)
- Latency distribution (especially the bad tail)
- Total system goodput
- Fraction of demand cells that stay above a QoS floor
- Rough station-keeping cost proxy

This is the evaluation engine that the optimizer will call thousands of times.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional
import numpy as np

from .orbit import (
    WalkerConstellation, SatState, sample_earth_surface, elevation_angle,
    range_km, compute_visibility_mask, typical_leo_period
)
from .link_model import enhanced_capacity_gbps, link_latency_ms
from .routing import (
    compute_sat_topo_advantage,
    adjust_user_link_for_routing,
    build_simple_constellation_graph,
)


@dataclass
class SimConfig:
    dt_s: float = 30.0
    duration_s: float = 1800.0          # 30 minutes is often enough to see geometry evolution
    min_elevation_deg: float = 10.0
    n_ground_points: int = 1500
    qos_floor_gbps: float = 0.05        # 50 Mbps minimum "usable broadband"
    seed: int = 42


@dataclass
class SimMetrics:
    """Aggregated metrics over the full simulation run."""
    n_samples: int = 0
    total_goodput_tbps: float = 0.0
    p05_delivered_gbps: List[float] = field(default_factory=list)   # per-sample 5th %ile
    p50_delivered_gbps: List[float] = field(default_factory=list)
    latency_ms_samples: List[float] = field(default_factory=list)
    outage_fraction: List[float] = field(default_factory=list)      # fraction of cells below QoS
    station_keeping_proxy: float = 0.0

    def finalize(self) -> Dict[str, Any]:
        if self.n_samples == 0:
            return {"error": "no samples"}
        p05 = float(np.percentile(self.p05_delivered_gbps, 50)) if self.p05_delivered_gbps else 0.0
        p50 = float(np.percentile(self.p50_delivered_gbps, 50)) if self.p50_delivered_gbps else 0.0
        lat_p95 = float(np.percentile(self.latency_ms_samples, 95)) if self.latency_ms_samples else 9999.0
        outage = float(np.mean(self.outage_fraction)) if self.outage_fraction else 1.0
        return {
            "median_of_p05_delivered_gbps": round(p05, 4),
            "median_of_p50_delivered_gbps": round(p50, 4),
            "p95_latency_ms": round(lat_p95, 1),
            "mean_outage_fraction": round(outage, 4),
            "mean_total_goodput_tbps": round(self.total_goodput_tbps / max(1, self.n_samples), 3),
            "station_keeping_proxy": round(self.station_keeping_proxy, 4),
            "n_samples": self.n_samples,
        }


def _delivered_stats(visible_caps: List[float], visible_lats: List[float],
                     demand_per_cell: float, qos_floor: float) -> Dict[str, float]:
    """Given the list of capacities visible to one ground cell, compute what it actually gets."""
    if not visible_caps:
        return {"delivered": 0.0, "latency": 9999.0, "outage": 1.0}

    # Naive but reasonable: the cell takes the best link (or could do soft handover / bonding)
    best_idx = int(np.argmax(visible_caps))
    cap = visible_caps[best_idx]
    lat = visible_lats[best_idx]

    # Very simple demand sharing: if many cells share the same sat, they split the beam capacity.
    # For the first version we ignore detailed beam loading and just report the link cap as upper bound.
    delivered = min(cap, demand_per_cell * 3.0)   # optimistic; real system has many users per beam
    outage = 1.0 if delivered < qos_floor else 0.0
    return {"delivered": delivered, "latency": lat, "outage": outage}


def run_simulation(constellation: WalkerConstellation,
                   config: Optional[SimConfig] = None,
                   demand_gbps_per_cell: float = 0.2,
                   routing_policy: Optional[Dict[str, float]] = None,
                   verbose: bool = True) -> Dict[str, Any]:
    """
    Main entry point. Returns a dict with 'metrics' (final) and 'history' (per-step snapshots).

    If routing_policy is provided (dict of weights like {"topo_section_energy_weight": 0.55, ...}),
    the topological router is activated and the proposal's routing preferences directly
    influence which satellites are preferred for user traffic, thereby moving the
    global floor (p05) and outage metrics.
    """
    cfg = config or SimConfig()
    rng = np.random.default_rng(cfg.seed)
    routing_policy = routing_policy or {
        "topo_section_energy_weight": 0.50,
        "braid_curvature_weight": 0.30,
        "rel_precomp_weight": 0.20,
        "defect_fabric_weight": 0.0,
    }

    ground_points = sample_earth_surface(cfg.n_ground_points, seed=cfg.seed)
    n_ground = ground_points.shape[0]

    # Demand per cell (can be made non-uniform later in traffic.py)
    demand = np.full(n_ground, demand_gbps_per_cell, dtype=float)

    states = constellation.get_initial_states(t0=0.0)
    period = typical_leo_period(constellation.altitude_m)

    metrics = SimMetrics()
    history: List[Dict[str, Any]] = []

    t = 0.0
    steps = int(cfg.duration_s / cfg.dt_s) + 1

    for step in range(steps):
        # Propagate
        if step > 0:
            states = constellation.propagate_all(states, cfg.dt_s, include_j2=True, include_drag=True)

        # Pre-compute topological advantage for every satellite under the current policy.
        # This is what makes the routing_policy knobs matter for global floor performance.
        topo_adv = [
            compute_sat_topo_advantage(st, states, routing_policy)
            for st in states
        ]

        # (Optional) build the ISL graph — useful for future multi-hop or load-balancing.
        _graph = build_simple_constellation_graph(states, routing_policy)

        # Visibility + capacities for every ground point, now biased by topo advantage
        delivered = np.zeros(n_ground)
        lats = np.zeros(n_ground)
        outages = np.zeros(n_ground)

        total_goodput = 0.0
        all_lats: List[float] = []

        for i_g in range(n_ground):
            g = ground_points[i_g]
            visible_sats = []
            caps = []
            lats_g = []
            for i_s, st in enumerate(states):
                el = elevation_angle(st.r, g)
                if el < cfg.min_elevation_deg:
                    continue
                rng_m = range_km(st.r, g) * 1000.0
                base_cap, _diag = enhanced_capacity_gbps(st, g, is_isl=False, el_deg=el)
                base_lat = link_latency_ms(rng_m)

                # Apply routing policy bias
                eff_cap, eff_lat = adjust_user_link_for_routing(
                    base_cap, base_lat, topo_adv[i_s], routing_policy, el
                )

                visible_sats.append(i_s)
                caps.append(eff_cap)
                lats_g.append(eff_lat)

            stats = _delivered_stats(caps, lats_g, demand[i_g], cfg.qos_floor_gbps)
            delivered[i_g] = stats["delivered"]
            lats[i_g] = stats["latency"]
            outages[i_g] = stats["outage"]
            total_goodput += stats["delivered"]
            if stats["latency"] < 9990:
                all_lats.append(stats["latency"])

        # Record
        p05 = float(np.percentile(delivered, 5)) if len(delivered) > 0 else 0.0
        p50 = float(np.percentile(delivered, 50)) if len(delivered) > 0 else 0.0
        outage_frac = float(np.mean(outages))

        metrics.n_samples += 1
        metrics.total_goodput_tbps += total_goodput / 1000.0
        metrics.p05_delivered_gbps.append(p05)
        metrics.p50_delivered_gbps.append(p50)
        metrics.latency_ms_samples.extend(all_lats)
        metrics.outage_fraction.append(outage_frac)

        # Crude station-keeping proxy: every time we are near a multiple of the orbital period,
        # assume we spend a tiny delta-v to stay "perfectly phased". The optimizer will try to
        # reduce how often / how large these corrections need to be.
        if abs((t % period) - 0) < cfg.dt_s * 0.6:
            metrics.station_keeping_proxy += 0.0008 * constellation.total_sats   # arbitrary units

        snap = {
            "t": t,
            "p05_gbps": round(p05, 4),
            "p50_gbps": round(p50, 4),
            "outage": round(outage_frac, 4),
            "goodput_tbps": round(total_goodput / 1000.0, 3),
        }
        history.append(snap)

        if verbose and (step % max(1, steps // 8) == 0):
            print(f"[sim] t={t:6.0f}s  p05={p05:.3f} Gbps  p50={p50:.3f} Gbps  "
                  f"outage={outage_frac*100:.1f}%  goodput={total_goodput/1000:.2f} Tbps")

        t += cfg.dt_s

    final = metrics.finalize()
    final["history"] = history
    final["config"] = {
        "altitude_km": constellation.altitude_m / 1000.0,
        "n_planes": constellation.n_planes,
        "sats_per_plane": constellation.sats_per_plane,
        "total_sats": constellation.total_sats,
        "duration_s": cfg.duration_s,
        "inclination_deg": float(np.rad2deg(constellation.inclination_rad)),
        "min_elevation_deg": cfg.min_elevation_deg,
    }
    return final
