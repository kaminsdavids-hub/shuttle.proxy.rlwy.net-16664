"""
System-level constraint validator for constellation + payload proposals.

This is the "physics gate" analogue for whole-system inventions (mega-constellations
whose performance is enabled by coordinated Maniflood payloads).

It consumes the output of the Joint Evaluator + OrbitalForge adapter and applies
hard limits on:
- Per-satellite power / mass / TID (already computed by the joint evaluator)
- System floor performance (p05 bandwidth, outage, latency tail)
- Overall "system feasible" flag returned by the adapter

It is intentionally strict and fail-closed, just like PhysicsConstraintValidator.
"""

from __future__ import annotations
from typing import Dict, Any, List, Tuple
from dataclasses import dataclass


@dataclass
class SystemConstraints:
    # Per-satellite (from joint evaluator)
    max_power_w: float = 25.0
    max_mass_g: float = 80.0
    min_tid_krad: float = 200.0

    # System-level floor performance (what "significantly improves over all of Earth" means)
    min_p05_gbps: float = 0.05          # 50 Mbps 5th-percentile is a low but meaningful bar for a real mega claim
    max_outage_frac: float = 0.20       # at most 20% of the surface chronically below usable broadband
    max_p95_latency_ms: float = 22.0    # user-experienced latency tail


class SystemConstraintValidator:
    def __init__(self, constraints: SystemConstraints | None = None):
        self.constraints = constraints or SystemConstraints()

    def validate(self, system_result: Dict[str, Any]) -> Tuple[bool, List[str]]:
        """
        system_result is expected to be the dict returned by
        orbital_forge.integrations.joint_evaluator_adapter.to_invention_machine_dict(...)
        or the raw ConstellationEvaluationResult turned into a dict.
        """
        errors: List[str] = []

        power = float(system_result.get("total_power_w", 0.0))
        mass = float(system_result.get("total_mass_g", 0.0))
        tid = float(system_result.get("tid_margin_krad", 0.0))

        p05 = float(system_result.get("constellation_p05_gbps", 0.0))
        outage = float(system_result.get("constellation_outage_frac", 1.0))
        lat = float(system_result.get("constellation_p95_latency_ms", 9999.0))

        sys_feas = system_result.get("system_feasible", system_result.get("feasible", False))
        sys_errors = system_result.get("system_errors", [])

        if power > self.constraints.max_power_w:
            errors.append(f"Power exceeds limit: {power}W > {self.constraints.max_power_w}W")
        if mass > self.constraints.max_mass_g:
            errors.append(f"Mass exceeds limit: {mass}g > {self.constraints.max_mass_g}g")
        if tid < self.constraints.min_tid_krad:
            errors.append(f"Insufficient TID margin: {tid} krad < {self.constraints.min_tid_krad} krad")

        if p05 < self.constraints.min_p05_gbps:
            inc_raw = system_result.get("constellation_inclination_deg") or system_result.get("rel_inclination_deg") or 0
            inc = float(inc_raw) if inc_raw is not None else 0.0
            msg = f"5th-percentile global bandwidth too low: {p05:.4f} Gbps"
            if inc and inc < 70:
                msg += f" (likely polar coverage gap: inclination={inc:.1f}°; satellites do not reach high latitudes)"
            errors.append(msg)
        if outage > self.constraints.max_outage_frac:
            errors.append(f"Surface outage too high: {outage*100:.1f}%")
        if lat > self.constraints.max_p95_latency_ms:
            errors.append(f"p95 latency tail too high: {lat:.1f} ms")

        if not sys_feas:
            errors.append("Adapter reported system_feasible=False")
        errors.extend([f"Adapter: {e}" for e in sys_errors if e not in errors])

        return len(errors) == 0, errors
