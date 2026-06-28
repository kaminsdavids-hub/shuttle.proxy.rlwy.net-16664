from __future__ import annotations
from typing import Dict, Any, List, Tuple

class PhysicsConstraintValidator:
    CHIP_CONSTRAINTS = {
        "max_power_w": 25.0,
        "max_mass_g": 80.0,
        "min_tid_krad": 200.0,
        "max_thermal_gradient_c": 15.0,
    }

    AEROSPACE_CONSTRAINTS = {
        "max_response_time_ms": 10.0,    # safety-critical control loop
        "max_operating_power_w": 500.0,  # avionics power budget
        "min_safety_factor": 2.0,        # structural/functional safety margin
        "min_mtbf_hours": 10000.0,       # DO-178C / DO-254 reliability floor
        "max_thermal_gradient_c": 85.0,  # MIL-STD-810 operating temp range
    }

    def __init__(self, mode: str = "chip"):
        self.mode = mode
        self.constraints = self.AEROSPACE_CONSTRAINTS if mode == "aerospace" else self.CHIP_CONSTRAINTS

    def validate(self, invention: Dict[str, Any]) -> Tuple[bool, List[str]]:
        errors = []
        if self.mode == "aerospace":
            rt = invention.get("response_time_ms", 0)
            pw = invention.get("operating_power_w", 0)
            sf = invention.get("safety_factor", 0)
            mtbf = invention.get("mtbf_hours", 0)
            therm = invention.get("thermal_gradient_c", 0)
            if rt > self.constraints["max_response_time_ms"]:
                errors.append(f"Response time too slow: {rt} ms > {self.constraints['max_response_time_ms']} ms")
            if pw > self.constraints["max_operating_power_w"]:
                errors.append(f"Operating power exceeds avionics budget: {pw}W")
            if sf < self.constraints["min_safety_factor"]:
                errors.append(f"Safety factor too low: {sf} < {self.constraints['min_safety_factor']}")
            if mtbf < self.constraints["min_mtbf_hours"]:
                errors.append(f"MTBF too low: {mtbf} hours < {self.constraints['min_mtbf_hours']} hours")
            if therm > self.constraints["max_thermal_gradient_c"]:
                errors.append(f"Thermal gradient too high: {therm}C")
        else:
            power = invention.get("total_power_w", 0)
            mass = invention.get("total_mass_g", 0)
            tid = invention.get("tid_margin_krad", 0)
            therm = invention.get("thermal_gradient_c", 0)
            if power > self.constraints["max_power_w"]:
                errors.append(f"Power exceeds limit: {power}W")
            if mass > self.constraints["max_mass_g"]:
                errors.append(f"Mass exceeds limit: {mass}g")
            if tid < self.constraints["min_tid_krad"]:
                errors.append(f"Insufficient TID margin: {tid} krad")
            if therm > self.constraints["max_thermal_gradient_c"]:
                errors.append(f"Thermal gradient too high: {therm}C")

        return len(errors) == 0, errors
