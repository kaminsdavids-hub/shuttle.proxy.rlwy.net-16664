"""Unit tests for validators — physics and system constraint validation."""

import pytest

from validators.physics_validator import PhysicsConstraintValidator
from validators.system_validator import SystemConstraints, SystemConstraintValidator


# ---------------------------------------------------------------------------
# PhysicsConstraintValidator — chip mode
# ---------------------------------------------------------------------------

class TestPhysicsValidatorChip:
    def setup_method(self):
        self.v = PhysicsConstraintValidator(mode="chip")

    def test_valid_invention_passes(self):
        invention = {
            "total_power_w": 20.0,
            "total_mass_g": 60.0,
            "tid_margin_krad": 250.0,
            "thermal_gradient_c": 10.0,
        }
        ok, errors = self.v.validate(invention)
        assert ok is True
        assert errors == []

    def test_power_exceeds_limit(self):
        invention = {
            "total_power_w": 30.0,
            "total_mass_g": 60.0,
            "tid_margin_krad": 250.0,
            "thermal_gradient_c": 10.0,
        }
        ok, errors = self.v.validate(invention)
        assert ok is False
        assert any("Power" in e for e in errors)

    def test_mass_exceeds_limit(self):
        invention = {
            "total_power_w": 20.0,
            "total_mass_g": 100.0,
            "tid_margin_krad": 250.0,
            "thermal_gradient_c": 10.0,
        }
        ok, errors = self.v.validate(invention)
        assert ok is False
        assert any("Mass" in e for e in errors)

    def test_tid_below_minimum(self):
        invention = {
            "total_power_w": 20.0,
            "total_mass_g": 60.0,
            "tid_margin_krad": 100.0,
            "thermal_gradient_c": 10.0,
        }
        ok, errors = self.v.validate(invention)
        assert ok is False
        assert any("TID" in e for e in errors)

    def test_thermal_exceeds(self):
        invention = {
            "total_power_w": 20.0,
            "total_mass_g": 60.0,
            "tid_margin_krad": 250.0,
            "thermal_gradient_c": 20.0,
        }
        ok, errors = self.v.validate(invention)
        assert ok is False
        assert any("Thermal" in e for e in errors)

    def test_multiple_violations(self):
        invention = {
            "total_power_w": 30.0,
            "total_mass_g": 100.0,
            "tid_margin_krad": 100.0,
            "thermal_gradient_c": 20.0,
        }
        ok, errors = self.v.validate(invention)
        assert ok is False
        assert len(errors) == 4

    def test_exact_boundary_values_pass(self):
        invention = {
            "total_power_w": 25.0,
            "total_mass_g": 80.0,
            "tid_margin_krad": 200.0,
            "thermal_gradient_c": 15.0,
        }
        ok, errors = self.v.validate(invention)
        assert ok is True

    def test_missing_fields_default_to_zero(self):
        ok, errors = self.v.validate({})
        # power=0 < 25 ✓, mass=0 < 80 ✓, tid=0 < 200 ✗, thermal=0 < 15 ✓
        assert ok is False
        assert len(errors) == 1
        assert any("TID" in e for e in errors)


# ---------------------------------------------------------------------------
# PhysicsConstraintValidator — aerospace mode
# ---------------------------------------------------------------------------

class TestPhysicsValidatorAerospace:
    def setup_method(self):
        self.v = PhysicsConstraintValidator(mode="aerospace")

    def test_valid_passes(self):
        invention = {
            "response_time_ms": 5.0,
            "operating_power_w": 200.0,
            "safety_factor": 3.0,
            "mtbf_hours": 20_000.0,
            "thermal_gradient_c": 50.0,
        }
        ok, errors = self.v.validate(invention)
        assert ok is True
        assert errors == []

    def test_response_time_too_slow(self):
        invention = {
            "response_time_ms": 15.0,
            "operating_power_w": 200.0,
            "safety_factor": 3.0,
            "mtbf_hours": 20_000.0,
            "thermal_gradient_c": 50.0,
        }
        ok, errors = self.v.validate(invention)
        assert ok is False
        assert any("Response time" in e for e in errors)

    def test_power_too_high(self):
        invention = {
            "response_time_ms": 5.0,
            "operating_power_w": 600.0,
            "safety_factor": 3.0,
            "mtbf_hours": 20_000.0,
            "thermal_gradient_c": 50.0,
        }
        ok, errors = self.v.validate(invention)
        assert ok is False
        assert any("power" in e.lower() for e in errors)

    def test_safety_factor_too_low(self):
        invention = {
            "response_time_ms": 5.0,
            "operating_power_w": 200.0,
            "safety_factor": 1.0,
            "mtbf_hours": 20_000.0,
            "thermal_gradient_c": 50.0,
        }
        ok, errors = self.v.validate(invention)
        assert ok is False
        assert any("Safety" in e for e in errors)

    def test_mtbf_too_low(self):
        invention = {
            "response_time_ms": 5.0,
            "operating_power_w": 200.0,
            "safety_factor": 3.0,
            "mtbf_hours": 5000.0,
            "thermal_gradient_c": 50.0,
        }
        ok, errors = self.v.validate(invention)
        assert ok is False
        assert any("MTBF" in e for e in errors)

    def test_thermal_too_high(self):
        invention = {
            "response_time_ms": 5.0,
            "operating_power_w": 200.0,
            "safety_factor": 3.0,
            "mtbf_hours": 20_000.0,
            "thermal_gradient_c": 100.0,
        }
        ok, errors = self.v.validate(invention)
        assert ok is False
        assert any("Thermal" in e for e in errors)

    def test_constraints_attribute(self):
        assert self.v.constraints == PhysicsConstraintValidator.AEROSPACE_CONSTRAINTS


# ---------------------------------------------------------------------------
# SystemConstraintValidator
# ---------------------------------------------------------------------------

class TestSystemConstraintValidator:
    def setup_method(self):
        self.v = SystemConstraintValidator()

    def _valid_result(self):
        return {
            "total_power_w": 20.0,
            "total_mass_g": 60.0,
            "tid_margin_krad": 250.0,
            "constellation_p05_gbps": 0.1,
            "constellation_outage_frac": 0.10,
            "constellation_p95_latency_ms": 8.0,
            "system_feasible": True,
            "system_errors": [],
        }

    def test_valid_passes(self):
        ok, errors = self.v.validate(self._valid_result())
        assert ok is True
        assert errors == []

    def test_power_violation(self):
        r = self._valid_result()
        r["total_power_w"] = 30.0
        ok, errors = self.v.validate(r)
        assert ok is False
        assert any("Power" in e for e in errors)

    def test_mass_violation(self):
        r = self._valid_result()
        r["total_mass_g"] = 100.0
        ok, errors = self.v.validate(r)
        assert ok is False
        assert any("Mass" in e for e in errors)

    def test_tid_violation(self):
        r = self._valid_result()
        r["tid_margin_krad"] = 100.0
        ok, errors = self.v.validate(r)
        assert ok is False
        assert any("TID" in e for e in errors)

    def test_p05_too_low(self):
        r = self._valid_result()
        r["constellation_p05_gbps"] = 0.01
        ok, errors = self.v.validate(r)
        assert ok is False
        assert any("5th-percentile" in e for e in errors)

    def test_p05_low_with_inclination_hint(self):
        r = self._valid_result()
        r["constellation_p05_gbps"] = 0.01
        r["constellation_inclination_deg"] = 53.0
        ok, errors = self.v.validate(r)
        assert ok is False
        assert any("polar coverage gap" in e for e in errors)

    def test_outage_too_high(self):
        r = self._valid_result()
        r["constellation_outage_frac"] = 0.30
        ok, errors = self.v.validate(r)
        assert ok is False
        assert any("outage" in e.lower() for e in errors)

    def test_latency_too_high(self):
        r = self._valid_result()
        r["constellation_p95_latency_ms"] = 30.0
        ok, errors = self.v.validate(r)
        assert ok is False
        assert any("latency" in e.lower() for e in errors)

    def test_adapter_not_feasible(self):
        r = self._valid_result()
        r["system_feasible"] = False
        ok, errors = self.v.validate(r)
        assert ok is False
        assert any("system_feasible=False" in e for e in errors)

    def test_adapter_errors_propagated(self):
        r = self._valid_result()
        r["system_errors"] = ["Some adapter error"]
        ok, errors = self.v.validate(r)
        assert ok is False
        assert any("Some adapter error" in e for e in errors)

    def test_custom_constraints(self):
        constraints = SystemConstraints(
            max_power_w=10.0,
            min_p05_gbps=0.2,
        )
        v = SystemConstraintValidator(constraints)
        r = self._valid_result()
        r["total_power_w"] = 15.0
        ok, errors = v.validate(r)
        assert ok is False
        assert any("Power" in e for e in errors)

    def test_default_constraints(self):
        c = SystemConstraints()
        assert c.max_power_w == 25.0
        assert c.max_mass_g == 80.0
        assert c.min_tid_krad == 200.0
        assert c.min_p05_gbps == 0.05
        assert c.max_outage_frac == 0.20
        assert c.max_p95_latency_ms == 22.0
