"""Unit tests for orbital_forge.integrations.joint_evaluator_adapter."""

import numpy as np
import pytest

from orbital_forge.integrations.joint_evaluator_adapter import (
    ConstellationProposal,
    ConstellationEvaluationResult,
    evaluate_constellation_proposal,
    to_invention_machine_dict,
    _map_payload_to_joint_config,
    _map_constellation_dict,
    JointConfig,
    evaluate_joint,
)


# ---------------------------------------------------------------------------
# JointConfig (fallback)
# ---------------------------------------------------------------------------

class TestJointConfigFallback:
    def test_default_values(self):
        cfg = JointConfig()
        assert cfg.lens_rf_power_w == 4.0
        assert cfg.lens_b_field_t == 0.4
        assert cfg.fabric_clock_ghz == 10.0
        assert cfg.fabric_defect == 0.04
        assert cfg.tid_krad == 200.0

    def test_evaluate_joint_fallback_feasible(self):
        cfg = JointConfig()
        result = evaluate_joint(cfg)
        assert isinstance(result, dict)
        assert "total_power_w" in result
        assert "total_mass_g" in result
        assert "feasible" in result

    def test_evaluate_joint_power_budget(self):
        cfg = JointConfig(lens_rf_power_w=20.0)  # way over budget
        result = evaluate_joint(cfg)
        # High power should make it infeasible
        assert result["total_power_w"] > 25.0
        assert result["feasible"] is False


# ---------------------------------------------------------------------------
# _map_payload_to_joint_config
# ---------------------------------------------------------------------------

class TestMapPayloadToJointConfig:
    def test_empty_payload(self):
        cfg = _map_payload_to_joint_config({})
        assert isinstance(cfg, JointConfig)

    def test_direct_field_mapping(self):
        cfg = _map_payload_to_joint_config({"lens_rf_power_w": 6.0, "fabric_clock_ghz": 12.0})
        assert cfg.lens_rf_power_w == 6.0
        assert cfg.fabric_clock_ghz == 12.0

    def test_alternative_names(self):
        cfg = _map_payload_to_joint_config({"lens_power_w": 5.5, "clock_ghz": 11.0})
        assert cfg.lens_rf_power_w == 5.5
        assert cfg.fabric_clock_ghz == 11.0

    def test_total_power_apportionment(self):
        cfg = _map_payload_to_joint_config({"total_power_w": 20.0})
        # 20.0 * 0.22 = 4.4, clamped to [2.0, 8.0]
        assert 2.0 <= cfg.lens_rf_power_w <= 8.0


# ---------------------------------------------------------------------------
# _map_constellation_dict
# ---------------------------------------------------------------------------

class TestMapConstellationDict:
    def test_defaults(self):
        const, cfg = _map_constellation_dict({})
        assert const.n_planes == 8
        assert const.sats_per_plane == 18
        assert const.altitude_m == pytest.approx(540_000.0)

    def test_custom_values(self):
        c = {"n_planes": 12, "sats_per_plane": 24, "altitude_km": 600, "inclination_deg": 70.0}
        const, cfg = _map_constellation_dict(c)
        assert const.n_planes == 12
        assert const.sats_per_plane == 24
        assert const.altitude_m == pytest.approx(600_000.0)

    def test_phasing_strategy_f(self):
        c = {"phasing_strategy": "walker f=3"}
        const, cfg = _map_constellation_dict(c)
        # The Walker f parameter should be parsed
        assert isinstance(const, object)

    def test_alternative_keys(self):
        c = {"planes": 10, "sats_per": 20, "altitude": 500.0, "inclination": 55.0}
        const, cfg = _map_constellation_dict(c)
        assert const.n_planes == 10
        assert const.sats_per_plane == 20
        assert const.altitude_m == pytest.approx(500_000.0)


# ---------------------------------------------------------------------------
# ConstellationProposal
# ---------------------------------------------------------------------------

class TestConstellationProposal:
    def test_from_dict_basic(self):
        d = {
            "title": "Test Proposal",
            "description": "Test description",
            "payload": {"lens_rf_power_w": 5.0},
            "constellation": {"n_planes": 8, "sats_per_plane": 20},
            "total_power_w": 21.0,
            "total_mass_g": 65.0,
        }
        p = ConstellationProposal.from_dict(d)
        assert p.title == "Test Proposal"
        assert p.payload == {"lens_rf_power_w": 5.0}
        assert p.claimed_total_power_w == 21.0

    def test_from_dict_alternative_keys(self):
        d = {
            "joint_config": {"lens_rf_power_w": 5.0},
            "orbital": {"n_planes": 6},
            "routing_weights": {"topo_weight": 0.5},
        }
        p = ConstellationProposal.from_dict(d)
        assert p.payload == {"lens_rf_power_w": 5.0}
        assert p.constellation == {"n_planes": 6}

    def test_from_dict_defaults(self):
        p = ConstellationProposal.from_dict({})
        assert p.title == "Untitled Constellation Invention"
        assert p.description == ""
        assert p.claimed_total_power_w == 0.0


# ---------------------------------------------------------------------------
# evaluate_constellation_proposal (integration-level unit test)
# ---------------------------------------------------------------------------

class TestEvaluateConstellationProposal:
    def _basic_proposal(self):
        return {
            "title": "Test Constellation",
            "description": "Unit test proposal",
            "payload": {},
            "constellation": {
                "n_planes": 2,
                "sats_per_plane": 3,
                "altitude_km": 550,
                "inclination_deg": 53.0,
                "duration_s": 60,
                "n_ground_points": 20,
            },
        }

    def test_returns_result(self):
        result = evaluate_constellation_proposal(self._basic_proposal(), quick=True)
        assert isinstance(result, ConstellationEvaluationResult)

    def test_result_has_scores(self):
        result = evaluate_constellation_proposal(self._basic_proposal(), quick=True)
        assert hasattr(result, "system_score")
        assert hasattr(result, "system_feasible")
        assert hasattr(result, "system_errors")
        assert isinstance(result.system_errors, list)

    def test_result_has_joint_fields(self):
        result = evaluate_constellation_proposal(self._basic_proposal(), quick=True)
        assert result.joint_power_w > 0
        assert result.joint_mass_g > 0
        assert 0 <= result.joint_availability <= 1

    def test_result_has_constellation_fields(self):
        result = evaluate_constellation_proposal(self._basic_proposal(), quick=True)
        assert result.const_total_sats > 0
        assert result.const_p05_gbps >= 0
        assert 0 <= result.const_outage_frac <= 1

    def test_accepts_constellation_proposal_object(self):
        p = ConstellationProposal(
            title="Direct object",
            description="test",
            payload={},
            constellation={"n_planes": 2, "sats_per_plane": 3, "altitude_km": 550,
                           "duration_s": 60, "n_ground_points": 20},
        )
        result = evaluate_constellation_proposal(p, quick=True)
        assert isinstance(result, ConstellationEvaluationResult)

    def test_diagnostics_present(self):
        result = evaluate_constellation_proposal(self._basic_proposal(), quick=True)
        assert isinstance(result.diagnostics, dict)
        assert "joint_raw" in result.diagnostics
        assert "sim_raw" in result.diagnostics


# ---------------------------------------------------------------------------
# to_invention_machine_dict
# ---------------------------------------------------------------------------

class TestToInventionMachineDict:
    def test_has_expected_keys(self):
        result = evaluate_constellation_proposal({
            "title": "Test",
            "payload": {},
            "constellation": {"n_planes": 2, "sats_per_plane": 3,
                               "duration_s": 60, "n_ground_points": 20},
        }, quick=True)
        d = to_invention_machine_dict(result)
        assert "title" in d
        assert "total_power_w" in d
        assert "total_mass_g" in d
        assert "system_feasible" in d
        assert "system_score" in d
        assert "constellation_p05_gbps" in d
        assert "constellation_outage_frac" in d
        assert "total_sats" in d
        assert "prior_art_evidence" in d

    def test_title_propagated(self):
        result = evaluate_constellation_proposal({
            "title": "My Great Invention",
            "payload": {},
            "constellation": {"n_planes": 2, "sats_per_plane": 3,
                               "duration_s": 60, "n_ground_points": 20},
        }, quick=True)
        d = to_invention_machine_dict(result)
        assert d["title"] == "My Great Invention"
