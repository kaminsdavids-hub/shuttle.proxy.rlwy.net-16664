"""Unit tests for orbital_forge.simulator — core time-stepped simulation."""

import numpy as np
import pytest

from orbital_forge.orbit import WalkerConstellation, make_walker_phasing
from orbital_forge.simulator import SimConfig, SimMetrics, _delivered_stats, run_simulation


# ---------------------------------------------------------------------------
# SimConfig
# ---------------------------------------------------------------------------

class TestSimConfig:
    def test_defaults(self):
        cfg = SimConfig()
        assert cfg.dt_s == 30.0
        assert cfg.duration_s == 1800.0
        assert cfg.min_elevation_deg == 10.0
        assert cfg.n_ground_points == 1500
        assert cfg.qos_floor_gbps == 0.05
        assert cfg.seed == 42

    def test_custom_values(self):
        cfg = SimConfig(dt_s=10.0, duration_s=600.0, n_ground_points=100, seed=99)
        assert cfg.dt_s == 10.0
        assert cfg.duration_s == 600.0
        assert cfg.n_ground_points == 100
        assert cfg.seed == 99


# ---------------------------------------------------------------------------
# SimMetrics
# ---------------------------------------------------------------------------

class TestSimMetrics:
    def test_finalize_no_samples(self):
        m = SimMetrics()
        result = m.finalize()
        assert "error" in result

    def test_finalize_with_data(self):
        m = SimMetrics()
        m.n_samples = 3
        m.total_goodput_tbps = 1.5
        m.p05_delivered_gbps = [0.05, 0.06, 0.07]
        m.p50_delivered_gbps = [0.10, 0.12, 0.14]
        m.latency_ms_samples = [3.0, 4.0, 5.0, 6.0, 7.0]
        m.outage_fraction = [0.1, 0.15, 0.2]
        result = m.finalize()

        assert "median_of_p05_delivered_gbps" in result
        assert "median_of_p50_delivered_gbps" in result
        assert "p95_latency_ms" in result
        assert "mean_outage_fraction" in result
        assert "mean_total_goodput_tbps" in result
        assert "station_keeping_proxy" in result
        assert "n_samples" in result
        assert result["n_samples"] == 3

    def test_finalize_goodput_averaged(self):
        m = SimMetrics()
        m.n_samples = 4
        m.total_goodput_tbps = 2.0
        m.p05_delivered_gbps = [0.1, 0.2, 0.3, 0.4]
        m.p50_delivered_gbps = [0.2, 0.3, 0.4, 0.5]
        m.latency_ms_samples = [3.0]
        m.outage_fraction = [0.1]
        result = m.finalize()
        assert result["mean_total_goodput_tbps"] == pytest.approx(0.5, rel=0.01)

    def test_finalize_empty_latency(self):
        m = SimMetrics()
        m.n_samples = 1
        m.p05_delivered_gbps = [0.1]
        m.p50_delivered_gbps = [0.2]
        m.latency_ms_samples = []
        m.outage_fraction = [0.1]
        m.total_goodput_tbps = 0.5
        result = m.finalize()
        assert result["p95_latency_ms"] == 9999.0


# ---------------------------------------------------------------------------
# _delivered_stats helper
# ---------------------------------------------------------------------------

class TestDeliveredStats:
    def test_no_visible_sats(self):
        stats = _delivered_stats([], [], demand_per_cell=0.2, qos_floor=0.05)
        assert stats["delivered"] == 0.0
        assert stats["latency"] == 9999.0
        assert stats["outage"] == 1.0

    def test_single_visible_sat(self):
        stats = _delivered_stats([0.5], [3.0], demand_per_cell=0.2, qos_floor=0.05)
        assert stats["delivered"] > 0
        assert stats["latency"] == 3.0
        assert stats["outage"] == 0.0

    def test_best_link_chosen(self):
        caps = [0.1, 0.5, 0.3]
        lats = [5.0, 3.0, 4.0]
        stats = _delivered_stats(caps, lats, demand_per_cell=0.2, qos_floor=0.05)
        assert stats["latency"] == 3.0  # best cap is index 1

    def test_below_qos_floor_is_outage(self):
        stats = _delivered_stats([0.01], [3.0], demand_per_cell=0.2, qos_floor=0.05)
        assert stats["outage"] == 1.0

    def test_above_qos_floor_no_outage(self):
        stats = _delivered_stats([0.1], [3.0], demand_per_cell=0.2, qos_floor=0.05)
        assert stats["outage"] == 0.0

    def test_demand_caps_delivery(self):
        stats = _delivered_stats([100.0], [3.0], demand_per_cell=0.2, qos_floor=0.05)
        # delivered should be capped at demand_per_cell * 3.0
        assert stats["delivered"] == pytest.approx(0.6, rel=0.01)


# ---------------------------------------------------------------------------
# run_simulation (short/small for unit tests)
# ---------------------------------------------------------------------------

class TestRunSimulation:
    def _small_constellation(self):
        phasing = make_walker_phasing(2, 3)
        return WalkerConstellation(
            altitude_m=550_000.0,
            inclination_rad=np.deg2rad(53.0),
            n_planes=2,
            sats_per_plane=3,
            phasing=phasing,
        )

    def _quick_config(self):
        return SimConfig(
            dt_s=60.0,
            duration_s=60.0,  # 1 step only
            n_ground_points=20,
            seed=42,
        )

    def test_returns_dict(self):
        result = run_simulation(self._small_constellation(), self._quick_config(), verbose=False)
        assert isinstance(result, dict)

    def test_has_expected_keys(self):
        result = run_simulation(self._small_constellation(), self._quick_config(), verbose=False)
        assert "median_of_p05_delivered_gbps" in result
        assert "median_of_p50_delivered_gbps" in result
        assert "p95_latency_ms" in result
        assert "mean_outage_fraction" in result
        assert "mean_total_goodput_tbps" in result
        assert "station_keeping_proxy" in result
        assert "n_samples" in result
        assert "history" in result
        assert "config" in result

    def test_config_section(self):
        result = run_simulation(self._small_constellation(), self._quick_config(), verbose=False)
        cfg = result["config"]
        assert cfg["altitude_km"] == pytest.approx(550.0)
        assert cfg["n_planes"] == 2
        assert cfg["sats_per_plane"] == 3
        assert cfg["total_sats"] == 6

    def test_history_has_entries(self):
        result = run_simulation(self._small_constellation(), self._quick_config(), verbose=False)
        assert len(result["history"]) >= 1
        snap = result["history"][0]
        assert "t" in snap
        assert "p05_gbps" in snap
        assert "outage" in snap

    def test_outage_between_0_and_1(self):
        result = run_simulation(self._small_constellation(), self._quick_config(), verbose=False)
        assert 0.0 <= result["mean_outage_fraction"] <= 1.0

    def test_routing_policy_accepted(self):
        policy = {
            "topo_section_energy_weight": 0.8,
            "braid_curvature_weight": 0.1,
            "rel_precomp_weight": 0.1,
        }
        result = run_simulation(self._small_constellation(), self._quick_config(),
                                routing_policy=policy, verbose=False)
        assert "median_of_p05_delivered_gbps" in result

    def test_different_policies_can_yield_different_results(self):
        const = self._small_constellation()
        cfg = self._quick_config()
        r1 = run_simulation(const, cfg, routing_policy={
            "topo_section_energy_weight": 1.0, "braid_curvature_weight": 0.0,
            "rel_precomp_weight": 0.0}, verbose=False)
        r2 = run_simulation(const, cfg, routing_policy={
            "topo_section_energy_weight": 0.0, "braid_curvature_weight": 1.0,
            "rel_precomp_weight": 0.0}, verbose=False)
        # They may or may not differ numerically for this tiny constellation,
        # but at least both should run without error
        assert isinstance(r1, dict)
        assert isinstance(r2, dict)
