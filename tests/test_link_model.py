"""Unit tests for orbital_forge.link_model — link budget and capacity model."""

import numpy as np
import pytest

from orbital_forge.link_model import (
    _free_space_loss_db,
    _elevation_loss_db,
    conventional_capacity_gbps,
    enhanced_capacity_gbps,
    link_latency_ms,
    _try_import_oracles,
    REF_ISL_FREQ_GHZ,
    REF_USER_FREQ_GHZ,
    REF_ISL_TX_POWER_W,
    REF_USER_TX_POWER_W,
    C,
    R_EARTH,
)
from orbital_forge.orbit import SatState, initial_circular_orbit


# ---------------------------------------------------------------------------
# Free-space path loss
# ---------------------------------------------------------------------------

class TestFreeSpaceLoss:
    def test_zero_range_gives_zero(self):
        assert _free_space_loss_db(0.0, 12.0) == pytest.approx(0.0)

    def test_negative_range_gives_zero(self):
        assert _free_space_loss_db(-100.0, 12.0) == pytest.approx(0.0)

    def test_increases_with_range(self):
        loss_short = _free_space_loss_db(500_000, 12.0)
        loss_long = _free_space_loss_db(2_000_000, 12.0)
        assert loss_long > loss_short

    def test_increases_with_frequency(self):
        loss_low = _free_space_loss_db(1_000_000, 2.0)
        loss_high = _free_space_loss_db(1_000_000, 30.0)
        assert loss_high > loss_low

    def test_known_value(self):
        # FSPL formula: 20*log10(4*pi*d/lambda)
        # At 12 GHz, lambda = c / (12e9) ≈ 0.025 m
        # At 1000 km = 1e6 m: FSPL = 20*log10(4*pi*1e6/0.025)
        lam = C / (12e9)
        expected = 20 * np.log10(4 * np.pi * 1e6 / lam)
        actual = _free_space_loss_db(1e6, 12.0)
        assert actual == pytest.approx(expected, rel=1e-6)


# ---------------------------------------------------------------------------
# Elevation loss
# ---------------------------------------------------------------------------

class TestElevationLoss:
    def test_zenith_minimal(self):
        loss_zenith = _elevation_loss_db(90.0)
        assert loss_zenith < 1.0  # Should be very small at zenith

    def test_low_elevation_higher(self):
        loss_low = _elevation_loss_db(10.0)
        loss_high = _elevation_loss_db(60.0)
        assert loss_low > loss_high

    def test_clamped_below_3(self):
        # Below 3 degrees should clamp to 3
        loss_2 = _elevation_loss_db(2.0)
        loss_3 = _elevation_loss_db(3.0)
        assert loss_2 == pytest.approx(loss_3)


# ---------------------------------------------------------------------------
# Conventional capacity
# ---------------------------------------------------------------------------

class TestConventionalCapacity:
    def test_positive_capacity(self):
        cap = conventional_capacity_gbps(range_m=600_000, el_deg=45.0, is_isl=False)
        assert cap > 0

    def test_isl_vs_user_link(self):
        cap_isl = conventional_capacity_gbps(range_m=1_000_000, el_deg=45.0, is_isl=True)
        cap_user = conventional_capacity_gbps(range_m=600_000, el_deg=45.0, is_isl=False)
        # Both should be positive
        assert cap_isl > 0
        assert cap_user > 0

    def test_shorter_range_higher_capacity(self):
        cap_near = conventional_capacity_gbps(range_m=300_000, el_deg=45.0, is_isl=False)
        cap_far = conventional_capacity_gbps(range_m=2_000_000, el_deg=45.0, is_isl=False)
        assert cap_near > cap_far

    def test_higher_elevation_higher_capacity(self):
        cap_low = conventional_capacity_gbps(range_m=600_000, el_deg=10.0, is_isl=False)
        cap_high = conventional_capacity_gbps(range_m=600_000, el_deg=70.0, is_isl=False)
        assert cap_high > cap_low

    def test_custom_power_increases_capacity(self):
        cap_default = conventional_capacity_gbps(range_m=600_000, el_deg=45.0, is_isl=False)
        cap_high_power = conventional_capacity_gbps(range_m=600_000, el_deg=45.0, is_isl=False,
                                                     tx_power_w=100.0)
        assert cap_high_power > cap_default


# ---------------------------------------------------------------------------
# Enhanced capacity
# ---------------------------------------------------------------------------

class TestEnhancedCapacity:
    def _make_sat_and_ground(self):
        sat = initial_circular_orbit(550_000.0, inclination_rad=0.0,
                                     raan_rad=0.0, mean_anomaly_rad=0.0)
        ground = np.array([R_EARTH, 0, 0])
        return sat, ground

    def test_returns_positive_capacity(self):
        sat, ground = self._make_sat_and_ground()
        cap, diag = enhanced_capacity_gbps(sat, ground, is_isl=False, el_deg=45.0)
        assert cap > 0

    def test_diagnostics_has_expected_keys(self):
        sat, ground = self._make_sat_and_ground()
        cap, diag = enhanced_capacity_gbps(sat, ground, is_isl=False, el_deg=45.0)
        assert "conventional_gbps" in diag
        assert "topo_gain_db" in diag
        assert "effective_latency_factor" in diag
        assert "range_km" in diag
        assert "elevation_deg" in diag

    def test_enhanced_at_least_conventional(self):
        sat, ground = self._make_sat_and_ground()
        cap, diag = enhanced_capacity_gbps(sat, ground, is_isl=False, el_deg=45.0)
        # With noop oracles, enhanced should be >= conventional
        assert cap >= diag["conventional_gbps"] - 0.001

    def test_isl_mode(self):
        sat = initial_circular_orbit(550_000.0, inclination_rad=0.0,
                                     raan_rad=0.0, mean_anomaly_rad=0.0)
        other = initial_circular_orbit(550_000.0, inclination_rad=0.0,
                                       raan_rad=np.pi/6, mean_anomaly_rad=0.0)
        cap, diag = enhanced_capacity_gbps(sat, other.r, is_isl=True, el_deg=45.0)
        assert cap > 0


# ---------------------------------------------------------------------------
# Link latency
# ---------------------------------------------------------------------------

class TestLinkLatency:
    def test_zero_range(self):
        lat = link_latency_ms(0.0)
        # Only processing latency
        assert lat == pytest.approx(0.8, rel=0.1)

    def test_propagation_time(self):
        range_m = 600_000.0
        lat = link_latency_ms(range_m)
        # Propagation = range / c * 1000 ms + 0.8 ms processing
        expected_prop = (range_m / C) * 1000.0
        assert lat == pytest.approx(expected_prop + 0.8, rel=0.01)

    def test_increases_with_range(self):
        lat_near = link_latency_ms(300_000)
        lat_far = link_latency_ms(2_000_000)
        assert lat_far > lat_near

    def test_processing_factor(self):
        lat_default = link_latency_ms(600_000, processing_factor=1.0)
        lat_fast = link_latency_ms(600_000, processing_factor=0.5)
        assert lat_default > lat_fast


# ---------------------------------------------------------------------------
# Oracle import
# ---------------------------------------------------------------------------

class TestTryImportOracles:
    def test_returns_dict(self):
        oracles = _try_import_oracles()
        assert isinstance(oracles, dict)

    def test_has_fallback_keys(self):
        oracles = _try_import_oracles()
        assert "t_section_energy" in oracles
        assert "btrf_stability" in oracles
        assert "rel_doppler" in oracles
        assert "tderf_routing" in oracles

    def test_fallback_oracles_callable(self):
        oracles = _try_import_oracles()
        for name, oracle in oracles.items():
            assert callable(oracle), f"Oracle {name} is not callable"

    def test_t_section_energy_fallback(self):
        oracles = _try_import_oracles()
        result = oracles["t_section_energy"]({"range_km": 500, "is_isl": True})
        assert "energy" in result
        assert isinstance(result["energy"], float)

    def test_btrf_stability_fallback(self):
        oracles = _try_import_oracles()
        result = oracles["btrf_stability"]({"range_km": 500})
        assert "survival_probability" in result

    def test_rel_doppler_fallback(self):
        oracles = _try_import_oracles()
        result = oracles["rel_doppler"](0.00002, np.array([1, 0, 0]))
        assert "doppler_factor" in result

    def test_tderf_routing_fallback(self):
        oracles = _try_import_oracles()
        result = oracles["tderf_routing"]({"range": 500, "isl": True})
        assert "energy_fj" in result
        assert "topological_protection" in result
