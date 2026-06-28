"""Unit tests for orbital_forge.orbit — orbital mechanics core."""

import numpy as np
import pytest

from orbital_forge.orbit import (
    MU_EARTH,
    R_EARTH,
    J2,
    C,
    OMEGA_EARTH,
    SatState,
    two_body_accel,
    j2_accel,
    drag_accel,
    propagate,
    initial_circular_orbit,
    WalkerConstellation,
    make_walker_phasing,
    sample_earth_surface,
    elevation_angle,
    range_km,
    compute_visibility_mask,
    typical_leo_period,
)


# ---------------------------------------------------------------------------
# SatState
# ---------------------------------------------------------------------------

class TestSatState:
    def test_speed(self):
        s = SatState(t=0, r=np.zeros(3), v=np.array([3.0, 4.0, 0.0]))
        assert s.speed == pytest.approx(5.0)

    def test_speed_zero(self):
        s = SatState(t=0, r=np.zeros(3), v=np.zeros(3))
        assert s.speed == pytest.approx(0.0)

    def test_altitude(self):
        alt_m = 550_000.0
        s = SatState(t=0, r=np.array([R_EARTH + alt_m, 0, 0]), v=np.zeros(3))
        assert s.altitude == pytest.approx(alt_m, rel=1e-6)

    def test_altitude_at_surface(self):
        s = SatState(t=0, r=np.array([R_EARTH, 0, 0]), v=np.zeros(3))
        assert s.altitude == pytest.approx(0.0, abs=1.0)


# ---------------------------------------------------------------------------
# Acceleration models
# ---------------------------------------------------------------------------

class TestTwoBodyAccel:
    def test_direction_points_toward_earth(self):
        r = np.array([R_EARTH + 500_000.0, 0, 0])
        a = two_body_accel(r)
        assert a[0] < 0  # acceleration toward origin
        assert a[1] == pytest.approx(0.0, abs=1e-20)
        assert a[2] == pytest.approx(0.0, abs=1e-20)

    def test_magnitude_matches_inverse_square(self):
        r_mag = R_EARTH + 550_000.0
        r = np.array([r_mag, 0, 0])
        a = two_body_accel(r)
        expected = MU_EARTH / r_mag**2
        assert abs(np.linalg.norm(a)) == pytest.approx(expected, rel=1e-8)

    def test_symmetry(self):
        r = np.array([0, R_EARTH + 500_000, 0])
        a = two_body_accel(r)
        assert a[0] == pytest.approx(0.0, abs=1e-20)
        assert a[1] < 0
        assert a[2] == pytest.approx(0.0, abs=1e-20)


class TestJ2Accel:
    def test_equatorial_has_no_z_contribution(self):
        r = np.array([R_EARTH + 500_000.0, 0, 0])
        a = j2_accel(r)
        # At equator (z=0), az should be 0
        assert a[2] == pytest.approx(0.0, abs=1e-30)

    def test_nonzero_at_polar(self):
        r = np.array([0, 0, R_EARTH + 500_000.0])
        a = j2_accel(r)
        assert np.linalg.norm(a) > 0

    def test_magnitude_much_smaller_than_two_body(self):
        r = np.array([R_EARTH + 500_000.0, 0, 0])
        a_tb = np.linalg.norm(two_body_accel(r))
        a_j2 = np.linalg.norm(j2_accel(r))
        # J2 should be ~1e-3 of two-body
        assert a_j2 / a_tb < 0.01


class TestDragAccel:
    def test_zero_velocity_gives_zero_drag(self):
        r = np.array([R_EARTH + 500_000.0, 0, 0])
        v = np.zeros(3)
        a = drag_accel(r, v)
        np.testing.assert_array_equal(a, np.zeros(3))

    def test_drag_opposes_velocity(self):
        r = np.array([R_EARTH + 500_000.0, 0, 0])
        v = np.array([0, 7600.0, 0])
        a = drag_accel(r, v)
        assert a[1] < 0  # opposes positive y-velocity

    def test_higher_speed_gives_larger_drag(self):
        r = np.array([R_EARTH + 500_000.0, 0, 0])
        a_slow = np.linalg.norm(drag_accel(r, np.array([0, 1000.0, 0])))
        a_fast = np.linalg.norm(drag_accel(r, np.array([0, 8000.0, 0])))
        assert a_fast > a_slow


# ---------------------------------------------------------------------------
# Propagation
# ---------------------------------------------------------------------------

class TestPropagate:
    def _circular_state(self, alt_m=550_000.0):
        return initial_circular_orbit(alt_m, inclination_rad=0.0, raan_rad=0.0,
                                      mean_anomaly_rad=0.0)

    def test_preserves_altitude_roughly(self):
        s0 = self._circular_state()
        alt0 = s0.altitude
        s1 = propagate(s0, dt=60.0, include_j2=False, include_drag=False)
        # Pure two-body circular orbit should maintain altitude
        assert s1.altitude == pytest.approx(alt0, rel=1e-4)

    def test_time_advances(self):
        s0 = self._circular_state()
        s1 = propagate(s0, dt=30.0)
        assert s1.t == pytest.approx(s0.t + 30.0)

    def test_position_changes(self):
        s0 = self._circular_state()
        s1 = propagate(s0, dt=60.0)
        assert not np.allclose(s0.r, s1.r)

    def test_speed_preserved_in_two_body(self):
        s0 = self._circular_state()
        s1 = propagate(s0, dt=60.0, include_j2=False, include_drag=False)
        assert s1.speed == pytest.approx(s0.speed, rel=1e-4)

    def test_j2_causes_slight_drift(self):
        s0 = self._circular_state()
        s_no_j2 = propagate(s0, dt=300.0, include_j2=False)
        s_with_j2 = propagate(s0, dt=300.0, include_j2=True)
        diff = np.linalg.norm(s_no_j2.r - s_with_j2.r)
        assert diff > 0.1  # J2 should cause measurable difference


# ---------------------------------------------------------------------------
# Initial circular orbit
# ---------------------------------------------------------------------------

class TestInitialCircularOrbit:
    def test_altitude_matches(self):
        alt = 550_000.0
        s = initial_circular_orbit(alt, inclination_rad=0.0, raan_rad=0.0,
                                   mean_anomaly_rad=0.0)
        assert s.altitude == pytest.approx(alt, rel=1e-6)

    def test_circular_velocity(self):
        alt = 550_000.0
        a = R_EARTH + alt
        v_expected = np.sqrt(MU_EARTH / a)
        s = initial_circular_orbit(alt, inclination_rad=0.0, raan_rad=0.0,
                                   mean_anomaly_rad=0.0)
        assert s.speed == pytest.approx(v_expected, rel=1e-6)

    def test_inclination_tilts_orbit(self):
        s_equatorial = initial_circular_orbit(550_000.0, inclination_rad=0.0,
                                              raan_rad=0.0, mean_anomaly_rad=np.pi/2)
        s_inclined = initial_circular_orbit(550_000.0, inclination_rad=np.deg2rad(53.0),
                                            raan_rad=0.0, mean_anomaly_rad=np.pi/2)
        # Inclined orbit should have nonzero z component
        assert abs(s_inclined.r[2]) > abs(s_equatorial.r[2]) + 100_000

    def test_mean_anomaly_zero_puts_on_x_axis(self):
        s = initial_circular_orbit(550_000.0, inclination_rad=0.0,
                                   raan_rad=0.0, mean_anomaly_rad=0.0)
        assert s.r[0] > 0
        assert s.r[1] == pytest.approx(0.0, abs=1.0)
        assert s.r[2] == pytest.approx(0.0, abs=1.0)

    def test_raan_rotates_ascending_node(self):
        s0 = initial_circular_orbit(550_000.0, inclination_rad=0.0,
                                    raan_rad=0.0, mean_anomaly_rad=0.0)
        s90 = initial_circular_orbit(550_000.0, inclination_rad=0.0,
                                     raan_rad=np.pi/2, mean_anomaly_rad=0.0)
        # RAAN=90deg should rotate position into y-axis
        assert s90.r[1] == pytest.approx(s0.r[0], rel=1e-6)


# ---------------------------------------------------------------------------
# Walker constellation
# ---------------------------------------------------------------------------

class TestWalkerConstellation:
    def test_total_sats(self):
        phasing = make_walker_phasing(6, 20)
        wc = WalkerConstellation(
            altitude_m=550_000.0,
            inclination_rad=np.deg2rad(53.0),
            n_planes=6,
            sats_per_plane=20,
            phasing=phasing,
        )
        assert wc.total_sats == 120

    def test_default_raan_spacing(self):
        phasing = make_walker_phasing(6, 10)
        wc = WalkerConstellation(
            altitude_m=550_000.0,
            inclination_rad=np.deg2rad(53.0),
            n_planes=6,
            sats_per_plane=10,
            phasing=phasing,
        )
        assert wc.raan_spacing_rad == pytest.approx(2 * np.pi / 6)

    def test_get_initial_states_count(self):
        phasing = make_walker_phasing(4, 8)
        wc = WalkerConstellation(
            altitude_m=550_000.0,
            inclination_rad=np.deg2rad(53.0),
            n_planes=4,
            sats_per_plane=8,
            phasing=phasing,
        )
        states = wc.get_initial_states()
        assert len(states) == 32

    def test_all_sats_at_correct_altitude(self):
        phasing = make_walker_phasing(3, 5)
        wc = WalkerConstellation(
            altitude_m=550_000.0,
            inclination_rad=np.deg2rad(53.0),
            n_planes=3,
            sats_per_plane=5,
            phasing=phasing,
        )
        for s in wc.get_initial_states():
            assert s.altitude == pytest.approx(550_000.0, rel=1e-6)

    def test_phasing_shape_mismatch_raises(self):
        bad_phasing = np.zeros((3, 5))
        with pytest.raises(ValueError, match="phasing"):
            WalkerConstellation(
                altitude_m=550_000.0,
                inclination_rad=np.deg2rad(53.0),
                n_planes=4,
                sats_per_plane=8,
                phasing=bad_phasing,
            )

    def test_propagate_all(self):
        phasing = make_walker_phasing(2, 3)
        wc = WalkerConstellation(
            altitude_m=550_000.0,
            inclination_rad=np.deg2rad(53.0),
            n_planes=2,
            sats_per_plane=3,
            phasing=phasing,
        )
        states = wc.get_initial_states()
        propagated = wc.propagate_all(states, dt=30.0)
        assert len(propagated) == 6
        for s in propagated:
            assert s.t == pytest.approx(30.0)


# ---------------------------------------------------------------------------
# Walker phasing
# ---------------------------------------------------------------------------

class TestMakeWalkerPhasing:
    def test_shape(self):
        p = make_walker_phasing(6, 20)
        assert p.shape == (6, 20)

    def test_values_in_range(self):
        p = make_walker_phasing(6, 20, f=1)
        assert np.all(p >= 0)
        assert np.all(p < 2 * np.pi)

    def test_f0_all_same_phase_per_plane(self):
        p = make_walker_phasing(4, 8, f=0)
        # With f=0, all planes have the same phase offsets
        for plane in range(4):
            for sat in range(8):
                expected = 2 * np.pi * sat / 8
                assert p[plane, sat] == pytest.approx(expected, rel=1e-10)

    def test_random_phasing(self):
        p1 = make_walker_phasing(4, 8, random=True, seed=42)
        p2 = make_walker_phasing(4, 8, random=True, seed=99)
        assert not np.allclose(p1, p2)

    def test_deterministic_with_seed(self):
        p1 = make_walker_phasing(4, 8, random=True, seed=42)
        p2 = make_walker_phasing(4, 8, random=True, seed=42)
        np.testing.assert_array_equal(p1, p2)


# ---------------------------------------------------------------------------
# Earth surface sampling
# ---------------------------------------------------------------------------

class TestSampleEarthSurface:
    def test_shape(self):
        pts = sample_earth_surface(n_points=100)
        assert pts.shape == (100, 3)

    def test_points_near_earth_surface(self):
        pts = sample_earth_surface(n_points=500)
        distances = np.linalg.norm(pts, axis=1)
        assert np.all(distances > R_EARTH * 0.95)
        assert np.all(distances < R_EARTH * 1.05)

    def test_deterministic_with_seed(self):
        p1 = sample_earth_surface(100, seed=42)
        p2 = sample_earth_surface(100, seed=42)
        np.testing.assert_array_equal(p1, p2)

    def test_different_seeds_give_different_perturbations(self):
        p1 = sample_earth_surface(100, seed=1)
        p2 = sample_earth_surface(100, seed=2)
        assert not np.allclose(p1, p2)


# ---------------------------------------------------------------------------
# Geometry utilities
# ---------------------------------------------------------------------------

class TestElevationAngle:
    def test_directly_overhead(self):
        ground = np.array([R_EARTH, 0, 0])
        sat = np.array([R_EARTH + 550_000, 0, 0])
        el = elevation_angle(sat, ground)
        assert el == pytest.approx(90.0, abs=0.5)

    def test_horizon(self):
        ground = np.array([R_EARTH, 0, 0])
        # Satellite far out along y-axis should be near 0 deg
        sat = np.array([R_EARTH, R_EARTH + 550_000, 0])
        el = elevation_angle(sat, ground)
        assert el < 50  # not overhead

    def test_below_horizon_is_negative(self):
        ground = np.array([R_EARTH, 0, 0])
        # Satellite behind the Earth
        sat = np.array([-R_EARTH - 550_000, 0, 0])
        el = elevation_angle(sat, ground)
        assert el < 0


class TestRangeKm:
    def test_same_point_is_zero(self):
        r = np.array([R_EARTH, 0, 0])
        assert range_km(r, r) == pytest.approx(0.0)

    def test_known_distance(self):
        a = np.array([0, 0, 0])
        b = np.array([1000, 0, 0])
        assert range_km(a, b) == pytest.approx(1.0)


class TestComputeVisibilityMask:
    def test_overhead_sat_is_visible(self):
        sat = SatState(t=0, r=np.array([R_EARTH + 550_000, 0, 0]), v=np.zeros(3))
        ground = np.array([[R_EARTH, 0, 0]])
        vis = compute_visibility_mask([sat], ground, min_elevation_deg=10.0)
        assert 0 in vis[0]

    def test_behind_earth_not_visible(self):
        sat = SatState(t=0, r=np.array([-R_EARTH - 550_000, 0, 0]), v=np.zeros(3))
        ground = np.array([[R_EARTH, 0, 0]])
        vis = compute_visibility_mask([sat], ground, min_elevation_deg=10.0)
        assert len(vis[0]) == 0


# ---------------------------------------------------------------------------
# Typical LEO period
# ---------------------------------------------------------------------------

class TestTypicalLeoPeriod:
    def test_iss_like_orbit(self):
        period = typical_leo_period(420_000.0)  # ~420 km ISS-like
        # ISS orbital period is ~92 minutes = ~5520 seconds
        assert 5000 < period < 6000

    def test_higher_altitude_longer_period(self):
        p_low = typical_leo_period(400_000.0)
        p_high = typical_leo_period(800_000.0)
        assert p_high > p_low
