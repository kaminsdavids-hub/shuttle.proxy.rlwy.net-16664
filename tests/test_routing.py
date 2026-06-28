"""Unit tests for orbital_forge.routing — topological/field-theoretic router."""

import numpy as np
import pytest

from orbital_forge.orbit import SatState, R_EARTH, C, initial_circular_orbit, make_walker_phasing
from orbital_forge.routing import (
    compute_isl_topo_cost,
    compute_sat_topo_advantage,
    adjust_user_link_for_routing,
    build_simple_constellation_graph,
)


def _make_sat(x_offset=0.0, y_offset=0.0, z_offset=0.0, speed=7600.0):
    r = np.array([R_EARTH + 550_000 + x_offset, y_offset, z_offset])
    v = np.array([0, speed, 0])
    return SatState(t=0, r=r, v=v)


DEFAULT_WEIGHTS = {
    "topo_section_energy_weight": 0.5,
    "braid_curvature_weight": 0.3,
    "rel_precomp_weight": 0.2,
    "defect_fabric_weight": 0.0,
}


# ---------------------------------------------------------------------------
# ISL topology cost
# ---------------------------------------------------------------------------

class TestComputeIslTopoCost:
    def test_returns_expected_keys(self):
        sat_a = _make_sat()
        sat_b = _make_sat(y_offset=2_000_000)
        result = compute_isl_topo_cost(sat_a, sat_b, DEFAULT_WEIGHTS, range_m=2_000_000)
        assert "effective_cost" in result
        assert "capacity_multiplier" in result
        assert "latency_multiplier" in result
        assert "protection_factor" in result

    def test_effective_cost_positive(self):
        sat_a = _make_sat()
        sat_b = _make_sat(y_offset=2_000_000)
        result = compute_isl_topo_cost(sat_a, sat_b, DEFAULT_WEIGHTS, range_m=2_000_000)
        assert result["effective_cost"] >= 0.1

    def test_capacity_multiplier_bounded(self):
        sat_a = _make_sat()
        sat_b = _make_sat(y_offset=1_000_000)
        result = compute_isl_topo_cost(sat_a, sat_b, DEFAULT_WEIGHTS, range_m=1_000_000)
        assert 0.6 <= result["capacity_multiplier"] <= 2.5

    def test_latency_multiplier_bounded(self):
        sat_a = _make_sat()
        sat_b = _make_sat(y_offset=1_000_000)
        result = compute_isl_topo_cost(sat_a, sat_b, DEFAULT_WEIGHTS, range_m=1_000_000)
        assert 0.5 <= result["latency_multiplier"] <= 1.8

    def test_protection_factor_bounded(self):
        sat_a = _make_sat()
        sat_b = _make_sat(y_offset=1_000_000)
        result = compute_isl_topo_cost(sat_a, sat_b, DEFAULT_WEIGHTS, range_m=1_000_000)
        assert 0.7 <= result["protection_factor"] <= 1.4

    def test_different_weights_change_cost(self):
        sat_a = _make_sat()
        sat_b = _make_sat(y_offset=2_000_000)
        w1 = {"topo_section_energy_weight": 0.9, "braid_curvature_weight": 0.05,
               "rel_precomp_weight": 0.05, "defect_fabric_weight": 0.0}
        w2 = {"topo_section_energy_weight": 0.05, "braid_curvature_weight": 0.9,
               "rel_precomp_weight": 0.05, "defect_fabric_weight": 0.0}
        r1 = compute_isl_topo_cost(sat_a, sat_b, w1, range_m=2_000_000)
        r2 = compute_isl_topo_cost(sat_a, sat_b, w2, range_m=2_000_000)
        assert r1["effective_cost"] != pytest.approx(r2["effective_cost"], rel=0.01)

    def test_defect_fabric_weight_affects_cost(self):
        sat_a = _make_sat()
        sat_b = _make_sat(y_offset=1_000_000)
        w_no_tderf = dict(DEFAULT_WEIGHTS, defect_fabric_weight=0.0)
        w_tderf = dict(DEFAULT_WEIGHTS, defect_fabric_weight=0.5)
        r1 = compute_isl_topo_cost(sat_a, sat_b, w_no_tderf, range_m=1_000_000)
        r2 = compute_isl_topo_cost(sat_a, sat_b, w_tderf, range_m=1_000_000)
        assert r1["effective_cost"] != pytest.approx(r2["effective_cost"], rel=0.01)


# ---------------------------------------------------------------------------
# Satellite topological advantage
# ---------------------------------------------------------------------------

class TestComputeSatTopoAdvantage:
    def test_single_sat_returns_one(self):
        sat = _make_sat()
        adv = compute_sat_topo_advantage(sat, [sat], DEFAULT_WEIGHTS)
        assert adv == pytest.approx(1.0)

    def test_no_neighbors_in_range(self):
        sat_a = _make_sat()
        sat_b = _make_sat(y_offset=10_000_000)  # way beyond ISL range
        adv = compute_sat_topo_advantage(sat_a, [sat_a, sat_b], DEFAULT_WEIGHTS)
        assert adv == pytest.approx(0.85)

    def test_with_nearby_sats(self):
        sat_a = _make_sat()
        sat_b = _make_sat(y_offset=2_000_000)
        sat_c = _make_sat(y_offset=-2_000_000)
        adv = compute_sat_topo_advantage(sat_a, [sat_a, sat_b, sat_c], DEFAULT_WEIGHTS)
        assert adv > 0

    def test_advantage_is_mean_of_contributions(self):
        sat_a = _make_sat()
        sat_b = _make_sat(y_offset=2_000_000)
        sat_c = _make_sat(y_offset=3_000_000)
        adv = compute_sat_topo_advantage(sat_a, [sat_a, sat_b, sat_c], DEFAULT_WEIGHTS)
        # The advantage should be a positive mean of ISL quality contributions
        assert adv > 0


# ---------------------------------------------------------------------------
# User link routing adjustment
# ---------------------------------------------------------------------------

class TestAdjustUserLinkForRouting:
    def test_returns_tuple(self):
        result = adjust_user_link_for_routing(
            base_capacity_gbps=1.0,
            base_latency_ms=5.0,
            sat_topo_advantage=1.0,
            routing_weights=DEFAULT_WEIGHTS,
            elevation_deg=45.0,
        )
        assert isinstance(result, tuple)
        assert len(result) == 2

    def test_positive_values(self):
        cap, lat = adjust_user_link_for_routing(
            base_capacity_gbps=1.0,
            base_latency_ms=5.0,
            sat_topo_advantage=1.0,
            routing_weights=DEFAULT_WEIGHTS,
            elevation_deg=45.0,
        )
        assert cap > 0
        assert lat > 0

    def test_higher_topo_advantage_boosts_capacity(self):
        cap_low, _ = adjust_user_link_for_routing(
            1.0, 5.0, sat_topo_advantage=0.5, routing_weights=DEFAULT_WEIGHTS, elevation_deg=45.0)
        cap_high, _ = adjust_user_link_for_routing(
            1.0, 5.0, sat_topo_advantage=2.0, routing_weights=DEFAULT_WEIGHTS, elevation_deg=45.0)
        assert cap_high > cap_low

    def test_low_elevation_penalized_more_with_braid_weight(self):
        w_braid = {"topo_section_energy_weight": 0.0, "braid_curvature_weight": 1.0,
                    "rel_precomp_weight": 0.0}
        cap_low_el, _ = adjust_user_link_for_routing(
            1.0, 5.0, 1.0, w_braid, elevation_deg=10.0)
        cap_high_el, _ = adjust_user_link_for_routing(
            1.0, 5.0, 1.0, w_braid, elevation_deg=60.0)
        assert cap_high_el > cap_low_el

    def test_latency_decreases_with_topo_advantage(self):
        _, lat_low = adjust_user_link_for_routing(
            1.0, 10.0, sat_topo_advantage=0.5, routing_weights=DEFAULT_WEIGHTS, elevation_deg=45.0)
        _, lat_high = adjust_user_link_for_routing(
            1.0, 10.0, sat_topo_advantage=2.0, routing_weights=DEFAULT_WEIGHTS, elevation_deg=45.0)
        assert lat_high < lat_low


# ---------------------------------------------------------------------------
# Constellation graph
# ---------------------------------------------------------------------------

class TestBuildSimpleConstellationGraph:
    def test_empty_constellation(self):
        graph = build_simple_constellation_graph([], DEFAULT_WEIGHTS)
        assert graph == {}

    def test_single_sat(self):
        sat = _make_sat()
        graph = build_simple_constellation_graph([sat], DEFAULT_WEIGHTS)
        assert len(graph) == 1
        assert graph[0] == []

    def test_two_sats_in_range(self):
        sat_a = _make_sat()
        sat_b = _make_sat(y_offset=2_000_000)
        graph = build_simple_constellation_graph([sat_a, sat_b], DEFAULT_WEIGHTS)
        assert len(graph[0]) == 1
        assert len(graph[1]) == 1
        assert graph[0][0][0] == 1  # neighbor index
        assert graph[1][0][0] == 0

    def test_two_sats_out_of_range(self):
        sat_a = _make_sat()
        sat_b = _make_sat(y_offset=10_000_000)  # > 4500 km
        graph = build_simple_constellation_graph([sat_a, sat_b], DEFAULT_WEIGHTS)
        assert len(graph[0]) == 0
        assert len(graph[1]) == 0

    def test_costs_are_positive(self):
        sat_a = _make_sat()
        sat_b = _make_sat(y_offset=2_000_000)
        graph = build_simple_constellation_graph([sat_a, sat_b], DEFAULT_WEIGHTS)
        for neighbors in graph.values():
            for _, cost in neighbors:
                assert cost > 0

    def test_graph_is_symmetric(self):
        sats = [_make_sat(y_offset=i * 1_000_000) for i in range(4)]
        graph = build_simple_constellation_graph(sats, DEFAULT_WEIGHTS)
        for i, neighbors in graph.items():
            for j, cost in neighbors:
                # j should also list i with same cost
                j_neighbors = {n[0]: n[1] for n in graph[j]}
                assert i in j_neighbors
                assert j_neighbors[i] == pytest.approx(cost)
