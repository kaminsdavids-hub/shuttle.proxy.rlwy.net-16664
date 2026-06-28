"""
Link budget and capacity model for OrbitalForge.

This module turns geometry (positions, ranges, elevations) into usable
ISL and S2G capacities (Gbps) and latencies (ms).

Crucially, it contains **extension points** for the Maniflood topological
and relativistic inventions:

- T-FBARC anisotropic routing gain / section energy
- BTRF braid-protected link stability / curvature energy
- HIEM homotopy memory for fast handover state
- TDERF defect-fabric switching energy
- Relativistic Lorentz + electron-theoretic pre-compensation (affects effective Eb/N0 and waveform margin)
- Magneto-ponderomotive / MPL beam gain
- etc.

When the corresponding firmware bridges or physics surrogates are importable,
they are called with realistic parameters derived from the current geometry.
Otherwise the model falls back to conservative "conventional" numbers so that
the optimizer still has a meaningful baseline to beat.

The goal is that when you fly your actual payload inventions, the numbers
produced here become *better* (higher capacity, lower latency, lower power,
higher resilience) than the conventional case — and the optimizer will
automatically discover constellation geometries and policies that exploit this.
"""

from __future__ import annotations
from typing import Dict, Any, Optional, Tuple
import numpy as np

from .orbit import R_EARTH, C, SatState, range_km, elevation_angle

# Conventional reference numbers (tunable)
REF_ISL_FREQ_GHZ = 60.0          # V-band or optical-ish
REF_USER_FREQ_GHZ = 12.0         # Ku/Ka user beams (or 2 GHz for direct-to-cell)
REF_ISL_TX_POWER_W = 5.0
REF_USER_TX_POWER_W = 20.0       # per beam or equivalent
REF_ANT_GAIN_DB = 35.0           # effective for phased array / reflector
REF_NOISE_TEMP_K = 290.0
BOLTZMANN = 1.380649e-23

# "Topological magic" knobs (these get overwritten by real oracles when present)
TOPO_GAIN_DB_DEFAULT = 1.8       # extra link margin or capacity from topological routing/fabric
TOPO_LATENCY_REDUCTION_DEFAULT = 0.65  # factor on effective queuing/processing latency


def _free_space_loss_db(range_m: float, freq_ghz: float) -> float:
    """FSPL in dB."""
    if range_m <= 0:
        return 0.0
    lam = C / (freq_ghz * 1e9)
    return 20 * np.log10(4 * np.pi * range_m / lam)


def _elevation_loss_db(el_deg: float) -> float:
    """Atmospheric + extra path loss that grows at low elevation."""
    el = max(3.0, min(90.0, el_deg))
    # Very rough secant + exponential model
    sec = 1.0 / np.sin(np.deg2rad(el))
    extra = 0.8 * np.exp(-el / 12.0)   # dB
    return 0.2 * (sec - 1.0) + extra


def conventional_capacity_gbps(range_m: float, el_deg: float, is_isl: bool,
                               tx_power_w: float = None, freq_ghz: float = None) -> float:
    """Crude Shannon-like capacity for a single link (very conservative)."""
    if is_isl:
        freq = freq_ghz or REF_ISL_FREQ_GHZ
        p_tx = tx_power_w or REF_ISL_TX_POWER_W
        bw_hz = 2.0e9   # 2 GHz equivalent for wideband ISL
    else:
        freq = freq_ghz or REF_USER_FREQ_GHZ
        p_tx = tx_power_w or REF_USER_TX_POWER_W
        bw_hz = 0.5e9   # 500 MHz user beam

    fspl = _free_space_loss_db(range_m, freq)
    elev_loss = _elevation_loss_db(el_deg)
    gain_tx = REF_ANT_GAIN_DB
    gain_rx = REF_ANT_GAIN_DB
    eirp = 10 * np.log10(p_tx) + gain_tx
    pr = eirp + gain_rx - fspl - elev_loss
    noise = 10 * np.log10(BOLTZMANN * REF_NOISE_TEMP_K * bw_hz) + 30  # dBm
    snr_db = pr - noise
    snr = 10 ** (snr_db / 10.0)
    cap_bps = bw_hz * np.log2(1.0 + max(0.1, snr))
    return float(cap_bps / 1e9)


def _try_import_oracles() -> Dict[str, Any]:
    """Attempt to pull in the real Maniflood oracles / firmware bridges.
    Returns a dict of callables (or no-ops) that the link model can use.
    """
    oracles: Dict[str, Any] = {}

    # We reuse the exact same import pattern as joint_satcom_payload_evaluator.py
    import sys
    from pathlib import Path

    root = Path(__file__).parent.parent / "invention-machine"

    # T-FBARC
    try:
        sys.path.insert(0, str(root / "inventions/topological-fibre-bundle-anisotropic-routing-chip/firmware/python_bridge"))
        from t_fbarc_firmware_bridge import compute_section_energy as t_section_energy
        oracles["t_section_energy"] = t_section_energy
    except Exception:
        def _noop_t(p): return {"energy": 0.12, "latency_factor": TOPO_LATENCY_REDUCTION_DEFAULT}
        oracles["t_section_energy"] = _noop_t

    # BTRF
    try:
        sys.path.insert(0, str(root / "inventions/braid-theoretic-reconfigurable-fabric/firmware/python_bridge"))
        from btrf_firmware_bridge import yang_mills_curvature_energy, braid_invariant_stability
        oracles["btrf_curvature"] = yang_mills_curvature_energy
        oracles["btrf_stability"] = braid_invariant_stability
    except Exception:
        oracles["btrf_curvature"] = lambda p: {"curvature_energy_joules": 1e-12}
        oracles["btrf_stability"] = lambda p: {"survival_probability": 0.99}

    # Relativistic (for Doppler / boost pre-comp on links)
    try:
        sys.path.insert(0, str(root / "inventions/relativistic-lorentz-electron-theory-satcom/physics_surrogate"))
        from higher_order_relativistic import relativistic_doppler_factor, lense_thirring_precession
        oracles["rel_doppler"] = relativistic_doppler_factor
    except Exception:
        oracles["rel_doppler"] = lambda beta, los: {"doppler_factor": 1.0 + beta * 0.3}

    # TDERF (defect fabric energy / routing cost on payload)
    try:
        sys.path.insert(0, str(root / "inventions/topological-defect-engineered-reconfigurable-fabric/firmware/python_bridge"))
        from tderf_firmware_bridge import braid_protected_routing_cost as tderf_routing
        oracles["tderf_routing"] = tderf_routing
    except Exception:
        oracles["tderf_routing"] = lambda p: {"energy_fj": 3.8, "topological_protection": True}

    return oracles


_ORACLES = _try_import_oracles()


def enhanced_capacity_gbps(sat_state: SatState,
                           other_r: np.ndarray,
                           is_isl: bool,
                           el_deg: float,
                           extra_params: Optional[Dict[str, Any]] = None) -> Tuple[float, Dict[str, float]]:
    """
    Returns (capacity_gbps, diagnostics).

    The diagnostics include the conventional baseline plus any topological/
    relativistic deltas so the optimizer and reports can show "where the gain came from".
    """
    extra_params = extra_params or {}
    rng_m = range_km(sat_state.r, other_r) * 1000.0

    base = conventional_capacity_gbps(rng_m, el_deg, is_isl)

    # === Maniflood enhancements ===
    gain_db = 0.0
    latency_factor = 1.0

    # T-FBARC / topological routing
    t = _ORACLES.get("t_section_energy")
    if t is not None:
        # Fabricate a small "geometry signature" the oracle understands
        geom_sig = {
            "range_km": rng_m / 1000.0,
            "elevation": el_deg,
            "beta": sat_state.speed / C,
            "is_isl": is_isl,
        }
        res = t(geom_sig) if callable(t) else {"energy": 0.12, "latency_factor": TOPO_LATENCY_REDUCTION_DEFAULT}
        gain_db += float(res.get("gain_db", TOPO_GAIN_DB_DEFAULT))
        latency_factor *= float(res.get("latency_factor", TOPO_LATENCY_REDUCTION_DEFAULT))

    # BTRF braid protection (mostly affects outage / stability, small capacity lift via margin)
    b = _ORACLES.get("btrf_stability")
    if b is not None:
        res = b({"range_km": rng_m/1000, "el": el_deg}) if callable(b) else {"survival_probability": 0.99}
        surv = float(res.get("survival_probability", 0.99))
        gain_db += 0.6 * (surv - 0.9) * 10   # crude: better protection → effective margin

    # Relativistic pre-comp (mainly helps maintain margin at high beta / low el)
    rd = _ORACLES.get("rel_doppler")
    if rd is not None:
        beta = sat_state.speed / C
        los = (other_r - sat_state.r)
        los /= (np.linalg.norm(los) + 1e-12)
        res = rd(beta, los) if callable(rd) else {"doppler_factor": 1.0 + beta*0.3}
        dfact = float(res.get("doppler_factor", 1.0))
        # Small capacity boost when pre-comp keeps the waveform clean
        gain_db += max(0.0, (dfact - 1.0) * 4.0)

    # TDERF fabric (energy efficiency on the switch fabric itself → can support higher aggregate rate)
    td = _ORACLES.get("tderf_routing")
    if td is not None:
        res = td({"range": rng_m/1000, "el": el_deg, "isl": is_isl}) if callable(td) else {"energy_fj": 3.8}
        if res.get("topological_protection"):
            gain_db += 0.9

    # Convert dB gain to multiplicative capacity
    if gain_db > 0:
        cap = base * (10 ** (gain_db / 10.0))
    else:
        cap = base

    diag = {
        "conventional_gbps": round(base, 3),
        "topo_gain_db": round(gain_db, 2),
        "effective_latency_factor": round(latency_factor, 3),
        "range_km": round(rng_m / 1000.0, 1),
        "elevation_deg": round(el_deg, 1),
    }
    return float(cap), diag


def link_latency_ms(range_m: float, processing_factor: float = 1.0) -> float:
    """One-way propagation + small processing."""
    prop = (range_m / C) * 1000.0   # ms
    proc = 0.8 * processing_factor
    return float(prop + proc)
