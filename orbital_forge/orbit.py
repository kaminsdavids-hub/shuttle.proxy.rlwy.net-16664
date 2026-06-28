"""
Orbital mechanics core for OrbitalForge.

Provides:
- ECI state vector representation
- Simple but high-enough-fidelity propagator (two-body + J2 + optional drag)
- Walker Delta constellation generator with explicit phasing parameters
  (this is where "near exact positions" live)
- Quasi-uniform Earth surface sampling for demand cells
- Visibility and range calculations

The propagator is deliberately pure-numpy so it runs fast on both laptop and DGX
(aarch64 + CUDA later via cupy if needed). It is accurate enough for multi-day
station-keeping studies and for computing differential geometry effects that the
topological routers care about.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple, Optional, List, Dict, Any
import numpy as np

# Constants (SI)
MU_EARTH = 3.986004418e14      # m^3/s^2
R_EARTH = 6378137.0            # m (WGS84 mean radius approx)
J2 = 1.08262668e-3
OMEGA_EARTH = 7.2921159e-5     # rad/s (Earth rotation rate)
C = 299792458.0


@dataclass
class SatState:
    """Single satellite ECI state at a given time."""
    t: float          # seconds since epoch
    r: np.ndarray     # position (m) shape (3,)
    v: np.ndarray     # velocity (m/s) shape (3,)

    @property
    def speed(self) -> float:
        return float(np.linalg.norm(self.v))

    @property
    def altitude(self) -> float:
        return float(np.linalg.norm(self.r) - R_EARTH)


def two_body_accel(r: np.ndarray) -> np.ndarray:
    """Two-body gravitational acceleration (m/s^2)."""
    r_norm = np.linalg.norm(r)
    return -MU_EARTH * r / (r_norm**3 + 1e-30)


def j2_accel(r: np.ndarray) -> np.ndarray:
    """J2 perturbation acceleration (m/s^2)."""
    r_norm = np.linalg.norm(r)
    z = r[2]
    factor = 1.5 * J2 * MU_EARTH * R_EARTH**2 / (r_norm**5)
    ax = factor * r[0] * (5 * (z**2 / r_norm**2) - 1)
    ay = factor * r[1] * (5 * (z**2 / r_norm**2) - 1)
    az = factor * z * (5 * (z**2 / r_norm**2) - 3)
    return np.array([ax, ay, az])


def drag_accel(r: np.ndarray, v: np.ndarray, cd_a_m2: float = 0.01, rho_kgm3: float = 2e-12) -> np.ndarray:
    """Very simple cannonball drag (high altitude LEO)."""
    v_rel = v - np.array([0.0, 0.0, 0.0])  # ignore co-rotating atmosphere for first order
    v2 = np.dot(v_rel, v_rel)
    if v2 < 1e-6:
        return np.zeros(3)
    drag_dir = -v_rel / np.sqrt(v2)
    accel = 0.5 * rho_kgm3 * cd_a_m2 * v2 * drag_dir   # per unit mass
    return accel


def propagate(state: SatState, dt: float, include_j2: bool = True, include_drag: bool = False,
              cd_a_m2: float = 0.01, rho_kgm3: float = 2e-12) -> SatState:
    """Simple RK4 propagation for one step."""
    def accel(r, v):
        a = two_body_accel(r)
        if include_j2:
            a = a + j2_accel(r)
        if include_drag:
            a = a + drag_accel(r, v, cd_a_m2, rho_kgm3)
        return a

    r, v = state.r.copy(), state.v.copy()
    h = dt

    # RK4
    k1v = accel(r, v)
    k1r = v

    k2v = accel(r + 0.5*h*k1r, v + 0.5*h*k1v)
    k2r = v + 0.5*h*k1v

    k3v = accel(r + 0.5*h*k2r, v + 0.5*h*k2v)
    k3r = v + 0.5*h*k2v

    k4v = accel(r + h*k3r, v + h*k3v)
    k4r = v + h*k3v

    r_new = r + (h/6.0)*(k1r + 2*k2r + 2*k3r + k4r)
    v_new = v + (h/6.0)*(k1v + 2*k2v + 2*k3v + k4v)

    return SatState(t=state.t + dt, r=r_new, v=v_new)


def initial_circular_orbit(altitude_m: float, inclination_rad: float, raan_rad: float,
                           mean_anomaly_rad: float, t0: float = 0.0) -> SatState:
    """Create a state for a circular orbit in the given plane."""
    a = R_EARTH + altitude_m
    n = np.sqrt(MU_EARTH / a**3)  # mean motion

    # Position in orbital plane
    x_orb = a * np.cos(mean_anomaly_rad)
    y_orb = a * np.sin(mean_anomaly_rad)
    z_orb = 0.0

    # Velocity in orbital plane (perpendicular)
    vx_orb = -a * n * np.sin(mean_anomaly_rad)
    vy_orb =  a * n * np.cos(mean_anomaly_rad)
    vz_orb = 0.0

    # Rotate to ECI by inclination around x, then RAAN around z
    # First rotate inclination (around x-axis)
    cos_i, sin_i = np.cos(inclination_rad), np.sin(inclination_rad)
    x = x_orb
    y = y_orb * cos_i - z_orb * sin_i
    z = y_orb * sin_i + z_orb * cos_i

    vx = vx_orb
    vy = vy_orb * cos_i - vz_orb * sin_i
    vz = vy_orb * sin_i + vz_orb * cos_i

    # Then RAAN rotation around z
    cos_o, sin_o = np.cos(raan_rad), np.sin(raan_rad)
    r = np.array([
        x * cos_o - y * sin_o,
        x * sin_o + y * cos_o,
        z
    ])
    v = np.array([
        vx * cos_o - vy * sin_o,
        vx * sin_o + vy * cos_o,
        vz
    ])

    return SatState(t=t0, r=r, v=v)


@dataclass
class WalkerConstellation:
    """A Walker Delta constellation with explicit phasing control."""
    altitude_m: float
    inclination_rad: float
    n_planes: int
    sats_per_plane: int
    # Relative phasing: array of shape (n_planes, sats_per_plane) in radians [0, 2pi)
    phasing: np.ndarray
    raan_spacing_rad: Optional[float] = None   # if None, evenly spaced

    def __post_init__(self):
        if self.raan_spacing_rad is None:
            self.raan_spacing_rad = 2 * np.pi / self.n_planes
        if self.phasing.shape != (self.n_planes, self.sats_per_plane):
            raise ValueError("phasing must be (n_planes, sats_per_plane)")

    @property
    def total_sats(self) -> int:
        return self.n_planes * self.sats_per_plane

    def get_initial_states(self, t0: float = 0.0) -> List[SatState]:
        states: List[SatState] = []
        for p in range(self.n_planes):
            raan = p * self.raan_spacing_rad
            for s in range(self.sats_per_plane):
                ma = self.phasing[p, s]
                st = initial_circular_orbit(
                    self.altitude_m, self.inclination_rad, raan, ma, t0=t0
                )
                states.append(st)
        return states

    def propagate_all(self, states: List[SatState], dt: float,
                      include_j2: bool = True, include_drag: bool = False) -> List[SatState]:
        return [
            propagate(s, dt, include_j2=include_j2, include_drag=include_drag)
            for s in states
        ]


def make_walker_phasing(n_planes: int, sats_per_plane: int, f: int = 1,
                        random: bool = False, seed: Optional[int] = None) -> np.ndarray:
    """
    Classic Walker Delta relative phasing.

    f is the phasing parameter (0 <= f < sats_per_plane).
    The 'random' option is useful for the optimizer to explore non-standard lattices.
    """
    rng = np.random.default_rng(seed) if random else None
    phasing = np.zeros((n_planes, sats_per_plane))
    for p in range(n_planes):
        for s in range(sats_per_plane):
            if random and rng is not None:
                phasing[p, s] = rng.uniform(0, 2*np.pi)
            else:
                # Standard Walker pattern
                phasing[p, s] = 2 * np.pi * ((p * f + s) % sats_per_plane) / sats_per_plane
    return phasing


def sample_earth_surface(n_points: int = 2000, seed: int = 42) -> np.ndarray:
    """
    Quasi-uniform sampling of the Earth's surface (unit sphere, then scaled).
    Returns array of shape (n_points, 3) in ECI (approximately ECEF at t=0).
    Uses Fibonacci lattice for good uniformity.
    """
    rng = np.random.default_rng(seed)
    indices = np.arange(0, n_points, dtype=float) + 0.5
    phi = np.arccos(1 - 2 * indices / n_points)          # latitude-ish
    theta = np.pi * (1 + 5**0.5) * indices               # golden angle

    x = np.cos(theta) * np.sin(phi)
    y = np.sin(theta) * np.sin(phi)
    z = np.cos(phi)
    points = np.stack([x, y, z], axis=1) * R_EARTH
    # Small random perturbation to avoid perfect regularity if desired
    points += rng.normal(0, R_EARTH * 0.002, points.shape)
    return points


def elevation_angle(sat_r: np.ndarray, ground_r: np.ndarray) -> float:
    """Elevation angle (degrees) of satellite as seen from ground point."""
    los = sat_r - ground_r
    los_unit = los / (np.linalg.norm(los) + 1e-30)
    zenith = ground_r / (np.linalg.norm(ground_r) + 1e-30)
    elev = 90.0 - np.rad2deg(np.arccos(np.clip(np.dot(los_unit, zenith), -1.0, 1.0)))
    return float(elev)


def range_km(sat_r: np.ndarray, ground_r: np.ndarray) -> float:
    return float(np.linalg.norm(sat_r - ground_r) / 1000.0)


def compute_visibility_mask(constellation_states: List[SatState],
                            ground_points: np.ndarray,
                            min_elevation_deg: float = 10.0) -> np.ndarray:
    """
    For each ground point, return the list of satellite indices visible above min_elevation.
    Returns a list of lists (length = n_ground_points).
    """
    n_ground = ground_points.shape[0]
    visible: List[List[int]] = [[] for _ in range(n_ground)]
    for i_sat, st in enumerate(constellation_states):
        for i_g in range(n_ground):
            el = elevation_angle(st.r, ground_points[i_g])
            if el >= min_elevation_deg:
                visible[i_g].append(i_sat)
    return visible


def typical_leo_period(altitude_m: float) -> float:
    a = R_EARTH + altitude_m
    return 2 * np.pi * np.sqrt(a**3 / MU_EARTH)
