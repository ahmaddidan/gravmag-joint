"""
Analytical 2D and 2.5D Total Magnetic Intensity (TMI) forward modeling for
rectangular prisms via Poisson's relation and the closed-form gravity-gradient
tensor (Blakely, 1995; Nagy et al., 2000; Kravchinsky et al., 2019).

Includes the full 2.5D finite-strike tensor (T_xx, T_yy, T_zz, T_xz) with
out-of-plane strike magnetization M_y, satisfying Laplace's equation
T_xx + T_yy + T_zz = 0 outside the source, and optional remanent magnetization.

Units:
  - Coordinates: meters (z positive downward; obs_z < z_cell_top)
  - Model Delta_chi: SI susceptibility contrast (dimensionless)
  - Output TMI anomaly Delta_T: nT
"""
import numpy as np

from ..constants import UMBUL_NITI_IGRF, GeomagneticField
from ..mesh import Mesh2D
from .gravity import _validate_obs


def unit_vector_profile_frame(
    inclination_deg: float,
    declination_deg: float,
    profile_azimuth_deg: float,
) -> np.ndarray:
    """
    Project a geomagnetic/magnetization direction (I, D) into the right-handed profile frame:
      x_hat = along profile (azimuth alpha clockwise from North)
      y_hat = perpendicular to profile (right-handed: x_hat x y_hat = z_hat_down)
      z_hat = vertically downward

    Returns
    -------
    u : np.ndarray, shape (3,) -> [u_x, u_y, u_z]
    """
    inc = np.deg2rad(inclination_deg)
    d_ang = np.deg2rad(profile_azimuth_deg - declination_deg)
    ux = np.cos(inc) * np.cos(d_ang)
    uy = -np.cos(inc) * np.sin(d_ang)
    uz = np.sin(inc)
    return np.array([ux, uy, uz], dtype=np.float64)


def magnetic_tensor_2d(
    mesh: Mesh2D,
    obs_x: np.ndarray,
    obs_z: np.ndarray,
):
    """
    2D (infinite strike Y -> inf) dimensionless gravity-gradient tensor components:
      T_ab = d^2/(dx_o,a dx_o,b) integral_{-inf}^{inf} dy' integral dx' dz' (1/R)
    Returns (T_xx, T_yy, T_zz, T_xz), each shape (n_obs, n_cells), with T_yy = 0.
    """
    x1, x2, z1, z2 = mesh.cell_bounds()
    ox, oz = _validate_obs(obs_x, obs_z, z1)

    xi1 = x1[None, :] - ox
    xi2 = x2[None, :] - ox
    zeta1 = z1[None, :] - oz
    zeta2 = z2[None, :] - oz

    def _corner_zz(xi, zeta):
        return -2.0 * np.arctan2(xi, zeta)

    def _corner_xz(xi, zeta):
        return -2.0 * np.log(np.maximum(np.hypot(xi, zeta), 1e-12))

    T_zz = (
        _corner_zz(xi2, zeta2)
        - _corner_zz(xi1, zeta2)
        - _corner_zz(xi2, zeta1)
        + _corner_zz(xi1, zeta1)
    )
    T_xz = (
        _corner_xz(xi2, zeta2)
        - _corner_xz(xi1, zeta2)
        - _corner_xz(xi2, zeta1)
        + _corner_xz(xi1, zeta1)
    )
    T_yy = np.zeros_like(T_zz)
    T_xx = -T_zz
    return T_xx, T_yy, T_zz, T_xz


def magnetic_tensor_25d(
    mesh: Mesh2D,
    obs_x: np.ndarray,
    obs_z: np.ndarray,
    half_strike_y: float,
):
    """
    2.5D (finite symmetric half-strike y in [-Y, +Y]) gravity-gradient tensor components:
      (T_xx, T_yy, T_zz, T_xz)
    At y_obs = 0: T_xy = T_yz = 0 by symmetry, while T_yy != 0 and T_xx + T_yy + T_zz = 0.
    """
    if np.isinf(half_strike_y):
        return magnetic_tensor_2d(mesh, obs_x, obs_z)
    if not np.isfinite(half_strike_y) or half_strike_y <= 0:
        raise ValueError("half_strike_y must be positive.")

    Y = float(half_strike_y)
    x1, x2, z1, z2 = mesh.cell_bounds()
    ox, oz = _validate_obs(obs_x, obs_z, z1)

    xi1 = x1[None, :] - ox
    xi2 = x2[None, :] - ox
    zeta1 = z1[None, :] - oz
    zeta2 = z2[None, :] - oz

    def _c_zz(xi, zeta):
        R = np.sqrt(xi * xi + Y * Y + zeta * zeta)
        return -2.0 * np.arctan2(xi * Y, zeta * R)

    def _c_yy(xi, zeta):
        R = np.sqrt(xi * xi + Y * Y + zeta * zeta)
        return -2.0 * np.arctan2(xi * zeta, Y * R)

    def _c_xz(xi, zeta):
        rho = np.maximum(np.hypot(xi, zeta), 1e-12)
        return 2.0 * np.arcsinh(Y / rho)

    T_zz = _c_zz(xi2, zeta2) - _c_zz(xi1, zeta2) - _c_zz(xi2, zeta1) + _c_zz(xi1, zeta1)
    T_yy = _c_yy(xi2, zeta2) - _c_yy(xi1, zeta2) - _c_yy(xi2, zeta1) + _c_yy(xi1, zeta1)
    T_xx = -(T_yy + T_zz)  # Exact Laplace equation outside source, branch-cut free!
    T_xz = _c_xz(xi2, zeta2) - _c_xz(xi1, zeta2) - _c_xz(xi2, zeta1) + _c_xz(xi1, zeta1)
    return T_xx, T_yy, T_zz, T_xz


def magnetic_kernel_2d(
    mesh: Mesh2D,
    obs_x: np.ndarray,
    obs_z: np.ndarray,
    field: GeomagneticField = UMBUL_NITI_IGRF,
    profile_azimuth_deg: float = 0.0,
    mag_inclination_deg: float = None,
    mag_declination_deg: float = None,
) -> np.ndarray:
    """
    Build exact 2D analytical TMI sensitivity matrix A_m of shape (n_obs, n_cells).

    Parameters
    ----------
    mesh : Mesh2D
    obs_x, obs_z : array-like, shape (n_obs,)
    field : GeomagneticField
        Ambient field (B0_nT, inclination_deg, declination_deg).
    profile_azimuth_deg : float
        Profile azimuth clockwise from North (degrees).
    mag_inclination_deg, mag_declination_deg : float, optional
        Magnetization direction if different from induced field (remanence testing).

    Returns
    -------
    A_m : np.ndarray, shape (n_obs, n_cells)
        Forward operator such that delta_T_nT = A_m @ delta_chi_SI.
    """
    f = unit_vector_profile_frame(field.inclination_deg, field.declination_deg, profile_azimuth_deg)
    m_inc = field.inclination_deg if mag_inclination_deg is None else mag_inclination_deg
    m_dec = field.declination_deg if mag_declination_deg is None else mag_declination_deg
    m = unit_vector_profile_frame(m_inc, m_dec, profile_azimuth_deg)

    T_xx, _, T_zz, T_xz = magnetic_tensor_2d(mesh, obs_x, obs_z)
    prefactor = field.B0_nT / (4.0 * np.pi)
    return prefactor * (
        (f[0] * m[0]) * T_xx
        + (f[2] * m[2]) * T_zz
        + (f[0] * m[2] + f[2] * m[0]) * T_xz
    )


def magnetic_kernel_25d(
    mesh: Mesh2D,
    obs_x: np.ndarray,
    obs_z: np.ndarray,
    half_strike_y: float,
    field: GeomagneticField = UMBUL_NITI_IGRF,
    profile_azimuth_deg: float = 0.0,
    mag_inclination_deg: float = None,
    mag_declination_deg: float = None,
) -> np.ndarray:
    """
    Build exact 2.5D analytical TMI sensitivity matrix A_m INCLUDING cross-profile M_y!
    """
    if np.isinf(half_strike_y):
        return magnetic_kernel_2d(
            mesh, obs_x, obs_z, field, profile_azimuth_deg, mag_inclination_deg, mag_declination_deg
        )

    f = unit_vector_profile_frame(field.inclination_deg, field.declination_deg, profile_azimuth_deg)
    m_inc = field.inclination_deg if mag_inclination_deg is None else mag_inclination_deg
    m_dec = field.declination_deg if mag_declination_deg is None else mag_declination_deg
    m = unit_vector_profile_frame(m_inc, m_dec, profile_azimuth_deg)

    T_xx, T_yy, T_zz, T_xz = magnetic_tensor_25d(mesh, obs_x, obs_z, half_strike_y)
    prefactor = field.B0_nT / (4.0 * np.pi)
    return prefactor * (
        (f[0] * m[0]) * T_xx
        + (f[1] * m[1]) * T_yy
        + (f[2] * m[2]) * T_zz
        + (f[0] * m[2] + f[2] * m[0]) * T_xz
    )
