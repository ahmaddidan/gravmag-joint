"""
Analytical 2D and 2.5D gravity forward modeling for rectangular prisms.

Formulations:
  - 2D infinite-strike rectangular prism (Talwani et al., 1959; Blakely, 1995):
      g_z(x_o, z_o) = 2 * G * Delta_rho * [F(xi, zeta)]_{xi1,zeta1}^{xi2,zeta2}
      where F(xi, zeta) = zeta * atan2(xi, zeta) + xi * ln(sqrt(xi^2 + zeta^2)).

  - 2.5D finite half-strike Y rectangular prism [-Y, +Y] (Plouff, 1976; Nagy et al., 2000):
      Evaluated using arsinh stabilization to prevent floating-point cancellation at large Y.

Units:
  - Coordinates (obs_x, obs_z, mesh): meters (z positive downward; obs_z < z_cell_top)
  - Model Delta_rho: g/cm^3
  - Output gravity anomaly g_z: mGal
"""
import numpy as np

from ..constants import GRAV_2D_PREFACTOR_MGAL, GRAV_3D_PREFACTOR_MGAL
from ..mesh import Mesh2D


def _validate_obs(obs_x: np.ndarray, obs_z: np.ndarray, z1: np.ndarray):
    ox = np.atleast_1d(np.asarray(obs_x, dtype=np.float64)).ravel()
    oz = np.atleast_1d(np.asarray(obs_z, dtype=np.float64)).ravel()
    if oz.size == 1 and ox.size > 1:
        oz = np.full_like(ox, oz[0])
    if ox.shape != oz.shape:
        raise ValueError(f"obs_x shape {ox.shape} does not match obs_z shape {oz.shape}.")
    if not (np.all(np.isfinite(ox)) and np.all(np.isfinite(oz))):
        raise ValueError("Observation coordinates (obs_x, obs_z) must be finite.")
    if np.any(z1[None, :] <= oz[:, None]):
        raise ValueError(
            "Observation z_obs must lie strictly above the top of all mesh cells "
            f"(max obs_z={float(oz.max()):.3f} m >= min cell z1={float(z1.min()):.3f} m)."
        )
    return ox[:, None], oz[:, None]


def _f_grav_2d(xi: np.ndarray, zeta: np.ndarray) -> np.ndarray:
    """Antiderivative F(xi, zeta) = zeta*atan2(xi, zeta) + xi*ln(r) in meters."""
    r = np.hypot(xi, zeta)
    r_safe = np.maximum(r, 1e-12)
    return zeta * np.arctan2(xi, zeta) + xi * np.log(r_safe)


def gravity_kernel_2d(
    mesh: Mesh2D,
    obs_x: np.ndarray,
    obs_z: np.ndarray,
) -> np.ndarray:
    """
    Build analytical 2D gravity sensitivity matrix A_g of shape (n_obs, n_cells).

    Parameters
    ----------
    mesh : Mesh2D
        Subsurface rectangular cell mesh (z positive downward).
    obs_x : array-like, shape (n_obs,)
        Observation x-coordinates (m).
    obs_z : array-like, shape (n_obs,) or scalar
        Observation z-coordinates (m, positive downward; strictly above top cell edge).

    Returns
    -------
    A_g : np.ndarray, shape (n_obs, n_cells)
        Forward operator such that g_z_mGal = A_g @ delta_rho_g_cm3.
    """
    x1, x2, z1, z2 = mesh.cell_bounds()
    ox, oz = _validate_obs(obs_x, obs_z, z1)

    xi1 = x1[None, :] - ox
    xi2 = x2[None, :] - ox
    zeta1 = z1[None, :] - oz
    zeta2 = z2[None, :] - oz

    integral = (
        _f_grav_2d(xi2, zeta2)
        - _f_grav_2d(xi1, zeta2)
        - _f_grav_2d(xi2, zeta1)
        + _f_grav_2d(xi1, zeta1)
    )
    return GRAV_2D_PREFACTOR_MGAL * integral


def _f_grav_25d_sym(xi: np.ndarray, zeta: np.ndarray, half_strike_y: float) -> np.ndarray:
    """
    Symmetric 2.5D prism gravity antiderivative integrated over eta in [-Y, +Y].

    Starting from Nagy et al. (2000),
      Phi_z = [-xi*ln(eta + R) - eta*ln(xi + R) + zeta*atan2(xi*eta, zeta*R)]_{-Y}^{+Y},
    applying ln(R + Y) - ln(R - Y) = 2*arcsinh(Y / rho_xz) and
    ln(R + xi) = arcsinh(xi / rho_yz) + ln(rho_yz) (dropping the xi-independent ln(rho_yz)
    term that cancels across xi2 - xi1) yields an expression free of large-Y cancellation.
    """
    Y = float(half_strike_y)
    rho_xz = np.maximum(np.hypot(xi, zeta), 1e-12)
    rho_yz = np.maximum(np.hypot(Y, zeta), 1e-12)
    R = np.sqrt(xi * xi + Y * Y + zeta * zeta)

    term1 = -2.0 * xi * np.arcsinh(Y / rho_xz)
    term2 = -2.0 * Y * np.arcsinh(xi / rho_yz)
    term3 = 2.0 * zeta * np.arctan2(xi * Y, zeta * R)
    return term1 + term2 + term3


def gravity_kernel_25d(
    mesh: Mesh2D,
    obs_x: np.ndarray,
    obs_z: np.ndarray,
    half_strike_y: float,
) -> np.ndarray:
    """
    Build analytical 2.5D gravity sensitivity matrix A_g of shape (n_obs, n_cells)
    for prisms with finite half-strike length Y (m) centered on the profile (y in [-Y, +Y]).

    Converges smoothly to gravity_kernel_2d as half_strike_y -> inf.
    """
    if np.isinf(half_strike_y):
        return gravity_kernel_2d(mesh, obs_x, obs_z)
    if not np.isfinite(half_strike_y) or half_strike_y <= 0:
        raise ValueError("half_strike_y must be positive.")

    x1, x2, z1, z2 = mesh.cell_bounds()
    ox, oz = _validate_obs(obs_x, obs_z, z1)

    xi1 = x1[None, :] - ox
    xi2 = x2[None, :] - ox
    zeta1 = z1[None, :] - oz
    zeta2 = z2[None, :] - oz

    integral = (
        _f_grav_25d_sym(xi2, zeta2, half_strike_y)
        - _f_grav_25d_sym(xi1, zeta2, half_strike_y)
        - _f_grav_25d_sym(xi2, zeta1, half_strike_y)
        + _f_grav_25d_sym(xi1, zeta1, half_strike_y)
    )
    return GRAV_3D_PREFACTOR_MGAL * integral
