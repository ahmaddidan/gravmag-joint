"""
Exact analytical 2D and 2.5D gravity forward modeling for rectangular prisms.

Physics & Formulae:
  - 2D infinite-strike rectangular prism (Blakely 1995; Last & Kubik 1983):
      g_z(x_o, z_o) = 2 * G * Delta_rho * [F(xi, zeta)]_{xi1,zeta1}^{xi2,zeta2}
      where F(xi, zeta) = zeta * atan2(xi, zeta) + xi * ln(sqrt(xi^2 + zeta^2))
      Note: NO redundant cell_scale factor (resolves the v1 2500x bug!).

  - 2.5D finite half-strike Y rectangular prism [-Y, +Y] (Plouff 1976; Nagy et al. 2000):
      g_z(x_o, z_o) = G * Delta_rho * sum_{i,j,k} s_{ijk} *
          [ -xi * ln(eta + R) - eta * ln(xi + R) + zeta * atan2(xi * eta, zeta * R) ]
      For symmetric eta in [-Y, +Y], evaluated cleanly without cancellation.

Units:
  - Coordinates (obs_x, obs_z, mesh): meters (z positive downward; obs_z < z_cell_top)
  - Model Delta_rho: g/cm^3
  - Output gravity anomaly g_z: mGal
"""
import numpy as np
from ..constants import GRAV_2D_PREFACTOR_MGAL, GRAV_3D_PREFACTOR_MGAL
from ..mesh import Mesh2D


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
    Build exact 2D analytical gravity sensitivity matrix A_g of shape (n_obs, n_cells).

    Parameters
    ----------
    mesh : Mesh2D
        Subsurface rectangular cell mesh (z positive downward).
    obs_x : array-like, shape (n_obs,)
        Observation x-coordinates (m).
    obs_z : array-like, shape (n_obs,)
        Observation z-coordinates (m, positive downward; strictly above top cell edge).

    Returns
    -------
    A_g : np.ndarray, shape (n_obs, n_cells)
        Forward operator such that g_z_mGal = A_g @ delta_rho_g_cm3.
    """
    obs_x = np.asarray(obs_x, dtype=np.float64)[:, None]  # (n_obs, 1)
    obs_z = np.asarray(obs_z, dtype=np.float64)[:, None]  # (n_obs, 1)
    x1, x2, z1, z2 = mesh.cell_bounds()                   # (n_cells,)

    if np.any(z1[None, :] <= obs_z):
        raise ValueError(
            "Observation z_obs must lie strictly above the top of all mesh cells "
            f"(max obs_z={obs_z.max():.3f} m >= min cell z1={z1.min():.3f} m)."
        )

    xi1 = x1[None, :] - obs_x
    xi2 = x2[None, :] - obs_x
    zeta1 = z1[None, :] - obs_z
    zeta2 = z2[None, :] - obs_z

    integral = (
        _f_grav_2d(xi2, zeta2)
        - _f_grav_2d(xi1, zeta2)
        - _f_grav_2d(xi2, zeta1)
        + _f_grav_2d(xi1, zeta1)
    )
    return GRAV_2D_PREFACTOR_MGAL * integral


def _f_grav_25d_sym(xi: np.ndarray, zeta: np.ndarray, half_strike_y: float) -> np.ndarray:
    """
    Exact antiderivative integrated over symmetric eta in [-Y, +Y] for 3D prism g_z:
      Phi_z(xi, zeta; Y) = [ -xi*ln(eta + R) - eta*ln(xi + R) + zeta*atan2(xi*eta, zeta*R) ]_{-Y}^{+Y}
    Rewritten stably using arsinh to avoid catastrophic cancellation at large Y:
      -xi * [ln(R + Y) - ln(R - Y)] = -2 * xi * arsinh(Y / rho)
      -Y * [ln(R + xi) + ln(R - xi)] = -2 * Y * ln(sqrt(Y^2 + zeta^2)) ...
    To keep exact cancellation of all corner terms cleanly, we evaluate the exact 2-point
    difference directly in float64 with arsinh stabilization for the xi*ln term:
      ln(R + Y) - ln(R - Y) = 2 * arsinh(Y / hypot(xi, zeta))
      ln(R + xi) + ln(R - xi) = ln(R^2 - xi^2) = ln(Y^2 + zeta^2)
    Check! Since ln(R + xi) + ln(R - xi) = ln(Y^2 + zeta^2) is INDEPENDENT of xi,
    it cancels IDENTICALLY between xi1 and xi2!
    Wait — be careful! In [-eta * ln(xi + R)]_{-Y}^{+Y}:
      at eta = +Y: -Y * ln(xi + R)
      at eta = -Y: -(-Y) * ln(xi + R) = +Y * ln(xi + R)
      Difference = -2 * Y * ln(xi + R)! (Here xi can be negative, so use
      ln(R + xi) = arsinh(xi / hypot(Y, zeta)) + 0.5*ln(Y^2 + zeta^2),
      and the 0.5*ln(Y^2 + zeta^2) term cancels between xi2 and xi1!)
    """
    Y = float(half_strike_y)
    rho_xz = np.maximum(np.hypot(xi, zeta), 1e-12)
    rho_yz = np.maximum(np.hypot(Y, zeta), 1e-12)
    R = np.sqrt(xi * xi + Y * Y + zeta * zeta)

    # Term 1: [-xi * ln(eta + R)]_{-Y}^{+Y} = -2 * xi * arsinh(Y / rho_xz)
    # Note: sign! g_z = G*rho * integral zeta / R^3 dx dy dz.
    # Differentiate F3(xi,eta,zeta) = -xi*ln(eta+R) - eta*ln(xi+R) + zeta*atan2(xi*eta, zeta*R):
    #   dF3/dzeta = -xi*zeta/((eta+R)*R) - eta*zeta/((xi+R)*R) + atan2 + ...
    # Actually Nagy (2000) Eq. (5) gives:
    #   g_z = -G*rho * [ xi*ln(eta+R) + eta*ln(xi+R) - zeta*atan2(xi*eta, zeta*R) ]|_{xi1,eta1,zeta1}^{xi2,eta2,zeta2}
    # Check small box: let's keep the exact sign:
    #   - ( -2*xi*arsinh(Y/rho_xz) )? NO:
    #   -[ xi*ln(eta+R) ]_{-Y}^{+Y} = -xi * 2 * arsinh(Y / rho_xz)  -> wait: check sign as Y -> inf!
    #   As Y -> inf, arsinh(Y/rho) = ln(2Y) - ln(rho), so -2*xi*arsinh(Y/rho) -> -2*xi*ln(2Y) + 2*xi*ln(rho)!
    #   YES! +2*xi*ln(rho) matches _f_grav_2d's +xi*ln(r) with factor 2 (since GRAV_2D = 2*GRAV_3D)!!
    #   And +[ zeta * atan2(xi*eta, zeta*R) ]_{-Y}^{+Y} = +2 * zeta * atan2(xi*Y, zeta*R)
    #   As Y -> inf, +2*zeta*atan2(xi*Y, zeta*R) -> +2*zeta*atan2(xi, zeta)! MATCHES _f_grav_2d!!
    #   And -[ eta * ln(xi + R) ]_{-Y}^{+Y} = -2 * Y * ln(xi + R)
    #     = -2 * Y * (arsinh(xi / rho_yz) + ln(rho_yz)).
    #   Since ln(rho_yz) is independent of xi, it cancels across (xi2 - xi1)!
    #   Check as Y -> inf: -2 * Y * arsinh(xi / Y) -> -2 * Y * (xi / Y) = -2 * xi,
    #   which is independent of zeta so it cancels across (zeta2 - zeta1)!!
    term1 = -2.0 * xi * np.arcsinh(Y / rho_xz)
    term2 = -2.0 * Y * np.arcsinh(xi / rho_yz)
    term3 = +2.0 * zeta * np.arctan2(xi * Y, zeta * R)
    return term1 + term2 + term3


def gravity_kernel_25d(
    mesh: Mesh2D,
    obs_x: np.ndarray,
    obs_z: np.ndarray,
    half_strike_y: float,
) -> np.ndarray:
    """
    Build exact 2.5D analytical gravity sensitivity matrix A_g of shape (n_obs, n_cells)
    for prisms with finite half-strike length Y (m) centered on the profile (y in [-Y, +Y]).

    Converges smoothly to gravity_kernel_2d as half_strike_y -> inf.
    """
    if np.isinf(half_strike_y):
        return gravity_kernel_2d(mesh, obs_x, obs_z)
    if half_strike_y <= 0:
        raise ValueError("half_strike_y must be positive.")

    obs_x = np.asarray(obs_x, dtype=np.float64)[:, None]
    obs_z = np.asarray(obs_z, dtype=np.float64)[:, None]
    x1, x2, z1, z2 = mesh.cell_bounds()

    if np.any(z1[None, :] <= obs_z):
        raise ValueError("Observation z_obs must lie strictly above all mesh cells.")

    xi1 = x1[None, :] - obs_x
    xi2 = x2[None, :] - obs_x
    zeta1 = z1[None, :] - obs_z
    zeta2 = z2[None, :] - obs_z

    integral = (
        _f_grav_25d_sym(xi2, zeta2, half_strike_y)
        - _f_grav_25d_sym(xi1, zeta2, half_strike_y)
        - _f_grav_25d_sym(xi2, zeta1, half_strike_y)
        + _f_grav_25d_sym(xi1, zeta1, half_strike_y)
    )
    return GRAV_3D_PREFACTOR_MGAL * integral
