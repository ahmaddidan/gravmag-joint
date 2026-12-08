"""Exact 2D forward modeling kernels for gravity and magnetic rectangular prisms.

Coordinate convention:
    - x: horizontal distance along profile (meters), positive along profile azimuth.
    - z: vertical depth (meters), positive downward (surface at z = 0).
    - Strike direction (y) is infinite and perpendicular to the profile.

Physical units:
    - Density contrast (rho): g/cm^3  -> Gravity anomaly (gz): mGal.
    - Magnetic susceptibility contrast (chi): SI (dimensionless) -> TMI anomaly (dT): nT.
    - Ambient geomagnetic field (B0 / IGRF): nT.

References:
    - Blakely, R. J. (1995). Potential Theory in Gravity and Magnetic Applications.
    - Talwani, M., Worzel, J. L., & Landisman, M. (1959). JGR, 64(1), 49-59.
    - Kravchinsky, V. A., et al. (2019). GRL, 46(13), 7345-7351.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np

G_CONST = 6.67430e-11  # Universal gravitational constant (m^3 kg^-1 s^-2)
GCC_TO_KGM3 = 1.0e3    # 1 g/cm^3 = 1000 kg/m^3
MS2_TO_MGAL = 1.0e5    # 1 m/s^2 = 1e5 mGal


@dataclass(frozen=True)
class Grid2D:
    """Uniform 2D subsurface discretization in (x, z), with optional lateral padding."""

    nx: int = 80
    nz: int = 20
    dx: float = 100.0
    dz: float = 100.0
    x_origin: float = 0.0
    z_origin: float = 0.0

    @property
    def n_cells(self) -> int:
        return self.nx * self.nz

    @property
    def shape(self) -> Tuple[int, int]:
        return (self.nz, self.nx)

    @property
    def x_edges(self) -> np.ndarray:
        return self.x_origin + np.arange(self.nx + 1, dtype=float) * self.dx

    @property
    def z_edges(self) -> np.ndarray:
        return self.z_origin + np.arange(self.nz + 1, dtype=float) * self.dz

    @property
    def x_centers(self) -> np.ndarray:
        return self.x_origin + (np.arange(self.nx, dtype=float) + 0.5) * self.dx

    @property
    def z_centers(self) -> np.ndarray:
        return self.z_origin + (np.arange(self.nz, dtype=float) + 0.5) * self.dz

    def meshgrid_edges(self) -> Tuple[np.ndarray, np.ndarray]:
        return np.meshgrid(self.x_edges, self.z_edges)

    def meshgrid_centers(self) -> Tuple[np.ndarray, np.ndarray]:
        return np.meshgrid(self.x_centers, self.z_centers)


def _prism_gravity_corner(x: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Indefinite antiderivative term for vertical attraction of a 2D rectangular prism."""
    r2 = np.maximum(x * x + z * z, 1.0e-24)
    return 0.5 * x * np.log(r2) + z * np.arctan2(x, z)


def kernel_gravity_prism(
    grid: Grid2D,
    x_obs: np.ndarray,
    z_obs: np.ndarray | float = 0.0,
) -> np.ndarray:
    """Build exact analytical 2D rectangular-prism gravity kernel (N x M).

    Mathematically identical to Talwani et al. (1959) for rectangular cells,
    but singularity-free on horizontal edges and observation vertices.

    Returns:
        Kernel matrix A_g of shape (len(x_obs), grid.n_cells) in mGal / (g/cm^3).
    """
    xo = np.asarray(x_obs, dtype=float)[:, None, None]
    zo = np.broadcast_to(np.asarray(z_obs, dtype=float), (len(x_obs),))[:, None, None]
    xc, zc = grid.meshgrid_centers()

    x1 = (xc[None, :, :] - 0.5 * grid.dx) - xo
    x2 = (xc[None, :, :] + 0.5 * grid.dx) - xo
    z1 = (zc[None, :, :] - 0.5 * grid.dz) - zo
    z2 = (zc[None, :, :] + 0.5 * grid.dz) - zo

    # Avoid exact 0 vertical distance if station sits flush on top face
    z1 = np.where(np.abs(z1) < 1.0e-9, np.sign(z1 + 1.0e-18) * 1.0e-9, z1)
    z2 = np.where(np.abs(z2) < 1.0e-9, np.sign(z2 + 1.0e-18) * 1.0e-9, z2)

    integral = (
        _prism_gravity_corner(x2, z2)
        - _prism_gravity_corner(x1, z2)
        - _prism_gravity_corner(x2, z1)
        + _prism_gravity_corner(x1, z1)
    )
    scale = 2.0 * G_CONST * GCC_TO_KGM3 * MS2_TO_MGAL
    return (scale * integral).reshape(len(x_obs), grid.n_cells)


def kernel_gravity_talwani(
    grid: Grid2D,
    x_obs: np.ndarray,
    z_obs: np.ndarray | float = 0.0,
) -> np.ndarray:
    """Build 2D gravity kernel via Talwani et al. (1959) polygon line integral.

    Provided for direct verification against closed-form prism formula and
    baseline consistency with Junian (2026) ADAMGRAV.
    Horizontal segments use their exact limit z1 * (theta2 - theta1).
    """
    xo = np.asarray(x_obs, dtype=float)[:, None, None]
    zo = np.broadcast_to(np.asarray(z_obs, dtype=float), (len(x_obs),))[:, None, None]
    xm, zm = grid.meshgrid_edges()

    # Clockwise vertex order in (x-right, z-down)
    x_verts = [xm[:-1, :-1], xm[:-1, 1:], xm[1:, 1:], xm[1:, :-1]]
    z_verts = [zm[:-1, :-1], zm[:-1, 1:], zm[1:, 1:], zm[1:, :-1]]

    total = np.zeros((len(x_obs), grid.nz, grid.nx), dtype=float)
    for k in range(4):
        k2 = (k + 1) % 4
        x1 = x_verts[k][None, :, :] - xo
        z1 = z_verts[k][None, :, :] - zo
        x2 = x_verts[k2][None, :, :] - xo
        z2 = z_verts[k2][None, :, :] - zo

        dz_seg = z2 - z1
        r1sq = np.maximum(x1 * x1 + z1 * z1, 1.0e-24)
        r2sq = np.maximum(x2 * x2 + z2 * z2, 1.0e-24)
        dtheta = np.arctan2(z2, x2) - np.arctan2(z1, x1)

        is_horiz = np.abs(dz_seg) < 1.0e-12
        safe_dz = np.where(is_horiz, 1.0, dz_seg)
        alpha = (x2 - x1) / safe_dz
        beta = (x1 * z2 - x2 * z1) / safe_dz
        sloped = (beta / (1.0 + alpha * alpha)) * (
            0.5 * (np.log(r2sq) - np.log(r1sq)) - alpha * dtheta
        )
        # Exact limit of sloped expression as z2 -> z1: +z1 * dtheta
        horiz = z1 * dtheta
        total += np.where(is_horiz, horiz, sloped)

    scale = 2.0 * G_CONST * GCC_TO_KGM3 * MS2_TO_MGAL
    return (scale * total).reshape(len(x_obs), grid.n_cells)


def kernel_magnetic_prism(
    grid: Grid2D,
    x_obs: np.ndarray,
    z_obs: np.ndarray | float = 0.0,
    b0_nt: float = 44500.0,
    inc_deg: float = 90.0,
    dec_deg: float = 0.0,
    profile_azimuth_deg: float = 0.0,
    mag_inc_deg: float | None = None,
    mag_dec_deg: float | None = None,
) -> np.ndarray:
    """Build exact 2D rectangular-prism Total Magnetic Intensity (TMI) kernel in SI units.

    Fixes two critical bugs present in the initial notebook script:
      1. Uses exact SI factor B0 / (2*pi) instead of CGS factor 2*B0 (4*pi = 12.566x error).
      2. Includes cos(profile_azimuth - dec) in the in-plane magnetization component mx
         inside Bx and Bz (not only in the final projection onto ambient field).
      3. Decouples observation coordinates x_obs from subsurface cell centers grid.x_centers
         so irregular stations and lateral padding cells are supported natively.

    Args:
        grid: 2D rectangular discretization.
        x_obs: 1D array of observation x positions (m).
        z_obs: Scalar or 1D array of observation z positions (m, positive down).
        b0_nt: Ambient geomagnetic field magnitude (nT), e.g. ~44500 nT in South Lampung.
        inc_deg: Ambient geomagnetic inclination (deg, positive down; ~ -29 deg in South Lampung).
        dec_deg: Ambient geomagnetic declination (deg, positive east; ~ +0.5 deg in South Lampung).
        profile_azimuth_deg: Azimuth of +x profile axis clockwise from geographic North (deg).
        mag_inc_deg: Optional total magnetization inclination (deg) if remanence is present.
        mag_dec_deg: Optional total magnetization declination (deg) if remanence is present.

    Returns:
        Kernel matrix A_m of shape (len(x_obs), grid.n_cells) in nT / SI.
    """
    xo = np.asarray(x_obs, dtype=float)[:, None, None]
    zo = np.broadcast_to(np.asarray(z_obs, dtype=float), (len(x_obs),))[:, None, None]
    xc, zc = grid.meshgrid_centers()

    inc = np.deg2rad(inc_deg)
    az_f = np.deg2rad(profile_azimuth_deg - dec_deg)
    fx = np.cos(inc) * np.cos(az_f)
    fz = np.sin(inc)

    if mag_inc_deg is None and mag_dec_deg is None:
        mx, mz = fx, fz
    else:
        mi = np.deg2rad(inc_deg if mag_inc_deg is None else mag_inc_deg)
        md = dec_deg if mag_dec_deg is None else mag_dec_deg
        az_m = np.deg2rad(profile_azimuth_deg - md)
        mx = np.cos(mi) * np.cos(az_m)
        mz = np.sin(mi)

    u1 = xo - (xc[None, :, :] - 0.5 * grid.dx)
    u2 = xo - (xc[None, :, :] + 0.5 * grid.dx)
    z1 = np.maximum((zc[None, :, :] - 0.5 * grid.dz) - zo, 1.0e-6)
    z2 = np.maximum((zc[None, :, :] + 0.5 * grid.dz) - zo, 1.0e-6)

    num = (z2 * z2 + u1 * u1) * (z1 * z1 + u2 * u2)
    den = np.maximum((z1 * z1 + u1 * u1) * (z2 * z2 + u2 * u2), 1.0e-30)
    log_term = np.log(np.maximum(num, 1.0e-30) / den)
    ang_term = (
        (np.arctan2(u1, z1) - np.arctan2(u2, z1))
        - (np.arctan2(u1, z2) - np.arctan2(u2, z2))
    )

    prefactor = b0_nt / (2.0 * np.pi)
    bx = prefactor * (mz * 0.5 * log_term - mx * ang_term)
    bz = prefactor * (mx * 0.5 * log_term + mz * ang_term)
    tmi = bx * fx + bz * fz
    return tmi.reshape(len(x_obs), grid.n_cells)


def add_gaussian_noise(
    data_clean: np.ndarray,
    noise_level: float = 0.05,
    seed: int = 42,
) -> Tuple[np.ndarray, float]:
    """Add zero-mean Gaussian noise with std = noise_level * max(|data_clean|).

    Matches the convention in Junian (2026) and allows zero-noise testing when
    noise_level == 0 (returns a safe tiny sigma for normalization).
    """
    rng = np.random.default_rng(seed)
    peak = float(np.max(np.abs(data_clean)))
    if noise_level <= 0.0:
        return data_clean.copy(), max(1.0e-3 * peak, 1.0e-6)
    sigma = noise_level * peak
    noisy = data_clean + rng.normal(0.0, sigma, size=data_clean.shape)
    return noisy, sigma
