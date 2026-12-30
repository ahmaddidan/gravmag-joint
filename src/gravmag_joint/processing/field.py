"""
Field Data Processing Pipeline for Umbul Niti, South Lampung:
  - 2D Convex-hull constrained gridding & profile slicing (ZERO out-of-hull extrapolation!)
  - Transparent Regional-Residual separation: Linear Plane (Poly-1) + Upward Continuation comparison
  - Distance-weighted observation uncertainty sigma_i(d_nearest) so interpolated points far from
    actual field stations receive appropriately larger uncertainty in the inversion!
  - Real topography elevation extraction along each profile (obs_z = -(elev - elev_ref) - sensor_h)
"""
from dataclasses import dataclass
import numpy as np
import pandas as pd
from scipy.interpolate import RBFInterpolator
from scipy.spatial import Delaunay
from ..constants import UMBUL_NITI_IGRF, HOTSPRING_KML_UTM
from .rtp import rtp_2d_fft, analytic_signal_2d


@dataclass
class FieldProfile2D:
    name: str
    start_utm: tuple
    end_utm: tuple
    azimuth_deg: float
    length_m: float
    s_m: np.ndarray            # distance along profile (m)
    utm_e: np.ndarray
    utm_n: np.ndarray
    elev_m: np.ndarray         # topographic elevation (m a.s.l.)
    obs_z_m: np.ndarray        # depth coordinate (m, positive downward, <= -1.5 m above z=0 datum)
    grav_res_mGal: np.ndarray
    grav_sigma_mGal: np.ndarray
    mag_res_nT: np.ndarray
    mag_sigma_nT: np.ndarray
    dist_nearest_grav_m: np.ndarray
    dist_nearest_mag_m: np.ndarray
    hotspring_proj_s_m: float
    hotspring_offset_m: float


def fit_poly1_trend(x: np.ndarray, y: np.ndarray, z: np.ndarray):
    """Fit robust linear planar regional trend: z_reg = c0 + c1*(x-x0) + c2*(y-y0)."""
    x0, y0 = float(np.mean(x)), float(np.mean(y))
    A = np.column_stack([np.ones_like(x), (x - x0) / 1000.0, (y - y0) / 1000.0])
    coef, *_ = np.linalg.lstsq(A, z, rcond=None)
    reg = A @ coef
    return reg, z - reg, (x0, y0, coef)


def upward_continuation_2d(grid: np.ndarray, dx: float, dy: float, height_m: float) -> np.ndarray:
    """2D FFT Upward Continuation by `height_m` meters for independent regional-residual check."""
    data = np.asarray(grid, dtype=np.float64)
    ny, nx = data.shape
    mean_v = float(np.mean(data))
    py, px = max(16, ny // 2), max(16, nx // 2)
    padded = np.pad(data - mean_v, ((py, py), (px, px)), mode="reflect")
    ny_p, nx_p = padded.shape
    kx = 2.0 * np.pi * np.fft.fftfreq(nx_p, d=dx)
    ky = 2.0 * np.pi * np.fft.fftfreq(ny_p, d=dy)
    KX, KY = np.meshgrid(kx, ky)
    K = np.hypot(KX, KY)
    H = np.exp(-K * float(height_m))
    up = np.real(np.fft.ifft2(np.fft.fft2(padded) * H))
    return up[py : py + ny, px : px + nx] + mean_v


def grid_field_maps(
    grav_df: pd.DataFrame,
    mag_df: pd.DataFrame,
    grid_step_m: float = 25.0,
    exclude_mag_spikes: bool = True,
    grav_col: str = "cba_qc_mGal",
    mag_col: str = "tmi_qc_nT",
) -> dict:
    """
    Build clean 2D regular grids (with convex-hull mask!) for Gravity CBA/Residual,
    Magnetic TMI/Residual/RTP/ASA, and Elevation.
    """
    gx, gy, gz_val = grav_df["utm_e"].values, grav_df["utm_n"].values, grav_df[grav_col].values
    gelev = grav_df["elev_m"].values

    mag_use = mag_df[~mag_df["is_cultural_spike"]] if exclude_mag_spikes else mag_df
    mx, my, mz_val = mag_use["utm_e"].values, mag_use["utm_n"].values, mag_use[mag_col].values
    melev = mag_use["elev_m"].values

    # Regional-residual via linear planar trend (avoids Poly-2 edge explosion!)
    _, g_res_pts, g_trend = fit_poly1_trend(gx, gy, gz_val)
    _, m_res_pts, m_trend = fit_poly1_trend(mx, my, mz_val)

    # Common grid spanning union of stations
    e_min = float(min(gx.min(), mx.min()))
    e_max = float(max(gx.max(), mx.max()))
    n_min = float(min(gy.min(), my.min()))
    n_max = float(max(gy.max(), my.max()))
    e_vec = np.arange(e_min, e_max + grid_step_m, grid_step_m)
    n_vec = np.arange(n_min, n_max + grid_step_m, grid_step_m)
    EE, NN = np.meshgrid(e_vec, n_vec)
    pts_grid = np.column_stack([EE.ravel(), NN.ravel()])

    # Smooth thin-plate spline RBF interpolation (mild smoothing avoids station bullseyes)
    rbf_g = RBFInterpolator(np.column_stack([gx, gy]), g_res_pts, kernel="thin_plate_spline", smoothing=0.05)
    rbf_m = RBFInterpolator(np.column_stack([mx, my]), m_res_pts, kernel="thin_plate_spline", smoothing=25.0)
    all_xy = np.vstack([np.column_stack([gx, gy]), np.column_stack([mx, my])])
    all_el = np.concatenate([gelev, melev])
    rbf_el = RBFInterpolator(all_xy, all_el, kernel="thin_plate_spline", smoothing=10.0)

    g_res_grid = rbf_g(pts_grid).reshape(EE.shape)
    m_res_grid = rbf_m(pts_grid).reshape(EE.shape)
    elev_grid = rbf_el(pts_grid).reshape(EE.shape)

    # Upward continuation (z = 400 m) regional-residual cross-check
    g_up_reg = upward_continuation_2d(g_res_grid, grid_step_m, grid_step_m, height_m=400.0)
    m_up_reg = upward_continuation_2d(m_res_grid, grid_step_m, grid_step_m, height_m=400.0)

    # Exact Blakely (1995) 2D FFT RTP (with low-latitude amplitude stabilization at I_p = -32 deg) & ASA
    m_rtp_grid = rtp_2d_fft(
        m_res_grid, dx=grid_step_m, dy=grid_step_m,
        inclination_deg=UMBUL_NITI_IGRF.inclination_deg,
        declination_deg=UMBUL_NITI_IGRF.declination_deg,
        pseudo_inclination_deg=-32.0,
    )
    m_asa_grid = analytic_signal_2d(m_res_grid, dx=grid_step_m, dy=grid_step_m)

    # Exact convex hulls for Gravity & Magnetic station networks
    hull_g = Delaunay(np.column_stack([gx, gy]))
    hull_m = Delaunay(np.column_stack([mx, my]))
    mask_g = (hull_g.find_simplex(pts_grid) >= 0).reshape(EE.shape)
    mask_m = (hull_m.find_simplex(pts_grid) >= 0).reshape(EE.shape)
    mask_joint = mask_g & mask_m

    return {
        "e_vec": e_vec,
        "n_vec": n_vec,
        "EE": EE,
        "NN": NN,
        "g_res_grid": g_res_grid,
        "g_res_uc_grid": g_res_grid - g_up_reg,
        "m_res_grid": m_res_grid,
        "m_res_uc_grid": m_res_grid - m_up_reg,
        "m_rtp_grid": m_rtp_grid,
        "m_asa_grid": m_asa_grid,
        "elev_grid": elev_grid,
        "mask_g": mask_g,
        "mask_m": mask_m,
        "mask_joint": mask_joint,
        "rbf_g": rbf_g,
        "rbf_m": rbf_m,
        "rbf_el": rbf_el,
        "hull_g": hull_g,
        "hull_m": hull_m,
        "grav_xy": np.column_stack([gx, gy]),
        "mag_xy": np.column_stack([mx, my]),
        "g_res_pts": g_res_pts,
        "m_res_pts": m_res_pts,
    }


def extract_convex_hull_profile(
    maps: dict,
    name: str,
    start_utm: tuple,
    end_utm: tuple,
    n_samples: int = 51,
    hotspring_utm: tuple = HOTSPRING_KML_UTM,
    base_sigma_g: float = 0.25,
    base_sigma_m: float = 4.0,
    ref_dist_m: float = 200.0,
) -> FieldProfile2D:
    """
    Slice a 2D profile strictly clipped to the intersection of Gravity and Magnetic convex hulls.

    Assigns inverse-distance-inflated observation uncertainties:
        sigma_i = base_sigma * sqrt(1 + (d_nearest / ref_dist_m)^2)
    and places observation elevations strictly above the flat mesh datum z = 0 (at min profile
    elevation) via obs_z_m = -(elev_i - elev_min) - 1.5 m, avoiding cell-station overlap.
    """
    p0 = np.asarray(start_utm, dtype=np.float64)
    p1 = np.asarray(end_utm, dtype=np.float64)

    # Dense sample along requested segment, then clip strictly to joint convex hull
    t_dense = np.linspace(0.0, 1.0, 400)
    pts_dense = p0[None, :] + t_dense[:, None] * (p1 - p0)[None, :]
    in_g = maps["hull_g"].find_simplex(pts_dense) >= 0
    in_m = maps["hull_m"].find_simplex(pts_dense) >= 0
    in_both = in_g & in_m
    if np.sum(in_both) < 10:
        raise ValueError(f"Profile {name} has insufficient overlap inside the joint convex hull.")

    idx_valid = np.where(in_both)[0]
    c_start = pts_dense[idx_valid[0]]
    c_end = pts_dense[idx_valid[-1]]

    vec = c_end - c_start
    length = float(np.hypot(vec[0], vec[1]))
    azimuth_deg = float((np.degrees(np.arctan2(vec[0], vec[1])) + 360.0) % 360.0)

    s_m = np.linspace(0.0, length, n_samples)
    pts = c_start[None, :] + (s_m / length)[:, None] * vec[None, :]

    g_vals = maps["rbf_g"](pts)
    m_vals = maps["rbf_m"](pts)
    elev = maps["rbf_el"](pts)

    # Nearest station distance (m) for honest uncertainty weighting
    dg = np.min(np.hypot(pts[:, 0:1] - maps["grav_xy"][None, :, 0], pts[:, 1:2] - maps["grav_xy"][None, :, 1]), axis=1)
    dm = np.min(np.hypot(pts[:, 0:1] - maps["mag_xy"][None, :, 0], pts[:, 1:2] - maps["mag_xy"][None, :, 1]), axis=1)

    sig_g = base_sigma_g * np.sqrt(1.0 + (dg / ref_dist_m) ** 2)
    sig_m = base_sigma_m * np.sqrt(1.0 + (dm / ref_dist_m) ** 2)

    # Real topographic observation height relative to minimum profile elevation (z=0 datum)
    elev_ref = float(np.min(elev))
    obs_z_m = -(elev - elev_ref) - 1.5  # strictly <= -1.5 m above mesh top z=0

    # Project hot spring coordinate onto profile
    u_vec = vec / length
    hs_rel = np.asarray(hotspring_utm, float) - c_start
    hs_s = float(np.dot(hs_rel, u_vec))
    hs_off = float(np.hypot(hs_rel[0] - hs_s * u_vec[0], hs_rel[1] - hs_s * u_vec[1]))

    return FieldProfile2D(
        name=name,
        start_utm=(float(c_start[0]), float(c_start[1])),
        end_utm=(float(c_end[0]), float(c_end[1])),
        azimuth_deg=azimuth_deg,
        length_m=length,
        s_m=s_m,
        utm_e=pts[:, 0],
        utm_n=pts[:, 1],
        elev_m=elev,
        obs_z_m=obs_z_m,
        grav_res_mGal=g_vals,
        grav_sigma_mGal=sig_g,
        mag_res_nT=m_vals,
        mag_sigma_nT=sig_m,
        dist_nearest_grav_m=dg,
        dist_nearest_mag_m=dm,
        hotspring_proj_s_m=hs_s,
        hotspring_offset_m=hs_off,
    )
