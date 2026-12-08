"""Quantitative evaluation metrics for 2D gravity-magnetic inversions."""

from __future__ import annotations

from typing import Dict

import numpy as np
import scipy.sparse as sp

from .operators import cross_gradient_2d


def pearson_corr(a: np.ndarray, b: np.ndarray) -> float:
    a_flat = np.asarray(a, dtype=float).ravel()
    b_flat = np.asarray(b, dtype=float).ravel()
    sa, sb = np.std(a_flat), np.std(b_flat)
    if sa < 1.0e-15 or sb < 1.0e-15:
        return 0.0
    return float(np.corrcoef(a_flat, b_flat)[0, 1])


def anomaly_iou(
    m_true: np.ndarray,
    m_est: np.ndarray,
    thresh_ratio: float = 0.30,
) -> float:
    """Intersection-over-Union (Jaccard index) of recovered anomalous body support."""
    t_abs = np.abs(m_true.ravel())
    e_abs = np.abs(m_est.ravel())
    peak_t = float(np.max(t_abs))
    if peak_t < 1.0e-15:
        return 1.0 if float(np.max(e_abs)) < 1.0e-15 else 0.0
    mask_t = t_abs >= thresh_ratio * peak_t
    mask_e = e_abs >= thresh_ratio * max(float(np.max(e_abs)), 1.0e-15)
    union = int(np.sum(mask_t | mask_e))
    if union == 0:
        return 0.0
    return float(np.sum(mask_t & mask_e)) / float(union)


def evaluate_inversion(
    method_name: str,
    scenario_name: str,
    inc_deg: float,
    rho_true: np.ndarray,
    sus_true: np.ndarray,
    rho_est: np.ndarray,
    sus_est: np.ndarray,
    dg_obs: np.ndarray,
    dm_obs: np.ndarray,
    dg_calc: np.ndarray,
    dm_calc: np.ndarray,
    sigma_g: float,
    sigma_m: float,
    rho_scale: float,
    sus_scale: float,
    dx_op: sp.csr_matrix,
    dz_op: sp.csr_matrix,
    runtime_s: float,
    n_iter: int,
) -> Dict[str, float | str | int]:
    """Compute data-space, model-space, structural-coupling, and runtime metrics."""
    rg = dg_obs - dg_calc
    rm = dm_obs - dm_calc
    t_norm = cross_gradient_2d(
        rho_est.ravel() / rho_scale,
        sus_est.ravel() / sus_scale,
        dx_op,
        dz_op,
    )
    # Cosine alignment |cos(theta)| weighted by gradient magnitude product
    gx, gz = dx_op @ (rho_est.ravel() / rho_scale), dz_op @ (rho_est.ravel() / rho_scale)
    mx, mz = dx_op @ (sus_est.ravel() / sus_scale), dz_op @ (sus_est.ravel() / sus_scale)
    mag_prod = np.sqrt((gx * gx + gz * gz) * (mx * mx + mz * mz))
    active = mag_prod > 1.0e-4
    if np.any(active):
        cos_align = float(
            np.sum(np.abs(gx[active] * mx[active] + gz[active] * mz[active]))
            / np.sum(mag_prod[active])
        )
    else:
        cos_align = 1.0

    return {
        "scenario": scenario_name,
        "inc_deg": inc_deg,
        "method": method_name,
        "rms_g_mgal": float(np.sqrt(np.mean(rg * rg))),
        "rms_m_nt": float(np.sqrt(np.mean(rm * rm))),
        "nrms_g": float(np.sqrt(np.mean((rg / sigma_g) ** 2))),
        "nrms_m": float(np.sqrt(np.mean((rm / sigma_m) ** 2))),
        "corr_rho": pearson_corr(rho_true, rho_est),
        "corr_sus": pearson_corr(sus_true, sus_est),
        "rmse_rho": float(np.sqrt(np.mean((rho_true.ravel() - rho_est.ravel()) ** 2))),
        "rmse_sus": float(np.sqrt(np.mean((sus_true.ravel() - sus_est.ravel()) ** 2))),
        "iou_rho": anomaly_iou(rho_true, rho_est, 0.30),
        "iou_sus": anomaly_iou(sus_true, sus_est, 0.30),
        "cg_norm": float(np.linalg.norm(t_norm)),
        "cg_align": cos_align,
        "runtime_s": float(runtime_s),
        "n_iter": int(n_iter),
    }


def format_metrics_row(m: Dict[str, float | str | int]) -> str:
    return (
        f"{m['method']:<24s} | nRMS(g/m)={m['nrms_g']:.2f}/{m['nrms_m']:.2f} | "
        f"r(rho/sus)={m['corr_rho']:.3f}/{m['corr_sus']:.3f} | "
        f"IoU={m['iou_rho']:.2f}/{m['iou_sus']:.2f} | "
        f"||t||={m['cg_norm']:.4f} | align={m['cg_align']:.3f} | "
        f"t={m['runtime_s']:.2f}s ({m['n_iter']} it)"
    )
