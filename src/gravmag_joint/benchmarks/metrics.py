"""
Quantitative Evaluation Metrics for Synthetic & Field Joint Inversion:
  - Data fit: RMSE, NRMSE (%), R^2, reduced chi^2
  - Model recovery: Model RMSE, Relative L2 Error (%), Pearson r, 2D SSIM
  - Structural coupling: Locally normalized cross-gradient RMS tau_hat
  - Petrophysical clustering: Silhouette score in standardized (Delta_rho, Delta_chi) space
  - Non-coincident safeguard: Ghost-artifact leakage ratios (Model 4)
"""
import numpy as np
from scipy.ndimage import uniform_filter

from ..mesh import Mesh2D


def data_fit_metrics(d_obs: np.ndarray, d_pred: np.ndarray, sigma: np.ndarray) -> dict:
    d_obs = np.asarray(d_obs, float)
    d_pred = np.asarray(d_pred, float)
    sig = np.asarray(sigma, float)
    res = d_pred - d_obs
    rmse = float(np.sqrt(np.mean(res**2)))
    ptp = max(float(np.ptp(d_obs)), 1e-12)
    ss_tot = max(float(np.sum((d_obs - np.mean(d_obs)) ** 2)), 1e-12)
    r2 = float(1.0 - np.sum(res**2) / ss_tot)
    chi2 = float(np.mean((res / np.maximum(sig, 1e-12)) ** 2))
    return {"rmse": rmse, "nrmse_pct": 100.0 * rmse / ptp, "r2": r2, "chi2_red": chi2}


def ssim_2d(img_true: np.ndarray, img_rec: np.ndarray, win_size: int = 5) -> float:
    x = np.asarray(img_true, dtype=np.float64)
    y = np.asarray(img_rec, dtype=np.float64)
    lo = min(float(np.min(x)), float(np.min(y)))
    hi = max(float(np.max(x)), float(np.max(y)))
    L = hi - lo
    if L < 1e-12:
        return 1.0 if np.allclose(x, y, atol=1e-12) else 0.0

    # Shift & scale both fields onto a shared [0, 1] dynamic range so SSIM is
    # invariant to physical units and avoids signed luminance*covariance cancellation.
    xn = (x - lo) / L
    yn = (y - lo) / L
    c1, c2 = 0.01**2, 0.03**2

    mu_x = uniform_filter(xn, size=win_size, mode="nearest")
    mu_y = uniform_filter(yn, size=win_size, mode="nearest")
    sig_x2 = np.maximum(uniform_filter(xn * xn, size=win_size, mode="nearest") - mu_x**2, 0.0)
    sig_y2 = np.maximum(uniform_filter(yn * yn, size=win_size, mode="nearest") - mu_y**2, 0.0)
    sig_xy = uniform_filter(xn * yn, size=win_size, mode="nearest") - mu_x * mu_y

    num = (2.0 * mu_x * mu_y + c1) * (2.0 * sig_xy + c2)
    den = (mu_x**2 + mu_y**2 + c1) * (sig_x2 + sig_y2 + c2)
    return float(np.mean(num / den))


def model_recovery_metrics(m_true: np.ndarray, m_rec: np.ndarray, mesh: Mesh2D) -> dict:
    mt = np.asarray(m_true, float)
    mr = np.asarray(m_rec, float)
    rmse = float(np.sqrt(np.mean((mr - mt) ** 2)))
    rel_l2 = 100.0 * float(np.linalg.norm(mr - mt) / max(np.linalg.norm(mt), 1e-12))
    if np.std(mt) < 1e-12 or np.std(mr) < 1e-12:
        pearson = 0.0
    else:
        pearson = float(np.corrcoef(mt, mr)[0, 1])
    ssim = ssim_2d(mesh.reshape_2d(mt), mesh.reshape_2d(mr))
    return {"model_rmse": rmse, "rel_l2_pct": rel_l2, "pearson_r": pearson, "ssim": ssim}


def petrophysical_silhouette(
    m_g: np.ndarray,
    m_m: np.ndarray,
    unit_labels: np.ndarray,
    exclude_background: bool = True,
) -> float:
    labels = np.asarray(unit_labels, dtype=int)
    mask = (labels > 0) if exclude_background else np.ones_like(labels, dtype=bool)
    uniq = np.unique(labels[mask])
    if len(uniq) < 2:
        return float("nan")

    xg = m_g[mask]
    xm = m_m[mask]
    pts = np.column_stack([
        (xg - np.mean(xg)) / max(np.std(xg), 1e-12),
        (xm - np.mean(xm)) / max(np.std(xm), 1e-12),
    ])
    lab = labels[mask]

    n = len(lab)
    dmat = np.hypot(pts[:, 0:1] - pts[None, :, 0], pts[:, 1:2] - pts[None, :, 1])
    s_vals = np.zeros(n)
    for i in range(n):
        same = lab == lab[i]
        n_same = int(np.sum(same))
        if n_same <= 1:
            # Singleton cluster has silhouette 0 by definition (Rousseeuw, 1987)
            s_vals[i] = 0.0
            continue
        a_i = float(np.sum(dmat[i, same]) / (n_same - 1))
        b_i = np.inf
        for u in uniq:
            if u != lab[i]:
                b_i = min(b_i, float(np.mean(dmat[i, lab == u])))
        s_vals[i] = (b_i - a_i) / max(a_i, b_i, 1e-12)
    return float(np.mean(s_vals))


def noncoincident_leakage_metrics(
    m_g: np.ndarray,
    m_m: np.ndarray,
    rho_true: np.ndarray,
    chi_true: np.ndarray,
) -> dict:
    """
    Quantify structural ghost-artifact leakage on non-coincident bodies (Model 4 safeguard):
      - chi_in_grav_only_ratio: RMS(|Delta_chi|) inside gravity-only body divided by RMS(|Delta_chi|)
        inside true magnetic bodies. Smaller -> zero false magnetic clone!
      - rho_in_mag_only_ratio:  RMS(|Delta_rho|) inside magnetic-only body divided by RMS(|Delta_rho|)
        inside true gravity bodies. Smaller -> zero false density clone!
    """
    has_g = np.abs(rho_true) > 1e-12
    has_m = np.abs(chi_true) > 1e-12
    grav_only = has_g & (~has_m)
    mag_only = has_m & (~has_g)

    rms_chi_true = float(np.sqrt(np.mean(m_m[has_m] ** 2))) if np.any(has_m) else 1e-12
    rms_rho_true = float(np.sqrt(np.mean(m_g[has_g] ** 2))) if np.any(has_g) else 1e-12

    chi_leak = float(np.sqrt(np.mean(m_m[grav_only] ** 2))) if np.any(grav_only) else 0.0
    rho_leak = float(np.sqrt(np.mean(m_g[mag_only] ** 2))) if np.any(mag_only) else 0.0

    return {
        "chi_in_grav_only_rms": chi_leak,
        "chi_in_grav_only_ratio": chi_leak / max(rms_chi_true, 1e-12),
        "rho_in_mag_only_rms": rho_leak,
        "rho_in_mag_only_ratio": rho_leak / max(rms_rho_true, 1e-12),
    }
