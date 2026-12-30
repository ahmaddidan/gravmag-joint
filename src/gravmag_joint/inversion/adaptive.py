"""
End-to-End Self-Adaptive Cross-Gradient Joint Inversion Framework (SA-AdaP-CG).

Eliminates ALL manual parameter tuning (beta, lambda_g, lambda_m, lambda_cg, lr_g, lr_m, eps)
using four coupled, deterministic stages:
  Stage 1: Noise-normalized sensitivity depth weighting (Li & Oldenburg, 2000).
  Stage 2: Decoupled warm-started Morozov discrepancy calibration (or L-curve if noiseless)
           + contrast-adaptive cross-gradient gradient-scale stabilizers (eps_g, eps_m).
  Stage 3: Discrepancy-Guarded Homotopy Continuation (DGHC) automatically adapting lambda_cg
           until max(chi2_g, chi2_m) approaches chi2_tol (default 1.10).
  Stage 4: Curvature-preconditioned AdaP-ADAM (CPU or zero-sync PyTorch GPU T4) with exact O(M)
           cross-gradient Gauss-Newton diagonal preconditioning and homotopy continuation.
"""
import time
import numpy as np
import pandas as pd

from ..mesh import Mesh2D
from ..regularization.depth_weighting import sensitivity_depth_weight
from ..regularization.selection import (
    morozov_bisection_decoupled,
    select_lambda_noiseless_lcurve,
    select_lambda_cg_dghc,
)
from .objective import JointInversionProblem
from .result import AdaptiveInversionResult
from .solvers_cpu import finalize_result, solve_adap_adam_cpu
from .solvers_torch import TORCH_AVAILABLE, resolve_torch_device, solve_adap_adam_torch


def run_self_adaptive_joint_inversion(
    mesh: Mesh2D,
    A_g: np.ndarray,
    d_g: np.ndarray,
    sigma_g,
    A_m: np.ndarray,
    d_m: np.ndarray,
    sigma_m,
    chi2_tol: float = 1.10,
    target_chi2: float = 1.0,
    noiseless: bool = False,
    rho_bounds: tuple = (-0.60, 0.60),
    chi_bounds: tuple = (-0.050, 0.080),
    alpha_s: float = 0.05,
    alpha_x: float = 1.0,
    alpha_z: float = 1.0,
    device: str = "auto",
    use_float64: bool = True,
) -> AdaptiveInversionResult:
    """
    Execute the complete SA-AdaP-CG self-adaptive 2D gravity-magnetic joint inversion.
    """
    t_total0 = time.perf_counter()

    sig_g = np.asarray(sigma_g, dtype=np.float64)
    sig_m = np.asarray(sigma_m, dtype=np.float64)
    inv_sig_g = 1.0 / np.maximum(sig_g, 1e-12)
    inv_sig_m = 1.0 / np.maximum(sig_m, 1e-12)

    # Stage 1: Adaptive noise-normalized sensitivity depth weighting (Li & Oldenburg, 2000)
    w_zg = sensitivity_depth_weight(A_g, inv_sig_g, gamma=0.5)
    w_zm = sensitivity_depth_weight(A_m, inv_sig_m, gamma=0.5)

    base_kwargs = dict(
        mesh=mesh, A_g=A_g, d_g=d_g, sigma_g=sig_g,
        A_m=A_m, d_m=d_m, sigma_m=sig_m,
        w_zg=w_zg, w_zm=w_zm,
        alpha_s=alpha_s, alpha_x=alpha_x, alpha_z=alpha_z,
        rho_bounds=rho_bounds, chi_bounds=chi_bounds,
    )

    # Stage 2: Decoupled Morozov discrepancy calibration (or L-curve if noiseless)
    t_unc0 = time.perf_counter()
    if noiseless:
        mor = select_lambda_noiseless_lcurve(base_kwargs)
        eff_chi2_tol = min(chi2_tol, max(mor.chi2_g, mor.chi2_m) + 0.05)
    else:
        mor = morozov_bisection_decoupled(base_kwargs, target_chi2=target_chi2)
        eff_chi2_tol = max(chi2_tol, max(mor.chi2_g, mor.chi2_m) + 0.05)
    unc_sec = time.perf_counter() - t_unc0

    m_unc = np.concatenate([mor.m_g_uncoupled, mor.m_m_uncoupled])
    prob_unc = JointInversionProblem(**base_kwargs, lambda_g=mor.lambda_g, lambda_m=mor.lambda_m, lambda_cg=0.0)

    # Contrast-adaptive cross-gradient gradient-scale stabilizers fixed from uncoupled model m^(0)
    h_char = np.sqrt(mesh.dx_mean * mesh.dz_mean)
    g_grad_norm = np.hypot(prob_unc.Dx @ mor.m_g_uncoupled, prob_unc.Dz @ mor.m_g_uncoupled)
    m_grad_norm = np.hypot(prob_unc.Dx @ mor.m_m_uncoupled, prob_unc.Dz @ mor.m_m_uncoupled)
    eps_g = max(0.30 * float(np.sqrt(np.mean(g_grad_norm**2))), 1e-3 * prob_unc.rho_ref_scale / h_char)
    eps_m = max(0.30 * float(np.sqrt(np.mean(m_grad_norm**2))), 1e-3 * prob_unc.chi_ref_scale / h_char)

    prob_adapted = prob_unc.with_weights(eps_g=eps_g, eps_m=eps_m)
    unc_label = "Uncoupled (L-Curve)" if noiseless else "Uncoupled (Morozov)"
    res_unc = finalize_result(prob_adapted, unc_label, m_unc, {}, unc_sec, len(mor.log), True, lambda_cg_eval=0.0)

    # Choose backend solver for Stage 3 & 4
    resolved_dev = resolve_torch_device(device) if (device != "cpu" and TORCH_AVAILABLE) else "cpu"
    if resolved_dev != "cpu":
        def _solver_fn(prob, **kw):
            return solve_adap_adam_torch(prob, device=resolved_dev, use_float64=use_float64, **kw)
    else:
        _solver_fn = solve_adap_adam_cpu

    # Stage 3 & 4: Discrepancy-Guarded Homotopy Continuation (DGHC) + AdaP-ADAM
    lcg_star, res_joint, dghc_df = select_lambda_cg_dghc(
        prob_adapted, m_unc, chi2_tol=eff_chi2_tol, solver_fn=_solver_fn
    )
    total_sec = time.perf_counter() - t_total0

    return AdaptiveInversionResult(
        lambda_g=mor.lambda_g,
        lambda_m=mor.lambda_m,
        lambda_cg=lcg_star,
        eps_g=eps_g,
        eps_m=eps_m,
        chi2_tol=eff_chi2_tol,
        flag_g=mor.flag_g,
        flag_m=mor.flag_m,
        uncoupled_result=res_unc,
        joint_result=res_joint,
        dghc_trace=dghc_df,
        morozov_log=pd.DataFrame(mor.log),
        total_runtime_sec=total_sec,
    )
