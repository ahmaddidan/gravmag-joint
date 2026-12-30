"""
Objective & Self-Adaptive Regularization-Parameter Selection:
  1. Decoupled warm-started spectral Morozov discrepancy bisection (chi2 = 1.0)
     for independent gravity & magnetic model-norm weights (lambda_g, lambda_m).
  2. Discrete log-log L-curve maximum-curvature fallback for noiseless (0% noise) resolution tests.
  3. Discrepancy-Guarded Homotopy Continuation (DGHC) for automatic cross-gradient weight
     lambda_cg selection without manual grid search (keeps chi2_g, chi2_m <= chi2_tol).
  4. Full brute-force log-grid trade-off curve sweep for transparent publication verification.
"""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ..inversion.objective import JointInversionProblem
from ..inversion.solvers_cpu import (
    solve_adap_adam_cpu,
    solve_lbfgsb,
    solve_single_modality_lbfgsb,
)


@dataclass
class MorozovResult:
    lambda_g: float
    lambda_m: float
    chi2_g: float
    chi2_m: float
    m_g_uncoupled: np.ndarray
    m_m_uncoupled: np.ndarray
    flag_g: str = "ok"
    flag_m: str = "ok"
    log: list = field(default_factory=list)


def _spectral_lambda_ref(prob: JointInversionProblem, modality: str) -> float:
    """Dimensionless O(NM) spectral ratio tr(Aw^T Aw / N) / tr(R) for auto-bracketing."""
    if modality == "g":
        tr_data = float(np.sum(prob.data_diag_g))
        tr_reg = max(float(np.sum(prob.R_g_diag)), 1e-15)
    else:
        tr_data = float(np.sum(prob.data_diag_m))
        tr_reg = max(float(np.sum(prob.R_m_diag)), 1e-15)
    return max(tr_data / tr_reg, 1e-6)


def _bisect_single_modality(
    prob: JointInversionProblem,
    modality: str,
    target_chi2: float = 1.0,
    rel_tol: float = 0.008,
    max_iter: int = 22,
):
    """Warm-started auto-bracketed log-bisection for one decoupled modality."""
    lam_ref = _spectral_lambda_ref(prob, modality)
    lo = np.log10(lam_ref) - 5.0
    hi = np.log10(lam_ref) + 5.0
    log = []

    def _eval(log_lam, m_warm=None):
        lam = float(10.0**log_lam)
        p_sub = prob.with_weights(lambda_g=lam) if modality == "g" else prob.with_weights(lambda_m=lam)
        m_opt, c2, phi_m, _, _ = solve_single_modality_lbfgsb(p_sub, modality, m0=m_warm)
        return lam, m_opt, c2, phi_m

    # Auto-expand bracket if needed (up to 3 decades)
    lam_lo, m_lo, c_lo, _ = _eval(lo)
    for _ in range(3):
        if c_lo <= target_chi2:
            break
        lo -= 2.0
        lam_lo, m_lo, c_lo, _ = _eval(lo, m_lo)
    log.append({"modality": modality, "stage": "bracket_lo", "lambda": lam_lo, "chi2": c_lo})

    if c_lo > target_chi2:
        return lam_lo, c_lo, m_lo, "underfit_at_min_lambda", log

    lam_hi, m_hi, c_hi, _ = _eval(hi)
    for _ in range(3):
        if c_hi >= target_chi2:
            break
        hi += 2.0
        lam_hi, m_hi, c_hi, _ = _eval(hi, m_hi)
    log.append({"modality": modality, "stage": "bracket_hi", "lambda": lam_hi, "chi2": c_hi})

    if c_hi < target_chi2:
        return lam_hi, c_hi, m_hi, "overfit_at_max_lambda", log

    best_lam, best_c2, best_m = lam_lo, c_lo, m_lo
    best_err = abs(c_lo - target_chi2)
    if abs(c_hi - target_chi2) < best_err:
        best_lam, best_c2, best_m, best_err = lam_hi, c_hi, m_hi, abs(c_hi - target_chi2)

    m_warm = m_hi
    for it in range(1, max_iter + 1):
        mid = 0.5 * (lo + hi)
        lam_m, m_cur, c_m, _ = _eval(mid, m_warm)
        m_warm = m_cur
        log.append({"modality": modality, "stage": f"iter_{it}", "lambda": lam_m, "chi2": c_m})

        err = abs(c_m - target_chi2)
        if err < best_err:
            best_lam, best_c2, best_m, best_err = lam_m, c_m, m_cur, err

        if err <= rel_tol * target_chi2:
            break
        if c_m > target_chi2:
            hi = mid
        else:
            lo = mid

    return best_lam, best_c2, best_m, "ok", log


def morozov_bisection_decoupled(
    base_kwargs: dict,
    target_chi2: float = 1.0,
    rel_tol: float = 0.008,
    max_iter: int = 22,
) -> MorozovResult:
    """
    Simultaneous yet decoupled Morozov discrepancy calibration (lambda_cg = 0).
    Shares all precomputed operators via `JointInversionProblem.with_weights()` and
    always returns the exact best converged iterate (never regressing to bracket midpoint).
    """
    prob0 = JointInversionProblem(**base_kwargs, lambda_g=1.0, lambda_m=1.0, lambda_cg=0.0)
    lg, c2g, mg, fg, log_g = _bisect_single_modality(
        prob0, "g", target_chi2=target_chi2, rel_tol=rel_tol, max_iter=max_iter
    )
    lm, c2m, mm, fm, log_m = _bisect_single_modality(
        prob0, "m", target_chi2=target_chi2, rel_tol=rel_tol, max_iter=max_iter
    )
    return MorozovResult(
        lambda_g=lg, lambda_m=lm, chi2_g=c2g, chi2_m=c2m,
        m_g_uncoupled=mg, m_m_uncoupled=mm, flag_g=fg, flag_m=fm,
        log=log_g + log_m,
    )


def _lcurve_single_modality(prob: JointInversionProblem, modality: str, n_pts: int = 19):
    """Scale-invariant discrete log-log L-curve maximum-curvature selector for noiseless data."""
    lam_ref = _spectral_lambda_ref(prob, modality)
    lams = lam_ref * np.logspace(-5.0, 1.0, n_pts)
    d_phys = prob.d_g if modality == "g" else prob.d_m
    A_phys = prob.A_g if modality == "g" else prob.A_m
    d_norm = max(float(np.linalg.norm(d_phys)), 1e-12)

    xs, ys, sols = [], [], []
    m_warm = None
    for lam in lams[::-1]:
        p_sub = prob.with_weights(lambda_g=float(lam)) if modality == "g" else prob.with_weights(lambda_m=float(lam))
        m_opt, c2, phi_m, _, _ = solve_single_modality_lbfgsb(p_sub, modality, m0=m_warm)
        m_warm = m_opt
        res_norm = float(np.linalg.norm(A_phys @ m_opt - d_phys))
        nrmse = res_norm / d_norm
        xs.append(np.log(max(res_norm, 1e-16)))
        ys.append(np.log(max(phi_m, 1e-16)))
        sols.append((float(lam), m_opt, float(c2), nrmse))
    xs = np.array(xs[::-1])
    ys = np.array(ys[::-1])
    sols = sols[::-1]

    # Discrete Menger curvature on interior points (Hansen, 1992)
    curv = np.full(n_pts, -np.inf)
    for k in range(1, n_pts - 1):
        p1 = np.array([xs[k - 1], ys[k - 1]])
        p2 = np.array([xs[k], ys[k]])
        p3 = np.array([xs[k + 1], ys[k + 1]])
        a = np.linalg.norm(p2 - p1)
        b = np.linalg.norm(p3 - p2)
        c = np.linalg.norm(p3 - p1)
        cross = (p2[0] - p1[0]) * (p3[1] - p2[1]) - (p2[1] - p1[1]) * (p3[0] - p2[0])
        if a * b * c > 1e-15:
            curv[k] = 2.0 * cross / (a * b * c)

    # Scale-invariant relative misfit filter (independent of arbitrary nominal sigma)
    valid = [k for k in range(1, n_pts - 1) if sols[k][3] < 0.02 and curv[k] > 0.0]
    if valid:
        best_k = max(valid, key=lambda k: curv[k])
    else:
        cand = [k for k in range(n_pts) if sols[k][3] <= 0.01]
        best_k = max(cand) if cand else 0
    lam_b, m_b, c2_b, _ = sols[best_k]
    return lam_b, c2_b, m_b, [{"modality": modality, "stage": "lcurve", "lambda": s[0], "chi2": s[2]} for s in sols]


def select_lambda_noiseless_lcurve(base_kwargs: dict) -> MorozovResult:
    """Select regularization on noiseless (0% noise) synthetic benchmarks via discrete L-curve."""
    prob0 = JointInversionProblem(**base_kwargs, lambda_g=1.0, lambda_m=1.0, lambda_cg=0.0)
    lg, c2g, mg, log_g = _lcurve_single_modality(prob0, "g")
    lm, c2m, mm, log_m = _lcurve_single_modality(prob0, "m")
    return MorozovResult(
        lambda_g=lg,
        lambda_m=lm,
        chi2_g=c2g,
        chi2_m=c2m,
        m_g_uncoupled=mg,
        m_m_uncoupled=mm,
        flag_g="lcurve_noiseless",
        flag_m="lcurve_noiseless",
        log=log_g + log_m,
    )


def select_lambda_cg_dghc(
    prob_base: JointInversionProblem,
    m_uncoupled: np.ndarray,
    chi2_tol: float = 1.10,
    ramp_factor: float = 2.5,
    max_ramp_steps: int = 12,
    bisect_steps: int = 3,
    solver_fn=None,
):
    """
    Discrepancy-Guarded Homotopy Continuation (DGHC) for self-adaptive lambda_cg selection.

    Phase A (Multiplicative Warm-Started Ramp):
      Starts from scale-aware lambda_cg^(1) = clip(0.02*(Phi_dg+Phi_dm)/Phi_cg(m^(0)), 0.05, 50.0)
      and ramps by `ramp_factor` while max(chi2_g, chi2_m) <= chi2_tol.
    Phase B (Warm-Started Log-Bisection + Guarded Polish):
      Once chi2_tol is breached, bisects [log10(lam_lo), log10(lam_hi)] for `bisect_steps`
      steps, polishes to tight stationarity, and verifies max(chi2_g, chi2_m) <= chi2_tol.

    Returns (lambda_cg_star, best_admissible_result, trace_dataframe).
    """
    if solver_fn is None:
        solver_fn = solve_adap_adam_cpu

    _, _, info0 = prob_base.objective_and_grad(m_uncoupled, lambda_cg_override=1.0, return_breakdown=True)
    phi_d0 = info0["phi_dg"] + info0["phi_dm"]
    phi_cg0 = max(info0["phi_cg"], 1e-8)
    lcg_cur = float(np.clip(0.02 * phi_d0 / phi_cg0, 0.5, 50.0))

    trace = []
    lam_lo, m_lo = 0.0, m_uncoupled.copy()
    lam_hi = None
    prev_tau = info0["tau_hat_rms"]
    sat_count = 0

    # Phase A: Warm-started multiplicative ramp
    for step in range(1, max_ramp_steps + 1):
        p_k = prob_base.with_weights(lambda_cg=lcg_cur)
        res_k = solver_fn(p_k, m0=m_lo, max_iters=300, pg_tol=5e-5, solver_label="AdaP-ADAM (DGHC)")
        fm = res_k.final_metrics
        c_max = max(fm["chi2_g"], fm["chi2_m"])
        admissible = c_max <= chi2_tol
        rel_tau_gain = (prev_tau - fm["tau_hat_rms"]) / max(prev_tau, 1e-6)
        trace.append({
            "phase": "ramp",
            "step": step,
            "lambda_cg": lcg_cur,
            "chi2_g": fm["chi2_g"],
            "chi2_m": fm["chi2_m"],
            "tau_hat_rms": fm["tau_hat_rms"],
            "phi_total": fm["phi_total"],
            "admissible": admissible,
        })

        if admissible:
            lam_lo = lcg_cur
            m_lo = np.concatenate([res_k.m_g, res_k.m_m])
            if fm["tau_hat_rms"] < 0.01 or rel_tau_gain < 0.02:
                sat_count += 1
            else:
                sat_count = 0
            prev_tau = fm["tau_hat_rms"]
            if sat_count >= 2 or lcg_cur >= 5000.0:
                break
            lcg_cur *= ramp_factor
        else:
            lam_hi = lcg_cur
            break

    # If initial step already exceeded chi2_tol, back off geometrically to bracket an admissible lam_lo
    if lam_hi is not None and lam_lo == 0.0:
        lcg_try = 0.25 * lam_hi
        for b_step in range(1, 5):
            p_m = prob_base.with_weights(lambda_cg=lcg_try)
            res_m = solver_fn(p_m, m0=m_uncoupled, max_iters=300, pg_tol=5e-5, solver_label="AdaP-ADAM (DGHC)")
            fm = res_m.final_metrics
            admissible = max(fm["chi2_g"], fm["chi2_m"]) <= chi2_tol
            trace.append({
                "phase": "backoff",
                "step": b_step,
                "lambda_cg": lcg_try,
                "chi2_g": fm["chi2_g"],
                "chi2_m": fm["chi2_m"],
                "tau_hat_rms": fm["tau_hat_rms"],
                "phi_total": fm["phi_total"],
                "admissible": admissible,
            })
            if admissible:
                lam_lo = lcg_try
                m_lo = np.concatenate([res_m.m_g, res_m.m_m])
                break
            lam_hi = lcg_try
            lcg_try *= 0.25

    # Phase B: Warm-started log-bisection between admissible lam_lo and inadmissible lam_hi
    if lam_hi is not None and lam_lo > 0.0:
        log_lo, log_hi = np.log10(lam_lo), np.log10(lam_hi)
        for b_step in range(1, bisect_steps + 1):
            if (log_hi - log_lo) < 0.08:
                break
            log_mid = 0.5 * (log_lo + log_hi)
            lcg_mid = float(10.0**log_mid)
            p_m = prob_base.with_weights(lambda_cg=lcg_mid)
            res_m = solver_fn(p_m, m0=m_lo, max_iters=300, pg_tol=5e-5, solver_label="AdaP-ADAM (DGHC)")
            fm = res_m.final_metrics
            c_max = max(fm["chi2_g"], fm["chi2_m"])
            admissible = c_max <= chi2_tol
            trace.append({
                "phase": "bisect",
                "step": b_step,
                "lambda_cg": lcg_mid,
                "chi2_g": fm["chi2_g"],
                "chi2_m": fm["chi2_m"],
                "tau_hat_rms": fm["tau_hat_rms"],
                "phi_total": fm["phi_total"],
                "admissible": admissible,
            })
            if admissible:
                log_lo = log_mid
                lam_lo = lcg_mid
                m_lo = np.concatenate([res_m.m_g, res_m.m_m])
                if c_max >= chi2_tol - 0.015:
                    break
            else:
                log_hi = log_mid

    # Final tight polish at selected lam_lo, with post-polish discrepancy guard
    for _ in range(3):
        p_final = prob_base.with_weights(lambda_cg=lam_lo)
        res_final = solver_fn(p_final, m0=m_lo, max_iters=700, pg_tol=1e-6, solver_label="SA-AdaP-CG (Proposed)")
        fm_fin = res_final.final_metrics
        if lam_lo <= 0.0 or max(fm_fin["chi2_g"], fm_fin["chi2_m"]) <= chi2_tol:
            break
        lam_lo *= 0.80
        m_lo = np.concatenate([res_final.m_g, res_final.m_m])

    return float(lam_lo), res_final, pd.DataFrame(trace)


def sweep_lambda_cg_tradeoff(
    prob_base: JointInversionProblem,
    grid: tuple = (1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0, 3000.0),
    chi2_tol: float = 1.10,
    m0_init: np.ndarray = None,
) -> pd.DataFrame:
    """Reference warm-started deterministic L-BFGS-B trade-off curve for independent validation of DGHC."""
    rows = []
    m_warm = m0_init
    for lcg in grid:
        p_k = prob_base.with_weights(lambda_cg=float(lcg))
        r = solve_lbfgsb(p_k, m0=m_warm, continuation_stages=None)
        m_warm = np.concatenate([r.m_g, r.m_m])
        fm = r.final_metrics
        rows.append({
            "lambda_cg": float(lcg),
            "chi2_g": fm["chi2_g"],
            "chi2_m": fm["chi2_m"],
            "tau_hat_rms": fm["tau_hat_rms"],
            "phi_total": fm["phi_total"],
            "admissible": (fm["chi2_g"] <= chi2_tol) and (fm["chi2_m"] <= chi2_tol),
        })
    return pd.DataFrame(rows)
