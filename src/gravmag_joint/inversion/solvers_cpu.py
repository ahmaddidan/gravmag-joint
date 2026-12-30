"""
CPU Optimization Solvers for Fair Multi-Algorithm Benchmarking:
  1. Single-Modality & Coupled Jacobi L-BFGS-B (cached callback eval, deterministic reference)
  2. Standard ADAM — supports both 1-LR direct Junian (2026) extension & Dual-LR manual baseline
  3. AdaP-ADAM (PROPOSED): Stage-wise cross-gradient-inclusive Gauss-Newton diagonal preconditioning +
     smooth curvature-damped denominator sqrt(v_hat + eps_curv^2) + 3-stage homotopy continuation
     with cosine annealing and non-monotone plateau backoff
  4. GN-FISTA (Supervisor GravMag-Join reference): Outer cross-gradient Gauss-Newton linearization
     + inner projected FISTA with spectral Lipschitz step
"""
import time

import numpy as np
from scipy.optimize import minimize

from ..regularization.cross_gradient import _cg_partials, cross_gradient_value_and_grad
from .objective import JointInversionProblem
from .result import InversionResult


def _projected_grad_norm(x: np.ndarray, g: np.ndarray, lb: np.ndarray, ub: np.ndarray) -> float:
    pg = np.clip(x - g, lb, ub) - x
    return float(np.linalg.norm(pg) / np.sqrt(len(x)))


def finalize_result(
    prob: JointInversionProblem,
    name: str,
    m_all: np.ndarray,
    history: dict,
    runtime_sec: float,
    n_iters: int,
    converged: bool,
    setup_time_sec: float = 0.0,
    lambda_cg_eval: float = None,
) -> InversionResult:
    m_g, m_m = prob.split(m_all)
    lcg_eval = prob.lambda_cg if lambda_cg_eval is None else float(lambda_cg_eval)
    _, _, info = prob.objective_and_grad(m_all, lambda_cg_override=lcg_eval, return_breakdown=True)
    phi_cg_eval, _, _, tau_hat = cross_gradient_value_and_grad(
        m_g, m_m, prob.Dx, prob.Dz, prob.eps_g, prob.eps_m, normalized=prob.cg_normalized
    )
    info["phi_cg_eval"] = phi_cg_eval
    info["tau_hat_rms"] = float(np.sqrt(np.mean(tau_hat * tau_hat)))
    return InversionResult(
        solver_name=name,
        m_g=m_g.copy(),
        m_m=m_m.copy(),
        d_g_pred=prob.A_g @ m_g,
        d_m_pred=prob.A_m @ m_m,
        history=history,
        final_metrics=info,
        runtime_sec=float(runtime_sec),
        setup_time_sec=float(setup_time_sec),
        n_iters=int(n_iters),
        converged=bool(converged),
    )


def solve_single_modality_lbfgsb(
    prob: JointInversionProblem,
    modality: str,
    m0: np.ndarray = None,
    maxiter: int = 400,
    ftol: float = 1e-13,
    gtol: float = 1e-9,
):
    """Fast M-variable Jacobi-preconditioned L-BFGS-B solve for one decoupled modality ('g' or 'm')."""
    if modality == "g":
        D = prob.D_g
        lb, ub = prob.lb[: prob.M], prob.ub[: prob.M]
    elif modality == "m":
        D = prob.D_m
        lb, ub = prob.lb[prob.M :], prob.ub[prob.M :]
    else:
        raise ValueError(f"Unknown modality: {modality}")

    p_lb, p_ub = lb / D, ub / D
    p0 = np.zeros(prob.M, dtype=np.float64) if m0 is None else np.clip(m0 / D, p_lb, p_ub)
    bounds = list(zip(p_lb, p_ub, strict=True))

    def _fun(pk):
        mk = D * pk
        phi, gm, _, _ = prob.objective_and_grad_single(modality, mk)
        return phi, D * gm

    res = minimize(
        _fun,
        p0,
        method="L-BFGS-B",
        jac=True,
        bounds=bounds,
        options={"maxiter": maxiter, "ftol": ftol, "gtol": gtol, "maxcor": 20},
    )
    m_opt = np.clip(D * res.x, lb, ub)
    phi, _, chi2, phi_m = prob.objective_and_grad_single(modality, m_opt)
    return m_opt, float(chi2), float(phi_m), float(phi), bool(res.success)


def solve_lbfgsb(
    prob: JointInversionProblem,
    m0: np.ndarray | None = None,
    continuation_stages: tuple | None = (0.05, 0.25, 1.0),
    maxiter_per_stage: tuple = (150, 200, 1000),
    ftol: float = 1e-11,
    gtol: float = 1e-6,
    solver_label: str = "Jacobi L-BFGS-B",
) -> InversionResult:
    """
    Deterministic Gauss-Newton diagonally preconditioned L-BFGS-B with optional
    homotopy continuation and cached callback evaluation.
    """
    t0 = time.perf_counter()
    m_cur = np.zeros(2 * prob.M, dtype=np.float64) if m0 is None else np.clip(m0.copy(), prob.lb, prob.ub)

    if prob.lambda_cg <= 0.0 or continuation_stages is None:
        stages = (1.0 if prob.lambda_cg > 0.0 else 0.0,)
        iters_stage = (sum(maxiter_per_stage),)
    else:
        stages = continuation_stages
        iters_stage = maxiter_per_stage

    hist = {
        "iter": [],
        "time_sec": [],
        "stage": [],
        "phi_total": [],
        "phi_dg": [],
        "phi_dm": [],
        "phi_cg": [],
        "pg_norm": [],
    }
    it_counter = [0]
    converged_final = False

    for s_idx, (frac, maxit) in enumerate(zip(stages, iters_stage, strict=True), start=1):
        lcg = frac * prob.lambda_cg
        D = prob.build_gn_preconditioner(m_cur, lambda_cg_override=lcg)
        p_lb = prob.lb / D
        p_ub = prob.ub / D
        p = np.clip(m_cur / D, p_lb, p_ub)
        bounds = list(zip(p_lb, p_ub, strict=True))
        cache = {"p": None, "phi": None, "gp": None, "info": None}

        def _fun(pk, _D=D, _lcg=lcg, _cache=cache):
            mk = _D * pk
            phi, gm, info = prob.objective_and_grad(mk, lambda_cg_override=_lcg, return_breakdown=True)
            gp = _D * gm
            _cache["p"] = pk.copy()
            _cache["phi"] = phi
            _cache["gp"] = gp
            _cache["info"] = info
            return phi, gp

        def _cb(pk, _D=D, _lcg=lcg, _cache=cache, _s_idx=s_idx, _p_lb=p_lb, _p_ub=p_ub):
            it_counter[0] += 1
            if _cache["p"] is not None and np.array_equal(pk, _cache["p"]):
                phi, gp, info = _cache["phi"], _cache["gp"], _cache["info"]
            else:
                mk = _D * pk
                phi, gm, info = prob.objective_and_grad(mk, lambda_cg_override=_lcg, return_breakdown=True)
                gp = _D * gm
            hist["iter"].append(it_counter[0])
            hist["time_sec"].append(time.perf_counter() - t0)
            hist["stage"].append(_s_idx)
            hist["phi_total"].append(phi)
            hist["phi_dg"].append(info["phi_dg"])
            hist["phi_dm"].append(info["phi_dm"])
            hist["phi_cg"].append(info["phi_cg"])
            hist["pg_norm"].append(_projected_grad_norm(pk, gp, _p_lb, _p_ub))

        res = minimize(
            _fun,
            p,
            method="L-BFGS-B",
            jac=True,
            bounds=bounds,
            callback=_cb,
            options={"maxiter": int(maxit), "ftol": ftol, "gtol": gtol, "maxcor": 20},
        )
        m_cur = np.clip(D * res.x, prob.lb, prob.ub)
        if s_idx == len(stages):
            converged_final = bool(res.success)

    elapsed = time.perf_counter() - t0
    return finalize_result(prob, solver_label, m_cur, hist, elapsed, it_counter[0], converged_final)


def solve_standard_adam_cpu(
    prob: JointInversionProblem,
    m0: np.ndarray = None,
    lr_g: float = 0.005,
    lr_m: float = 0.005,
    max_iters: int = 1200,
    beta1: float = 0.9,
    beta2: float = 0.999,
    eps: float = 1e-8,
    tol_rel: float = 1e-7,
    pg_tol: float = 1e-4,
    patience: int = 35,
    solver_label: str = "Standard ADAM (1-LR)",
) -> InversionResult:
    """
    Standard Kingma & Ba (2015) ADAM applied directly in physical coordinates (m_g, m_m).
    - Single scalar lr (lr_g == lr_m): direct physical-space extension of Junian (2026) ADAMGRAV.
    - Dual-LR (lr_g != lr_m): manually modality-scaled baseline.
    """
    t0 = time.perf_counter()
    m = np.zeros(2 * prob.M, dtype=np.float64) if m0 is None else np.clip(m0.copy(), prob.lb, prob.ub)
    lr_vec = np.concatenate([np.full(prob.M, float(lr_g)), np.full(prob.M, float(lr_m))])

    mt = np.zeros_like(m)
    vt = np.zeros_like(m)
    hist = {
        "iter": [],
        "time_sec": [],
        "stage": [],
        "phi_total": [],
        "phi_dg": [],
        "phi_dm": [],
        "phi_cg": [],
        "pg_norm": [],
    }

    best_phi = np.inf
    best_m = m.copy()
    stale = 0
    converged = False
    t_used = 0

    for t in range(1, int(max_iters) + 1):
        t_used = t
        phi, g, info = prob.objective_and_grad(m, return_breakdown=True)
        if phi < best_phi:
            if np.isfinite(best_phi) and (best_phi - phi) / max(abs(best_phi), 1e-12) < tol_rel:
                stale += 1
            else:
                stale = 0
            best_phi = phi
            best_m = m.copy()
        else:
            stale += 1

        pgn = _projected_grad_norm(m, g, prob.lb, prob.ub)
        if t == 1 or t % 10 == 0 or t == max_iters:
            hist["iter"].append(t)
            hist["time_sec"].append(time.perf_counter() - t0)
            hist["stage"].append(1)
            hist["phi_total"].append(phi)
            hist["phi_dg"].append(info["phi_dg"])
            hist["phi_dm"].append(info["phi_dm"])
            hist["phi_cg"].append(info["phi_cg"])
            hist["pg_norm"].append(pgn)

        if t >= 60 and stale >= patience and pgn < pg_tol:
            converged = True
            break

        cos_scale = 0.10 + 0.90 * 0.5 * (1.0 + np.cos(np.pi * (t - 1) / max(int(max_iters), 1)))
        mt = beta1 * mt + (1.0 - beta1) * g
        vt = beta2 * vt + (1.0 - beta2) * (g * g)
        m_hat = mt / (1.0 - beta1**t)
        v_hat = vt / (1.0 - beta2**t)
        m = np.clip(m - (lr_vec * cos_scale) * m_hat / (np.sqrt(v_hat) + eps), prob.lb, prob.ub)

    elapsed = time.perf_counter() - t0
    return finalize_result(prob, solver_label, best_m, hist, elapsed, t_used, converged)


def _resolve_adap_schedule(
    lcg: float,
    m0: np.ndarray,
    continuation_stages,
    iters_per_stage: tuple,
    max_iters: int = None,
):
    """Resolve continuation stages and per-stage iteration budgets identically for CPU & PyTorch."""
    single_stage = (lcg <= 0.0) or (continuation_stages is None) or (m0 is not None)
    if single_stage:
        st_list = (1.0 if lcg > 0.0 else 0.0,)
        if max_iters is not None:
            it_list = (int(max_iters),)
        else:
            it_list = (800 if m0 is not None else int(iters_per_stage[-1]),)
        return st_list, it_list

    st_list = tuple(float(f) for f in continuation_stages)
    if max_iters is None:
        if len(iters_per_stage) != len(st_list):
            raise ValueError("iters_per_stage must match continuation_stages length.")
        return st_list, tuple(int(n) for n in iters_per_stage)

    base = np.asarray(iters_per_stage, dtype=np.float64)
    if len(base) != len(st_list):
        base = np.ones(len(st_list), dtype=np.float64)
    weights = base / np.sum(base)
    raw = np.maximum(1, np.floor(weights * int(max_iters)).astype(int))
    diff = int(max_iters) - int(np.sum(raw))
    raw[-1] = max(1, int(raw[-1]) + diff)
    return st_list, tuple(int(x) for x in raw)


def solve_adap_adam_cpu(
    prob: JointInversionProblem,
    m0: np.ndarray = None,
    max_iters: int = None,
    lr_init: float = 0.015,
    lr_min_ratio: float = 0.005,
    eps_curv: float = 1e-3,
    continuation_stages: tuple = (0.05, 0.25, 1.0),
    iters_per_stage: tuple = (350, 450, 1400),
    beta1: float = 0.9,
    beta2: float = 0.999,
    tol_rel: float = 1e-8,
    pg_tol: float = 1e-5,
    check_every: int = 20,
    patience_checks: int = 4,
    lambda_cg_override: float = None,
    solver_label: str = "AdaP-ADAM (Proposed)",
) -> InversionResult:
    """
    Adaptive Curvature-Preconditioned ADAM (AdaP-ADAM).

    Key mathematical components:
      1. Stage-wise refreshed cross-gradient-inclusive Gauss-Newton diagonal preconditioner
         D = diag(H_data + lam*R + lam_CG*J_CG^T J_CG)^(-1/2) equalizing modality scale
         (Delta_rho <-> Delta_chi), depth sensitivity, and cross-gradient stiffness.
      2. Smooth curvature-damped denominator sqrt(v_hat + eps_curv^2) in unit-diagonal p-space
         (eps_curv = 1e-3): preserves coordinate-wise ADAM speed down to flat deep modes while
         preventing step explosion in zero-gradient background cells.
      3. Automatic 3-stage cross-gradient homotopy continuation (0.05 -> 0.25 -> 1.0) on cold
         starts (collapsing automatically to 1 stage on warm starts inside DGHC), paired with
         cosine annealing and non-monotone plateau step backoff.
    """
    t0 = time.perf_counter()
    lcg_target = prob.lambda_cg if lambda_cg_override is None else float(lambda_cg_override)
    m_cur = np.zeros(2 * prob.M, dtype=np.float64) if m0 is None else np.clip(m0.copy(), prob.lb, prob.ub)
    st_list, it_list = _resolve_adap_schedule(lcg_target, m0, continuation_stages, iters_per_stage, max_iters)

    hist = {
        "iter": [],
        "time_sec": [],
        "stage": [],
        "phi_total": [],
        "phi_dg": [],
        "phi_dm": [],
        "phi_cg": [],
        "pg_norm": [],
    }
    total_it = 0
    converged_final = False
    eps2 = float(eps_curv) ** 2

    for s_idx, (frac, n_it) in enumerate(zip(st_list, it_list, strict=True), start=1):
        lcg = frac * lcg_target
        D = prob.build_gn_preconditioner(m_cur, lambda_cg_override=lcg)
        p_lb = prob.lb / D
        p_ub = prob.ub / D
        p = np.clip(m_cur / D, p_lb, p_ub)

        lr0 = float(lr_init) * (0.80 ** (s_idx - 1))
        mt = np.zeros_like(p)
        vt = np.zeros_like(p)
        best_phi = np.inf
        best_p = p.copy()
        last_check_phi = np.inf
        stale_checks = 0
        non_dec_streak = 0
        plateau_scale = 1.0

        for t in range(1, int(n_it) + 1):
            total_it += 1
            do_log = (t == 1) or (t % check_every == 0) or (t == n_it)
            if do_log:
                phi, gm, info = prob.objective_and_grad(D * p, lambda_cg_override=lcg, return_breakdown=True)
            else:
                phi, gm = prob.objective_and_grad(D * p, lambda_cg_override=lcg, return_breakdown=False)
            gp = D * gm

            if phi < best_phi:
                best_phi = phi
                best_p = p.copy()
                non_dec_streak = 0
            else:
                non_dec_streak += 1
                if non_dec_streak >= 18:
                    plateau_scale = max(0.02, plateau_scale * 0.60)
                    non_dec_streak = 0

            if do_log:
                pgn = _projected_grad_norm(p, gp, p_lb, p_ub)
                hist["iter"].append(total_it)
                hist["time_sec"].append(time.perf_counter() - t0)
                hist["stage"].append(s_idx)
                hist["phi_total"].append(phi)
                hist["phi_dg"].append(info["phi_dg"])
                hist["phi_dm"].append(info["phi_dm"])
                hist["phi_cg"].append(info["phi_cg"])
                hist["pg_norm"].append(pgn)

                if np.isfinite(last_check_phi):
                    rel_imp = (last_check_phi - best_phi) / max(abs(last_check_phi), 1e-12)
                    stale_checks = (stale_checks + 1) if (rel_imp < tol_rel) else 0
                last_check_phi = best_phi

                if (t >= 20 and pgn < 0.1 * pg_tol) or (t >= 40 and stale_checks >= patience_checks and pgn < pg_tol):
                    if s_idx == len(st_list):
                        converged_final = True
                    break

            cos_frac = lr_min_ratio + (1.0 - lr_min_ratio) * 0.5 * (1.0 + np.cos(np.pi * (t - 1) / max(int(n_it), 1)))
            eta_t = lr0 * cos_frac * plateau_scale

            mt = beta1 * mt + (1.0 - beta1) * gp
            vt = beta2 * vt + (1.0 - beta2) * (gp * gp)
            m_hat = mt / (1.0 - beta1**t)
            v_hat = vt / (1.0 - beta2**t)
            p = np.clip(p - eta_t * m_hat / np.sqrt(v_hat + eps2), p_lb, p_ub)

        m_cur = np.clip(D * best_p, prob.lb, prob.ub)

    elapsed = time.perf_counter() - t0
    return finalize_result(
        prob, solver_label, m_cur, hist, elapsed, total_it, converged_final, lambda_cg_eval=lcg_target
    )


def solve_gn_fista_cpu(
    prob: JointInversionProblem,
    m0: np.ndarray = None,
    n_outer: int = 12,
    n_inner: int = 250,
    tol_rel: float = 1e-6,
    solver_label: str = "GN-FISTA (Ref)",
) -> InversionResult:
    """
    Generalized Gauss-Newton + FISTA cross-gradient solver with adaptive restart
    and Armijo-free strict-descent backtracking, generalized to the shared
    locally normalized cross-gradient objective and box bounds.
    """
    t0 = time.perf_counter()
    D = prob.D_all
    p_lb, p_ub = prob.p_lb, prob.p_ub
    p = np.zeros(2 * prob.M, dtype=np.float64) if m0 is None else np.clip(m0 / D, p_lb, p_ub)

    hist = {
        "iter": [],
        "time_sec": [],
        "stage": [],
        "phi_total": [],
        "phi_dg": [],
        "phi_dm": [],
        "phi_cg": [],
        "pg_norm": [],
    }
    total_it = 0
    best_phi = np.inf
    best_p = p.copy()
    converged = False
    lcg = prob.lambda_cg

    for outer in range(1, int(n_outer) + 1):
        m_lin = D * p
        phi_cur, gm_cur, info = prob.objective_and_grad(m_lin, return_breakdown=True)
        gp_cur = D * gm_cur
        if phi_cur < best_phi:
            best_phi = phi_cur
            best_p = p.copy()
        pgn = _projected_grad_norm(p, gp_cur, p_lb, p_ub)
        hist["iter"].append(total_it)
        hist["time_sec"].append(time.perf_counter() - t0)
        hist["stage"].append(outer)
        hist["phi_total"].append(phi_cur)
        hist["phi_dg"].append(info["phi_dg"])
        hist["phi_dm"].append(info["phi_dm"])
        hist["phi_cg"].append(info["phi_cg"])
        hist["pg_norm"].append(pgn)

        if outer > 1 and pgn < 1e-5:
            converged = True
            break

        # Linearize tau_hat(m) around m_lin: tau(m) ~ tau0 + J_cg (m - m_lin)
        mg0, mm0 = prob.split(m_lin)
        if lcg > 0.0:
            tau0, d_gx, d_gz, d_mx, d_mz = _cg_partials(
                mg0, mm0, prob.Dx, prob.Dz, prob.eps_g, prob.eps_m, normalized=prob.cg_normalized
            )
            c0 = tau0 - (
                d_gx * (prob.Dx @ mg0)
                + d_gz * (prob.Dz @ mg0)
                + d_mx * (prob.Dx @ mm0)
                + d_mz * (prob.Dz @ mm0)
            )
        else:
            c0 = d_gx = d_gz = d_mx = d_mz = None
        L = 1.15 * prob.estimate_preconditioned_lipschitz(D, m_lin, n_power=15)

        def _lin_grad_p(pk, _c0=c0, _dgx=d_gx, _dgz=d_gz, _dmx=d_mx, _dmz=d_mz):
            mk = D * pk
            mg, mm = prob.split(mk)
            rg = prob.Aw_g @ mg - prob.dw_g
            rm = prob.Aw_m @ mm - prob.dw_m
            gg = (prob.Aw_g.T @ rg) / prob.n_g + prob.lambda_g * (prob.R_g @ (mg - prob.m_g_ref))
            gm = (prob.Aw_m.T @ rm) / prob.n_m + prob.lambda_m * (prob.R_m @ (mm - prob.m_m_ref))
            if lcg > 0.0:
                t_lin = (
                    _c0
                    + _dgx * (prob.Dx @ mg)
                    + _dgz * (prob.Dz @ mg)
                    + _dmx * (prob.Dx @ mm)
                    + _dmz * (prob.Dz @ mm)
                )
                w = (lcg / float(prob.M)) * t_lin
                gg = gg + prob.Dx.T @ (w * _dgx) + prob.Dz.T @ (w * _dgz)
                gm = gm + prob.Dx.T @ (w * _dmx) + prob.Dz.T @ (w * _dmz)
            return D * np.concatenate([gg, gm])

        # Inner FISTA with warm start and O'Donoghue-Candes gradient restart
        x, y, tk = p.copy(), p.copy(), 1.0
        for _ in range(int(n_inner)):
            total_it += 1
            xn = np.clip(y - _lin_grad_p(y) / L, p_lb, p_ub)
            if float(np.dot(y - xn, xn - x)) > 0.0:
                tk = 1.0
                y = xn.copy()
            else:
                tn = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * tk * tk))
                y = xn + ((tk - 1.0) / tn) * (xn - x)
                tk = tn
            x = xn

        # Backtracking line search on true nonlinear objective
        step = 1.0
        dp = x - p
        accepted = False
        stalled = False
        for _ in range(12):
            p_try = np.clip(p + step * dp, p_lb, p_ub)
            phi_try, gm_try, info_try = prob.objective_and_grad(D * p_try, return_breakdown=True)
            if phi_try <= phi_cur:
                rel = (phi_cur - phi_try) / max(abs(phi_cur), 1e-12)
                p = p_try
                if phi_try < best_phi:
                    best_phi = phi_try
                    best_p = p.copy()
                pgn_try = _projected_grad_norm(p, D * gm_try, p_lb, p_ub)
                accepted = True
                if pgn_try < 1e-5:
                    converged = True
                elif rel < tol_rel:
                    stalled = True
                if converged or stalled or outer == int(n_outer):
                    hist["iter"].append(total_it)
                    hist["time_sec"].append(time.perf_counter() - t0)
                    hist["stage"].append(outer)
                    hist["phi_total"].append(phi_try)
                    hist["phi_dg"].append(info_try["phi_dg"])
                    hist["phi_dm"].append(info_try["phi_dm"])
                    hist["phi_cg"].append(info_try["phi_cg"])
                    hist["pg_norm"].append(pgn_try)
                break
            step *= 0.5
        if not accepted or converged or stalled:
            break

    elapsed = time.perf_counter() - t0
    m_final = np.clip(D * best_p, prob.lb, prob.ub)
    return finalize_result(prob, solver_label, m_final, hist, elapsed, total_it, converged)
