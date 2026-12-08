"""Optimization algorithms for 2D single and cross-gradient joint inversion.

Implements a fair, apples-to-apples suite of solvers for Sinta 3+ / Scopus benchmarking:
  1. morozov_lambda_svd                 : Sub-millisecond Morozov discrepancy principle
                                          via thin N x N SVD (N << M).
  2. single_inversion_adamw             : Model-Space Depth-Weighted AdamW (L2 when
                                          n_focus_rounds=1; Portniaguine-Zhdanov 1999
                                          compact focusing when n_focus_rounds > 1).
  3. single_inversion_adam_grad_precond : Gradient-preconditioned standard ADAM
                                          (Junian 2026 ADAMGRAV formulation).
  4. joint_inversion_adamw              : PROPOSED — Simultaneous cross-gradient joint
                                          inversion via Focusing Depth-Weighted
                                          Model-Space AdamW (decoupled weight decay +
                                          SVD Morozov damping + CG continuation).
  5. joint_inversion_sequential_adamw   : Sequential alternating cross-gradient joint
                                          inversion (Tavakoli et al. 2021 style) with
                                          Model-Space AdamW.
  6. joint_inversion_adam_grad_precond  : Direct ablation extension of Junian (2026)
                                          gradient-preconditioned ADAM to cross-gradient.
  7. single_inversion_fista_discrepancy
     & joint_inversion_gn_fista         : Upgraded linearized Gauss-Newton + FISTA
                                          baseline from original notebook (fixed SI
                                          kernels, symmetric negative bounds).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import numpy as np
import scipy.sparse as sp

from .forward import Grid2D
from .operators import (
    cross_gradient_2d,
    cross_gradient_value_and_grad,
    forward_diff_operators_2d,
    gradient_operators_2d,
)


@dataclass
class InversionConfig:
    """Hyperparameters controlling single and joint 2D inversions."""

    # Exact 2D analytical depth-weighting exponents (true peak match z_peak = z*):
    #   2D gravity : w_g(z) = (z + z0)^(-beta_g / 2), beta_g ~ 1.0 - 1.2
    #   2D magnetic: w_m(z) = (z + z0)^(-beta_m / 2), beta_m ~ 1.3 - 1.5
    beta_g: float = 1.1
    beta_m: float = 1.4
    z0: float = 50.0

    # ADAM / AdamW core parameters (Kingma & Ba 2014; Loshchilov & Hutter 2019)
    lr_single: float = 0.015
    lr_joint: float = 0.009
    lr_decay: float = 0.008           # alpha_k = lr / (1 + lr_decay * k)
    beta1: float = 0.9
    beta2: float = 0.999
    eps: float = 1.0e-8
    weight_decay: float = 0.012       # decoupled weight decay in weighted space u, v

    # Compact focusing IRLS reweighting (Portniaguine & Zhdanov 1999)
    # Set n_focus_rounds=1 for smooth L2 Tikhonov; 4 for sharp compact bodies.
    n_focus_rounds: int = 4
    focus_eps: float = 0.06
    iters_per_round: int = 180
    target_nrms: float = 0.98         # Morozov discrepancy target (sigma-normalized)
    smooth_rel: float = 0.02          # gentle 1st-order forward-diff damping in weighted space (u, v)

    # Cross-gradient structural coupling
    mu_rel: float = 2.5               # coupling scaled relative to Morozov lambda
    normalized_cg: bool = False       # True => Gross (2019)-inspired weighted CG
    cg_eps_norm: float = 0.05

    # Direct gradient-preconditioned ADAM ablation (Junian 2026 ADAMGRAV style)
    adamgrav_lr: float = 0.018
    adamgrav_gamma_g: float = 3.0
    adamgrav_gamma_m: float = 4.0
    adamgrav_lam: float = 0.04
    adamgrav_mu_cg: float = 8.0
    adamgrav_iters: int = 350

    # Sequential alternating AdamW (Tavakoli et al. 2021 style)
    seq_inner_iters: int = 90

    # Linearized Gauss-Newton + FISTA baseline (upgraded from original notebook)
    gn_outer_iters: int = 10
    gn_inner_iters: int = 900
    gn_mu_cg: float = 2.5e4
    fista_single_iters: int = 2000


@dataclass
class InversionResult:
    """Output models, convergence history, and runtime metadata."""

    rho: np.ndarray                   # shape (nz, nx), g/cm^3
    sus: np.ndarray                   # shape (nz, nx), SI
    runtime_s: float
    n_iter: int
    history: Dict[str, List[float]] = field(default_factory=dict)


def morozov_lambda_svd(
    g_mat: np.ndarray,
    d_norm: np.ndarray,
    target_nrms: float = 0.98,
) -> float:
    """Compute Morozov discrepancy damping lambda for (1/N)||Gu - d||^2 + lam||u||^2.

    Uses thin SVD of the underdetermined N x M weighted operator G (N << M),
    evaluating the exact Tikhonov residual norm across 40 bisection steps in <1 ms.
    """
    n_data = len(d_norm)
    u_svd, s_vals, _ = np.linalg.svd(g_mat, full_matrices=False)
    s2 = s_vals * s_vals
    utd2 = (u_svd.T @ d_norm) ** 2

    def _nrms(lam_raw: float) -> float:
        filt = lam_raw / (s2 + lam_raw)
        return float(np.sqrt(np.sum((filt * filt) * utd2) / n_data))

    lo, hi = -10.0, 12.0
    if _nrms(10.0 ** lo) >= target_nrms:
        return (10.0 ** lo) / n_data
    if _nrms(10.0 ** hi) <= target_nrms:
        return (10.0 ** hi) / n_data

    for _ in range(42):
        mid = 0.5 * (lo + hi)
        if _nrms(10.0 ** mid) < target_nrms:
            lo = mid
        else:
            hi = mid
    return (10.0 ** (0.5 * (lo + hi))) / n_data


def _adam_step(
    grad: np.ndarray,
    m_buf: np.ndarray,
    v_buf: np.ndarray,
    step_idx: int,
    beta1: float,
    beta2: float,
    eps: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute bias-corrected ADAM normalized direction m_hat / (sqrt(v_hat) + eps)."""
    m_new = beta1 * m_buf + (1.0 - beta1) * grad
    v_new = beta2 * v_buf + (1.0 - beta2) * (grad * grad)
    m_hat = m_new / (1.0 - beta1 ** step_idx)
    v_hat = v_new / (1.0 - beta2 ** step_idx)
    return m_hat / (np.sqrt(v_hat) + eps), m_new, v_new


def _compact_weight(m_bar: np.ndarray, w_depth: np.ndarray, focus_eps: float) -> np.ndarray:
    """Combine depth weight with Portniaguine-Zhdanov (1999) minimum-support weight."""
    wc = 1.0 / np.sqrt(m_bar * m_bar + focus_eps * focus_eps)
    wc /= float(np.max(wc))
    w = w_depth * wc
    return np.maximum(w, 1.0e-4 * float(np.max(w)))


# =============================================================================
# 1. SINGLE INVERSION — MODEL-SPACE DEPTH-WEIGHTED AdamW (Smooth L2 or Focusing)
# =============================================================================
def single_inversion_adamw(
    kernel: np.ndarray,
    d_obs: np.ndarray,
    sigma: float,
    w_depth: np.ndarray,
    scale: float,
    bounds: Tuple[float, float],
    grid: Grid2D,
    cfg: InversionConfig,
    n_focus_rounds: int | None = None,
) -> Tuple[np.ndarray, Dict[str, List[float]], float, int]:
    """Single-method 2D inversion in depth/compact-weighted space u = W * m_bar using AdamW.

    Optimizing in u-space prevents ADAM's diagonal scale-invariance from canceling
    the depth weighting, while SVD Morozov bisection enforces noise-consistent fit
    (nRMS ~ 1.0) without trial-and-error tuning of lambda.
    """
    t0 = time.perf_counter()
    rounds = cfg.n_focus_rounds if n_focus_rounds is None else n_focus_rounds
    n_data, n_cells = kernel.shape
    a_norm = (kernel * scale) / sigma
    d_norm = d_obs / sigma
    lb_m, ub_m = bounds[0] / scale, bounds[1] / scale

    m_cur = np.zeros(n_cells, dtype=float)
    hist: Dict[str, List[float]] = {"nrms": [], "lam": []}
    total_iters = 0

    for rd in range(rounds):
        w = w_depth.copy() if rd == 0 else _compact_weight(m_cur, w_depth, cfg.focus_eps)
        inv_w = 1.0 / w
        g_mat = a_norm * inv_w[None, :]
        lam = morozov_lambda_svd(g_mat, d_norm, target_nrms=cfg.target_nrms)
        hist["lam"].append(lam)

        lb_u, ub_u = w * lb_m, w * ub_m
        u = np.clip(w * m_cur, lb_u, ub_u)
        mb = np.zeros(n_cells, dtype=float)
        vb = np.zeros(n_cells, dtype=float)

        for k in range(1, cfg.iters_per_round + 1):
            res = g_mat @ u - d_norm
            nrms = float(np.sqrt(np.mean(res * res)))
            grad_u = (g_mat.T @ res) / n_data + lam * u
            alpha_k = cfg.lr_single / (1.0 + cfg.lr_decay * (k - 1))
            d_u, mb, vb = _adam_step(grad_u, mb, vb, k, cfg.beta1, cfg.beta2, cfg.eps)
            # True decoupled weight decay in weighted space u
            u = np.clip(u - alpha_k * (d_u + cfg.weight_decay * u), lb_u, ub_u)
            hist["nrms"].append(nrms)
            total_iters += 1

        m_cur = u * inv_w

    return (m_cur * scale).reshape(grid.shape), hist, time.perf_counter() - t0, total_iters


# =============================================================================
# 2. SINGLE INVERSION — NAIVE GRADIENT-PRECONDITIONED ADAM (Junian 2026 style)
# =============================================================================
def single_inversion_adam_grad_precond(
    kernel: np.ndarray,
    d_obs: np.ndarray,
    sigma: float,
    scale: float,
    bounds: Tuple[float, float],
    grid: Grid2D,
    cfg: InversionConfig,
    gamma_depth: float,
    naive_pure_p: bool = False,
) -> Tuple[np.ndarray, Dict[str, List[float]], float, int]:
    """Direct 2D ADAM with gradient-space depth preconditioning P = (z / z_max)^gamma.

    When naive_pure_p=True (no unpreconditioned damping), P cancels directly out of
    m_hat / sqrt(v_hat) wherever P*|grad| >> eps, leaving anomaly trapped shallow!
    When naive_pure_p=False, applies Junian (2026) Eq. 13 adaptive damping
    lam_eff = lam * ||P A^T r / N||_2 * m (corrected descent sign).
    """
    t0 = time.perf_counter()
    n_data, n_cells = kernel.shape
    a_norm = (kernel * scale) / sigma
    d_norm = d_obs / sigma

    z = np.repeat(grid.z_centers, grid.nx)
    p_diag = (z / float(np.max(z))) ** gamma_depth
    lb, ub = bounds[0] / scale, bounds[1] / scale

    m_bar = np.zeros(n_cells, dtype=float)
    mb = np.zeros(n_cells, dtype=float)
    vb = np.zeros(n_cells, dtype=float)
    hist: Dict[str, List[float]] = {"nrms": []}

    for k in range(1, cfg.adamgrav_iters + 1):
        res = a_norm @ m_bar - d_norm
        nrms = float(np.sqrt(np.mean(res * res)))
        g_data = p_diag * ((a_norm.T @ res) / n_data)
        if naive_pure_p:
            g_eff = g_data
        else:
            lam_eff = cfg.adamgrav_lam * float(np.linalg.norm(g_data))
            g_eff = g_data + lam_eff * m_bar

        alpha_k = cfg.adamgrav_lr / (1.0 + cfg.lr_decay * (k - 1))
        d_m, mb, vb = _adam_step(g_eff, mb, vb, k, cfg.beta1, cfg.beta2, cfg.eps)
        m_bar = np.clip(m_bar - alpha_k * d_m, lb, ub)
        hist["nrms"].append(nrms)
        if naive_pure_p and nrms <= 1.0:
            break

    return (m_bar * scale).reshape(grid.shape), hist, time.perf_counter() - t0, len(hist["nrms"])


# =============================================================================
# 3. PROPOSED — SIMULTANEOUS CROSS-GRADIENT WEIGHTED-AdamW (L2 or Focusing)
# =============================================================================
def joint_inversion_adamw(
    ag: np.ndarray,
    dg_obs: np.ndarray,
    sigma_g: float,
    am: np.ndarray,
    dm_obs: np.ndarray,
    sigma_m: float,
    wg0: np.ndarray,
    wm0: np.ndarray,
    rho_scale: float,
    sus_scale: float,
    rho_bounds: Tuple[float, float],
    sus_bounds: Tuple[float, float],
    grid: Grid2D,
    cfg: InversionConfig,
    rho0: np.ndarray | None = None,
    sus0: np.ndarray | None = None,
    n_focus_rounds: int | None = None,
) -> InversionResult:
    """Simultaneous 2D cross-gradient joint inversion using Focusing Depth-Weighted AdamW.

    In each focusing stage rd = 0 .. R-1:
      - Constructs combined depth + minimum-support weights W_g, W_m.
      - Transforms variables to u = W_g * rho_bar, v = W_m * sus_bar.
      - Computes automatic Morozov damping (lam_g, lam_m) via thin SVD.
      - Smoothly ramps cross-gradient weight mu(rd, k) and runs bias-corrected AdamW
        with exact analytical cross-gradient derivatives and decoupled weight decay.
    """
    t0 = time.perf_counter()
    rounds = cfg.n_focus_rounds if n_focus_rounds is None else n_focus_rounds
    ng, n_cells = ag.shape
    nm = am.shape[0]
    ag_n, dg_n = (ag * rho_scale) / sigma_g, dg_obs / sigma_g
    am_n, dm_n = (am * sus_scale) / sigma_m, dm_obs / sigma_m
    lbg, ubg = rho_bounds[0] / rho_scale, rho_bounds[1] / rho_scale
    lbm, ubm = sus_bounds[0] / sus_scale, sus_bounds[1] / sus_scale

    dx_op, dz_op = gradient_operators_2d(grid)
    rx, rz = forward_diff_operators_2d(grid)
    lap = rx.T @ rx + rz.T @ rz

    g_cur = np.zeros(n_cells) if rho0 is None else np.clip(rho0.ravel() / rho_scale, lbg, ubg)
    m_cur = np.zeros(n_cells) if sus0 is None else np.clip(sus0.ravel() / sus_scale, lbm, ubm)

    hist: Dict[str, List[float]] = {
        "nrms_g": [],
        "nrms_m": [],
        "cg_norm": [],
        "phi_total": [],
        "mu_frac": [],
    }
    total_iters = 0

    for rd in range(rounds):
        if rd == 0:
            wg, wm = wg0.copy(), wm0.copy()
        else:
            wg = _compact_weight(g_cur, wg0, cfg.focus_eps)
            wm = _compact_weight(m_cur, wm0, cfg.focus_eps)

        inv_wg, inv_wm = 1.0 / wg, 1.0 / wm
        gg = ag_n * inv_wg[None, :]
        gm = am_n * inv_wm[None, :]
        lam_g = morozov_lambda_svd(gg, dg_n, target_nrms=cfg.target_nrms)
        lam_m = morozov_lambda_svd(gm, dm_n, target_nrms=cfg.target_nrms)

        lb_u, ub_u = wg * lbg, wg * ubg
        lb_v, ub_v = wm * lbm, wm * ubm
        u = np.clip(wg * g_cur, lb_u, ub_u)
        v = np.clip(wm * m_cur, lb_v, ub_v)

        mu_u = np.zeros(n_cells); va_u = np.zeros(n_cells)
        mu_v = np.zeros(n_cells); va_v = np.zeros(n_cells)
        # Anneal round base LR so focusing refinement stays smooth and spike-free
        lr_round = cfg.lr_joint / (1.0 + 0.45 * rd)

        for k in range(1, cfg.iters_per_round + 1):
            rg = gg @ u - dg_n
            rm = gm @ v - dm_n
            nrms_g = float(np.sqrt(np.mean(rg * rg)))
            nrms_m = float(np.sqrt(np.mean(rm * rm)))
            gb, mb_ = u * inv_wg, v * inv_wm

            # Smooth global continuation ramp across focusing rounds
            progress = (rd * cfg.iters_per_round + k) / float(rounds * cfg.iters_per_round)
            mu_frac = min(1.0, (progress / 0.65) ** 2) if rounds > 1 else min(1.0, (k / (0.4 * cfg.iters_per_round)) ** 2)
            mu_g = cfg.mu_rel * mu_frac * lam_g
            mu_m = cfg.mu_rel * mu_frac * lam_m

            phi_cg, gcg, gcm, t_raw = cross_gradient_value_and_grad(
                gb, mb_, dx_op, dz_op, normalized=cfg.normalized_cg, eps_norm=cfg.cg_eps_norm
            )

            grad_u = (gg.T @ rg) / ng + lam_g * (u + cfg.smooth_rel * (lap @ u)) + mu_g * (gcg * inv_wg)
            grad_v = (gm.T @ rm) / nm + lam_m * (v + cfg.smooth_rel * (lap @ v)) + mu_m * (gcm * inv_wm)

            alpha_k = lr_round / (1.0 + cfg.lr_decay * (k - 1))
            du, mu_u, va_u = _adam_step(grad_u, mu_u, va_u, k, cfg.beta1, cfg.beta2, cfg.eps)
            dv, mu_v, va_v = _adam_step(grad_v, mu_v, va_v, k, cfg.beta1, cfg.beta2, cfg.eps)

            u = np.clip(u - alpha_k * (du + cfg.weight_decay * u), lb_u, ub_u)
            v = np.clip(v - alpha_k * (dv + cfg.weight_decay * v), lb_v, ub_v)

            hist["nrms_g"].append(nrms_g)
            hist["nrms_m"].append(nrms_m)
            hist["cg_norm"].append(float(np.linalg.norm(t_raw)))
            hist["phi_total"].append(0.5 * (nrms_g ** 2 + nrms_m ** 2) + 0.5 * (mu_g + mu_m) * phi_cg)
            hist["mu_frac"].append(mu_frac)
            total_iters += 1

        g_cur, m_cur = u * inv_wg, v * inv_wm

    return InversionResult(
        rho=(g_cur * rho_scale).reshape(grid.shape),
        sus=(m_cur * sus_scale).reshape(grid.shape),
        runtime_s=time.perf_counter() - t0,
        n_iter=total_iters,
        history=hist,
    )


# =============================================================================
# 4. SEQUENTIAL ALTERNATING CROSS-GRADIENT AdamW (Tavakoli et al. 2021 style)
# =============================================================================
def joint_inversion_sequential_adamw(
    ag: np.ndarray,
    dg_obs: np.ndarray,
    sigma_g: float,
    am: np.ndarray,
    dm_obs: np.ndarray,
    sigma_m: float,
    wg0: np.ndarray,
    wm0: np.ndarray,
    rho_scale: float,
    sus_scale: float,
    rho_bounds: Tuple[float, float],
    sus_bounds: Tuple[float, float],
    grid: Grid2D,
    cfg: InversionConfig,
    rho0: np.ndarray,
    sus0: np.ndarray,
    n_focus_rounds: int | None = None,
) -> InversionResult:
    """Alternating (block-coordinate) sequential cross-gradient joint inversion via AdamW.

    Related to the decoupled sequential philosophy of Tavakoli et al. (2021) (who
    decouple separate perturbation inversions followed by a local perturbation-constrained
    cross-gradient step after Gao & Zhang 2018); here we perform alternating Gauss-Seidel
    sweeps holding one model fixed while updating the other with AdamW.
    """
    t0 = time.perf_counter()
    rounds = cfg.n_focus_rounds if n_focus_rounds is None else n_focus_rounds
    ng, n_cells = ag.shape
    nm = am.shape[0]
    ag_n, dg_n = (ag * rho_scale) / sigma_g, dg_obs / sigma_g
    am_n, dm_n = (am * sus_scale) / sigma_m, dm_obs / sigma_m
    lbg, ubg = rho_bounds[0] / rho_scale, rho_bounds[1] / rho_scale
    lbm, ubm = sus_bounds[0] / sus_scale, sus_bounds[1] / sus_scale
    dx_op, dz_op = gradient_operators_2d(grid)

    g_cur = np.clip(rho0.ravel() / rho_scale, lbg, ubg)
    m_cur = np.clip(sus0.ravel() / sus_scale, lbm, ubm)
    hist: Dict[str, List[float]] = {"nrms_g": [], "nrms_m": [], "cg_norm": []}
    total_iters = 0

    for rd in range(rounds):
        wg = wg0.copy() if rd == 0 else _compact_weight(g_cur, wg0, cfg.focus_eps)
        wm = wm0.copy() if rd == 0 else _compact_weight(m_cur, wm0, cfg.focus_eps)
        inv_wg, inv_wm = 1.0 / wg, 1.0 / wm
        gg, gm = ag_n * inv_wg[None, :], am_n * inv_wm[None, :]
        lam_g = morozov_lambda_svd(gg, dg_n, target_nrms=cfg.target_nrms)
        lam_m = morozov_lambda_svd(gm, dm_n, target_nrms=cfg.target_nrms)

        mu_frac = min(1.0, ((rd + 1) / max(1.0, 0.7 * rounds)) ** 2)
        mu_g = cfg.mu_rel * mu_frac * lam_g
        mu_m = cfg.mu_rel * mu_frac * lam_m

        # Two inner alternating sweeps per focusing round
        for _ in range(2):
            # (a) Update density keeping susceptibility fixed
            u = np.clip(wg * g_cur, wg * lbg, wg * ubg)
            mb = np.zeros(n_cells); vb = np.zeros(n_cells)
            for k in range(1, cfg.seq_inner_iters + 1):
                rg = gg @ u - dg_n
                _, gcg, _, _ = cross_gradient_value_and_grad(u * inv_wg, m_cur, dx_op, dz_op)
                gu = (gg.T @ rg) / ng + lam_g * u + mu_g * (gcg * inv_wg)
                ak = cfg.lr_joint / (1.0 + cfg.lr_decay * (k - 1))
                du, mb, vb = _adam_step(gu, mb, vb, k, cfg.beta1, cfg.beta2, cfg.eps)
                u = np.clip(u - ak * (du + cfg.weight_decay * u), wg * lbg, wg * ubg)
            g_cur = u * inv_wg

            # (b) Update susceptibility keeping density fixed
            v = np.clip(wm * m_cur, wm * lbm, wm * ubm)
            mb = np.zeros(n_cells); vb = np.zeros(n_cells)
            for k in range(1, cfg.seq_inner_iters + 1):
                rm = gm @ v - dm_n
                _, _, gcm, _ = cross_gradient_value_and_grad(g_cur, v * inv_wm, dx_op, dz_op)
                gv = (gm.T @ rm) / nm + lam_m * v + mu_m * (gcm * inv_wm)
                ak = cfg.lr_joint / (1.0 + cfg.lr_decay * (k - 1))
                dv, mb, vb = _adam_step(gv, mb, vb, k, cfg.beta1, cfg.beta2, cfg.eps)
                v = np.clip(v - ak * (dv + cfg.weight_decay * v), wm * lbm, wm * ubm)
            m_cur = v * inv_wm
            total_iters += cfg.seq_inner_iters

            hist["nrms_g"].append(float(np.sqrt(np.mean((ag_n @ g_cur - dg_n) ** 2))))
            hist["nrms_m"].append(float(np.sqrt(np.mean((am_n @ m_cur - dm_n) ** 2))))
            hist["cg_norm"].append(float(np.linalg.norm(cross_gradient_2d(g_cur, m_cur, dx_op, dz_op))))

    return InversionResult(
        rho=(g_cur * rho_scale).reshape(grid.shape),
        sus=(m_cur * sus_scale).reshape(grid.shape),
        runtime_s=time.perf_counter() - t0,
        n_iter=total_iters,
        history=hist,
    )


# =============================================================================
# 5. ABLATION — GRADIENT-PRECONDITIONED STANDARD ADAM (Junian 2026 ext.)
# =============================================================================
def joint_inversion_adam_grad_precond(
    ag: np.ndarray,
    dg_obs: np.ndarray,
    sigma_g: float,
    am: np.ndarray,
    dm_obs: np.ndarray,
    sigma_m: float,
    rho_scale: float,
    sus_scale: float,
    rho_bounds: Tuple[float, float],
    sus_bounds: Tuple[float, float],
    grid: Grid2D,
    cfg: InversionConfig,
    rho0: np.ndarray | None = None,
    sus0: np.ndarray | None = None,
) -> InversionResult:
    """Simultaneous cross-gradient joint inversion via standard gradient-preconditioned ADAM."""
    t0 = time.perf_counter()
    ng, n_cells = ag.shape
    nm = am.shape[0]
    ag_n, dg_n = (ag * rho_scale) / sigma_g, dg_obs / sigma_g
    am_n, dm_n = (am * sus_scale) / sigma_m, dm_obs / sigma_m

    z_rel = np.repeat(grid.z_centers, grid.nx) / float(np.max(grid.z_centers))
    pg = z_rel ** cfg.adamgrav_gamma_g
    pm = z_rel ** cfg.adamgrav_gamma_m

    lbg, ubg = rho_bounds[0] / rho_scale, rho_bounds[1] / rho_scale
    lbm, ubm = sus_bounds[0] / sus_scale, sus_bounds[1] / sus_scale
    gb = np.zeros(n_cells) if rho0 is None else np.clip(rho0.ravel() / rho_scale, lbg, ubg)
    mb_ = np.zeros(n_cells) if sus0 is None else np.clip(sus0.ravel() / sus_scale, lbm, ubm)

    dx_op, dz_op = gradient_operators_2d(grid)
    mu_g = np.zeros(n_cells); va_g = np.zeros(n_cells)
    mu_m = np.zeros(n_cells); va_m = np.zeros(n_cells)
    hist: Dict[str, List[float]] = {"nrms_g": [], "nrms_m": [], "cg_norm": []}

    for k in range(1, cfg.adamgrav_iters + 1):
        rg = ag_n @ gb - dg_n
        rm = am_n @ mb_ - dm_n
        nrms_g = float(np.sqrt(np.mean(rg * rg)))
        nrms_m = float(np.sqrt(np.mean(rm * rm)))

        gd_g = pg * ((ag_n.T @ rg) / ng)
        gd_m = pm * ((am_n.T @ rm) / nm)
        lam_eff_g = cfg.adamgrav_lam * float(np.linalg.norm(gd_g))
        lam_eff_m = cfg.adamgrav_lam * float(np.linalg.norm(gd_m))

        frac = min(1.0, k / 120.0)
        mu_k = cfg.adamgrav_mu_cg * (frac * frac)
        _, gcg, gcm, t_raw = cross_gradient_value_and_grad(gb, mb_, dx_op, dz_op)

        tot_g = gd_g + lam_eff_g * gb + mu_k * lam_eff_g * gcg
        tot_m = gd_m + lam_eff_m * mb_ + mu_k * lam_eff_m * gcm

        ak = cfg.adamgrav_lr / (1.0 + cfg.lr_decay * (k - 1))
        dg_step, mu_g, va_g = _adam_step(tot_g, mu_g, va_g, k, cfg.beta1, cfg.beta2, cfg.eps)
        dm_step, mu_m, va_m = _adam_step(tot_m, mu_m, va_m, k, cfg.beta1, cfg.beta2, cfg.eps)

        gb = np.clip(gb - ak * dg_step, lbg, ubg)
        mb_ = np.clip(mb_ - ak * dm_step, lbm, ubm)

        hist["nrms_g"].append(nrms_g)
        hist["nrms_m"].append(nrms_m)
        hist["cg_norm"].append(float(np.linalg.norm(t_raw)))

    return InversionResult(
        rho=(gb * rho_scale).reshape(grid.shape),
        sus=(mb_ * sus_scale).reshape(grid.shape),
        runtime_s=time.perf_counter() - t0,
        n_iter=cfg.adamgrav_iters,
        history=hist,
    )


# =============================================================================
# 6. DETERMINISTIC BASELINE — TIKHONOV + GAUSS-NEWTON + FISTA (original notebook)
# =============================================================================
def _fista_box(grad_fn, x0: np.ndarray, lb: np.ndarray, ub: np.ndarray, lip: float, n_iter: int) -> np.ndarray:
    x = x0.copy(); y = x0.copy(); t = 1.0; inv_l = 1.0 / lip
    for _ in range(n_iter):
        xn = np.clip(y - grad_fn(y) * inv_l, lb, ub)
        tn = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * t * t))
        y = xn + ((t - 1.0) / tn) * (xn - x)
        x, t = xn, tn
    return x


def single_inversion_fista_discrepancy(
    kernel: np.ndarray,
    d_obs: np.ndarray,
    sigma: float,
    w_depth: np.ndarray,
    scale: float,
    bounds: Tuple[float, float],
    n_iter: int = 2000,
) -> Tuple[float, np.ndarray, float]:
    """Depth-weighted Tikhonov solved by box-constrained FISTA (supports negative bounds)."""
    gw = (kernel * scale) / sigma
    dw = d_obs / sigma
    gt = gw / w_depth[None, :]
    l0 = float(np.linalg.norm(gt, 2) ** 2)
    lb = w_depth * (bounds[0] / scale)
    ub = w_depth * (bounds[1] / scale)
    x0 = np.zeros(gt.shape[1], dtype=float)

    def _solve(lam: float, init: np.ndarray) -> Tuple[np.ndarray, float]:
        xs = _fista_box(lambda y: gt.T @ (gt @ y - dw) + lam * y, init, lb, ub, l0 + lam, n_iter)
        return xs, float(np.sqrt(np.mean((dw - gt @ xs) ** 2)))

    lo, hi = np.log10(1.0e-8 * l0), np.log10(1.0e-1 * l0)
    x_lo, r_lo = _solve(10.0 ** lo, x0)
    if r_lo > 1.0:
        return 10.0 ** lo, (x_lo / w_depth) * scale, r_lo

    best = (10.0 ** lo, x_lo, r_lo)
    for _ in range(11):
        mid = 0.5 * (lo + hi)
        xm, rm = _solve(10.0 ** mid, best[1])
        if rm <= 1.0:
            lo, best = mid, (10.0 ** mid, xm, rm)
        else:
            hi = mid
    return best[0], (best[1] / w_depth) * scale, best[2]


def joint_inversion_gn_fista(
    ag: np.ndarray,
    dg_obs: np.ndarray,
    sigma_g: float,
    am: np.ndarray,
    dm_obs: np.ndarray,
    sigma_m: float,
    wg: np.ndarray,
    wm: np.ndarray,
    rho_scale: float,
    sus_scale: float,
    rho_bounds: Tuple[float, float],
    sus_bounds: Tuple[float, float],
    grid: Grid2D,
    cfg: InversionConfig,
    lam_g: float | None = None,
    lam_m: float | None = None,
    rho0: np.ndarray | None = None,
    sus0: np.ndarray | None = None,
) -> InversionResult:
    """Linearized Gauss-Newton + cross-gradient solved by FISTA (original notebook baseline)."""
    t0 = time.perf_counter()
    if lam_g is None or rho0 is None:
        lam_g, r0, _ = single_inversion_fista_discrepancy(
            ag, dg_obs, sigma_g, wg, rho_scale, rho_bounds, cfg.fista_single_iters
        )
        rho0 = r0.reshape(grid.shape)
    if lam_m is None or sus0 is None:
        lam_m, s0, _ = single_inversion_fista_discrepancy(
            am, dm_obs, sigma_m, wm, sus_scale, sus_bounds, cfg.fista_single_iters
        )
        sus0 = s0.reshape(grid.shape)

    n_cells = grid.n_cells
    dx_op, dz_op = gradient_operators_2d(grid)
    ag_w, am_w = (ag * rho_scale) / sigma_g, (am * sus_scale) / sigma_m
    dg_w, dm_w = dg_obs / sigma_g, dm_obs / sigma_m
    gg, gm = ag_w / wg[None, :], am_w / wm[None, :]

    lb = np.concatenate([wg * (rho_bounds[0] / rho_scale), wm * (sus_bounds[0] / sus_scale)])
    ub = np.concatenate([wg * (rho_bounds[1] / rho_scale), wm * (sus_bounds[1] / sus_scale)])
    u = np.clip(wg * (rho0.ravel() / rho_scale), lb[:n_cells], ub[:n_cells])
    v = np.clip(wm * (sus0.ravel() / sus_scale), lb[n_cells:], ub[n_cells:])

    inv_wg_d, inv_wm_d = sp.diags(1.0 / wg), sp.diags(1.0 / wm)
    hist: Dict[str, List[float]] = {"nrms_g": [], "nrms_m": [], "cg_norm": []}
    rng = np.random.default_rng(0)

    for it in range(cfg.gn_outer_iters + 1):
        g, m = u / wg, v / wm
        gx, gz, mx, mz = dx_op @ g, dz_op @ g, dx_op @ m, dz_op @ m
        t_vec = gx * mz - gz * mx
        hist["nrms_g"].append(float(np.sqrt(np.mean((dg_w - ag_w @ g) ** 2))))
        hist["nrms_m"].append(float(np.sqrt(np.mean((dm_w - am_w @ m) ** 2))))
        hist["cg_norm"].append(float(np.linalg.norm(t_vec)))
        if it == cfg.gn_outer_iters:
            break

        jg = (sp.diags(mz) @ dx_op - sp.diags(mx) @ dz_op) @ inv_wg_d
        jm = (sp.diags(gx) @ dz_op - sp.diags(gz) @ dx_op) @ inv_wm_d
        mu = cfg.gn_mu_cg

        def _grad(y: np.ndarray) -> np.ndarray:
            uu, vv = y[:n_cells], y[n_cells:]
            r = jg @ uu + jm @ vv - t_vec
            return np.concatenate([
                gg.T @ (gg @ uu - dg_w) + lam_g * uu + mu * (jg.T @ r),
                gm.T @ (gm @ vv - dm_w) + lam_m * vv + mu * (jm.T @ r),
            ])

        def _hess(y: np.ndarray) -> np.ndarray:
            uu, vv = y[:n_cells], y[n_cells:]
            r = jg @ uu + jm @ vv
            return np.concatenate([
                gg.T @ (gg @ uu) + lam_g * uu + mu * (jg.T @ r),
                gm.T @ (gm @ vv) + lam_m * vv + mu * (jm.T @ r),
            ])

        z = rng.random(2 * n_cells)
        lam_max = 1.0
        for _ in range(25):
            z = _hess(z)
            lam_max = float(np.linalg.norm(z))
            if lam_max > 0.0:
                z /= lam_max
        sol = _fista_box(_grad, np.concatenate([u, v]), lb, ub, 1.15 * max(lam_max, 1.0e-12), cfg.gn_inner_iters)
        u, v = sol[:n_cells], sol[n_cells:]

    return InversionResult(
        rho=((u / wg) * rho_scale).reshape(grid.shape),
        sus=((v / wm) * sus_scale).reshape(grid.shape),
        runtime_s=time.perf_counter() - t0,
        n_iter=cfg.gn_outer_iters,
        history=hist,
    )
