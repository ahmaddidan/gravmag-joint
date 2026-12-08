"""Run full 2D synthetic Gravity-Magnetic Joint Inversion benchmark suite.

Evaluates 5 progressive experiments (5% Gaussian noise):
  1. Model 1 (1 horizontal prism)                       @ I = +90° (RTP ideal)
  2. Model 2 (2 prisms: horiz + dipping, non-prop.)     @ I = +90° (RTP ideal)
  3. Model 3 (3 prisms: geothermal +, -, anti-corr.)    @ I = +90° (RTP ideal)
  4. Model 3 (3 prisms: geothermal +, -, anti-corr.)    @ I = -29°, Az = 45° (Lampung Selatan!)
  5. Model 4 (3 prisms: partial decoupling / leakage)   @ I = -29°, Az = 45° (Lampung Selatan!)

Compares 5 solvers on every scenario:
  - Single AdamW (Focusing)       : Separate inversion without cross-gradient coupling
  - Joint GN-FISTA (Baseline)     : Linearized Gauss-Newton + FISTA (upgraded from original Colab)
  - Joint Grad-ADAM (Junian ext.) : Gradient-preconditioned standard ADAM + cross-gradient
  - Joint Seq-AdamW (Tavakoli)    : Sequential alternating cross-gradient AdamW
  - Joint Weighted-AdamW (Ours)   : Simultaneous Focusing Depth-Weighted Model-Space AdamW

Also produces:
  - Diagnostic proof of ADAM diagonal preconditioner scale-invariance cancellation
  - Noise-robustness sweep (0%, 2%, 5%, 10% Gaussian noise) on Model 3 @ I = -29°
  - Convergence curves + petrophysical cross-plots
  - CSV summary tables in outputs/
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.forward import (
    Grid2D,
    add_gaussian_noise,
    kernel_gravity_prism,
    kernel_magnetic_prism,
)
from src.metrics import evaluate_inversion, format_metrics_row
from src.operators import depth_weight_powerlaw, gradient_operators_2d
from src.optimizers import (
    InversionConfig,
    joint_inversion_adam_grad_precond,
    joint_inversion_adamw,
    joint_inversion_gn_fista,
    joint_inversion_sequential_adamw,
    single_inversion_adam_grad_precond,
    single_inversion_adamw,
)
from src.plotting import (
    plot_benchmark_summary_bars,
    plot_convergence_and_crossplot,
    plot_scale_invariance_diagnostic,
    plot_scenario_comparison,
)
from src.synthetic_models import build_synthetic_model


def main() -> None:
    out_dir = ROOT / "outputs"
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    grid = Grid2D(nx=80, nz=20, dx=100.0, dz=100.0)
    x_obs = grid.x_centers
    dx_op, dz_op = gradient_operators_2d(grid)

    cfg = InversionConfig(
        beta_g=1.1,
        beta_m=1.4,
        z0=50.0,
        lr_single=0.015,
        lr_joint=0.009,
        lr_decay=0.008,
        weight_decay=0.012,
        n_focus_rounds=4,
        focus_eps=0.06,
        iters_per_round=180,
        target_nrms=0.98,
        smooth_rel=0.02,
        mu_rel=2.5,
        gn_outer_iters=10,
        gn_inner_iters=500,
        gn_mu_cg=2.5e4,
        fista_single_iters=1100,
    )

    ag = kernel_gravity_prism(grid, x_obs, z_obs=0.0)
    wg = depth_weight_powerlaw(grid, cfg.beta_g, cfg.z0)
    wm = depth_weight_powerlaw(grid, cfg.beta_m, cfg.z0)

    # -------------------------------------------------------------------------
    # A. Diagnostic Figure: ADAM Diagonal Preconditioner Scale Cancellation
    # -------------------------------------------------------------------------
    sc_diag = build_synthetic_model("model1_single", grid)
    dg_d, sg_d = add_gaussian_noise(ag @ sc_diag.rho_true.ravel(), 0.05, seed=42)
    rho_naive, _, _, _ = single_inversion_adam_grad_precond(
        ag, dg_d, sg_d, sc_diag.rho_scale, sc_diag.rho_bounds, grid, cfg,
        gamma_depth=6.0, naive_pure_p=True,
    )
    rho_w_adamw, _, _, _ = single_inversion_adamw(
        ag, dg_d, sg_d, wg, sc_diag.rho_scale, sc_diag.rho_bounds, grid, cfg,
    )
    plot_scale_invariance_diagnostic(
        grid, sc_diag.rho_true, rho_naive, rho_w_adamw,
        fig_dir / "fig0_adam_scale_invariance_diagnostic.png",
    )
    print("[Saved] fig0_adam_scale_invariance_diagnostic.png")

    # -------------------------------------------------------------------------
    # B. Main Benchmark Suite (5 Scenarios x 5 Solvers)
    # -------------------------------------------------------------------------
    experiments = [
        ("model1_single",      90.0, 0.0, 0.0,  "fig1_model1_single_I90.png",      "Ideal Pole / RTP (I=+90°, Az=0°)"),
        ("model2_two_prisms",  90.0, 0.0, 0.0,  "fig2_model2_two_prisms_I90.png",  "Ideal Pole / RTP (I=+90°, Az=0°)"),
        ("model3_three_mixed", 90.0, 0.0, 0.0,  "fig3_model3_three_mixed_I90.png", "Ideal Pole / RTP (I=+90°, Az=0°)"),
        ("model3_three_mixed",-29.0, 0.5, 45.0, "fig4_model3_lampung_I-29.png",    "Lampung Selatan (B0=44500 nT, I=-29°, D=+0.5°, Az=45°)"),
        ("model4_partial",    -29.0, 0.5, 45.0, "fig5_model4_partial_I-29.png",    "Lampung Selatan (B0=44500 nT, I=-29°, D=+0.5°, Az=45°)"),
    ]

    all_rows: List[Dict] = []

    for sc_name, inc, dec, az, fname, geom_label in experiments:
        print(f"\n==================== {sc_name} | {geom_label} ====================")
        sc = build_synthetic_model(sc_name, grid)
        am = kernel_magnetic_prism(
            grid, x_obs, z_obs=0.0, b0_nt=44500.0,
            inc_deg=inc, dec_deg=dec, profile_azimuth_deg=az,
        )
        dg_obs, sg = add_gaussian_noise(ag @ sc.rho_true.ravel(), 0.05, seed=42)
        dm_obs, sm = add_gaussian_noise(am @ sc.sus_true.ravel(), 0.05, seed=142)

        # Warm-start smooth L2 models (fast single round, ~0.1s)
        rho_l2, _, t_l2g, _ = single_inversion_adamw(
            ag, dg_obs, sg, wg, sc.rho_scale, sc.rho_bounds, grid, cfg, n_focus_rounds=1
        )
        sus_l2, _, t_l2m, _ = single_inversion_adamw(
            am, dm_obs, sm, wm, sc.sus_scale, sc.sus_bounds, grid, cfg, n_focus_rounds=1
        )

        # 1. Single Focusing AdamW (no cross-gradient)
        rho_s, _, t_sg, it_sg = single_inversion_adamw(
            ag, dg_obs, sg, wg, sc.rho_scale, sc.rho_bounds, grid, cfg
        )
        sus_s, _, t_sm, it_sm = single_inversion_adamw(
            am, dm_obs, sm, wm, sc.sus_scale, sc.sus_bounds, grid, cfg
        )

        # 2. Joint GN-FISTA (upgraded deterministic L2 baseline from original Colab)
        res_gn = joint_inversion_gn_fista(
            ag, dg_obs, sg, am, dm_obs, sm, wg, wm,
            sc.rho_scale, sc.sus_scale, sc.rho_bounds, sc.sus_bounds, grid, cfg,
        )

        # 3. Joint Grad-Preconditioned Standard ADAM (Junian 2026 direct extension)
        res_adam = joint_inversion_adam_grad_precond(
            ag, dg_obs, sg, am, dm_obs, sm,
            sc.rho_scale, sc.sus_scale, sc.rho_bounds, sc.sus_bounds, grid, cfg,
            rho0=rho_l2, sus0=sus_l2,
        )

        # 4. Joint Sequential Alternating Focusing AdamW (Tavakoli et al. 2021 style)
        res_seq = joint_inversion_sequential_adamw(
            ag, dg_obs, sg, am, dm_obs, sm, wg, wm,
            sc.rho_scale, sc.sus_scale, sc.rho_bounds, sc.sus_bounds, grid, cfg,
            rho0=rho_l2, sus0=sus_l2,
        )

        # 5. PROPOSED: Joint Simultaneous Focusing Weighted-AdamW
        res_aw = joint_inversion_adamw(
            ag, dg_obs, sg, am, dm_obs, sm, wg, wm,
            sc.rho_scale, sc.sus_scale, sc.rho_bounds, sc.sus_bounds, grid, cfg,
            rho0=rho_l2, sus0=sus_l2,
        )

        candidates = [
            ("Single AdamW (Focusing)", rho_s, sus_s, t_sg + t_sm, it_sg),
            ("Joint GN-FISTA (L2)",     res_gn.rho, res_gn.sus, res_gn.runtime_s, res_gn.n_iter),
            ("Joint Grad-ADAM",         res_adam.rho, res_adam.sus, res_adam.runtime_s + t_l2g + t_l2m, res_adam.n_iter),
            ("Joint Seq-AdamW",         res_seq.rho, res_seq.sus, res_seq.runtime_s + t_l2g + t_l2m, res_seq.n_iter),
            ("Joint AdamW (Proposed)",  res_aw.rho, res_aw.sus, res_aw.runtime_s + t_l2g + t_l2m, res_aw.n_iter),
        ]

        plot_bundle = []
        for label, r_e, s_e, rt, nit in candidates:
            dgc = ag @ r_e.ravel()
            dmc = am @ s_e.ravel()
            met = evaluate_inversion(
                label, sc_name, inc, sc.rho_true, sc.sus_true, r_e, s_e,
                dg_obs, dm_obs, dgc, dmc, sg, sm, sc.rho_scale, sc.sus_scale,
                dx_op, dz_op, rt, nit,
            )
            all_rows.append(met)
            print("  " + format_metrics_row(met))
            plot_bundle.append((label, r_e, s_e, dgc, dmc, met))

        plot_scenario_comparison(
            grid, x_obs, dg_obs, dm_obs, sc.rho_true, sc.sus_true,
            plot_bundle, sc.allow_negative,
            f"{sc.title} — {geom_label} | 5% Gaussian Noise",
            fig_dir / fname,
        )

        if sc_name in ("model2_two_prisms", "model3_three_mixed") and (
            (sc_name == "model2_two_prisms" and inc == 90.0)
            or (sc_name == "model3_three_mixed" and inc == -29.0)
        ):
            tag = "m2_I90" if sc_name == "model2_two_prisms" else "m3_lampung_I-29"
            plot_convergence_and_crossplot(
                res_aw.history, res_adam.history,
                sc.rho_true, sc.sus_true, rho_s, sus_s, res_aw.rho, res_aw.sus,
                f"Convergence & Petrophysical Cross-Plot — {sc.title} (I={inc:+.0f}°)",
                fig_dir / f"fig_conv_crossplot_{tag}.png",
            )

    # Save main CSV
    csv_path = out_dir / "summary_metrics.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        writer.writeheader()
        writer.writerows(all_rows)
    print(f"\n[Saved] {csv_path}")

    # Grouped bar summary figure
    plot_benchmark_summary_bars(all_rows, fig_dir / "fig6_benchmark_summary.png")
    print("[Saved] fig6_benchmark_summary.png")

    # -------------------------------------------------------------------------
    # C. Noise Sensitivity Sweep on Model 3 @ Lampung Selatan (I=-29°, Az=45°)
    # -------------------------------------------------------------------------
    print("\n==================== NOISE SENSITIVITY (Model 3, I=-29°, Az=45°) ====================")
    sc3 = build_synthetic_model("model3_three_mixed", grid)
    am29 = kernel_magnetic_prism(grid, x_obs, 0.0, b0_nt=44500.0, inc_deg=-29.0, dec_deg=0.5, profile_azimuth_deg=45.0)
    dg_clean = ag @ sc3.rho_true.ravel()
    dm_clean = am29 @ sc3.sus_true.ravel()

    noise_rows: List[Dict] = []
    for nl in (0.0, 0.02, 0.05, 0.10):
        dg_n, sg_n = add_gaussian_noise(dg_clean, nl, seed=42)
        dm_n, sm_n = add_gaussian_noise(dm_clean, nl, seed=142)
        r0, _, _, _ = single_inversion_adamw(ag, dg_n, sg_n, wg, sc3.rho_scale, sc3.rho_bounds, grid, cfg, n_focus_rounds=1)
        s0, _, _, _ = single_inversion_adamw(am29, dm_n, sm_n, wm, sc3.sus_scale, sc3.sus_bounds, grid, cfg, n_focus_rounds=1)
        rj = joint_inversion_adamw(
            ag, dg_n, sg_n, am29, dm_n, sm_n, wg, wm,
            sc3.rho_scale, sc3.sus_scale, sc3.rho_bounds, sc3.sus_bounds, grid, cfg,
            rho0=r0, sus0=s0,
        )
        met = evaluate_inversion(
            f"noise={int(nl*100)}%", "model3_three_mixed", -29.0,
            sc3.rho_true, sc3.sus_true, rj.rho, rj.sus,
            dg_n, dm_n, ag @ rj.rho.ravel(), am29 @ rj.sus.ravel(),
            sg_n, sm_n, sc3.rho_scale, sc3.sus_scale, dx_op, dz_op, rj.runtime_s, rj.n_iter,
        )
        noise_rows.append(met)
        print("  " + format_metrics_row(met))

    ncsv = out_dir / "noise_sensitivity.csv"
    with open(ncsv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(noise_rows[0].keys()))
        writer.writeheader()
        writer.writerows(noise_rows)
    print(f"[Saved] {ncsv}")


if __name__ == "__main__":
    main()
