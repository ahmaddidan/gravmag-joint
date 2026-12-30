#!/usr/bin/env python3
"""
Experiment 02: Self-Adaptive Synthetic Benchmark Suite (Models 0 through 4),
Multi-Solver Optimizer Benchmark, Morozov Noise Sweep (1-10%) + Noiseless L-Curve,
Optimizer vs Regularization-Regime Experiment, and 2.5D Strike Sensitivity (with M_y).

Usage:
    python experiments/run_02_synthetic_suite.py --device auto --out-dir outputs
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from gravmag_joint.benchmarks.io import (  # noqa: E402
    generate_synthetic_observations,
    load_synthetic_dataset_txt,
    save_synthetic_dataset_txt,
    synthetic_dataset_filename,
)
from gravmag_joint.benchmarks.metrics import (  # noqa: E402
    data_fit_metrics,
    model_recovery_metrics,
    noncoincident_leakage_metrics,
    petrophysical_silhouette,
)
from gravmag_joint.benchmarks.synthetic_models import (  # noqa: E402
    build_model_0_single_block,
    build_model_1_normal_fault,
    build_model_2_horst_graben,
    build_model_3_geothermal_qtl,
    build_model_4_noncoincident_safeguard,
)
from gravmag_joint.constants import UMBUL_NITI_IGRF, GeomagneticField  # noqa: E402
from gravmag_joint.forward.gravity import gravity_kernel_2d, gravity_kernel_25d  # noqa: E402
from gravmag_joint.forward.magnetic import magnetic_kernel_2d, magnetic_kernel_25d  # noqa: E402
from gravmag_joint.inversion.adaptive import run_self_adaptive_joint_inversion  # noqa: E402
from gravmag_joint.inversion.objective import JointInversionProblem  # noqa: E402
from gravmag_joint.inversion.solvers_cpu import (  # noqa: E402
    solve_adap_adam_cpu,
    solve_gn_fista_cpu,
    solve_lbfgsb,
    solve_standard_adam_cpu,
)
from gravmag_joint.inversion.solvers_torch import (  # noqa: E402
    TORCH_AVAILABLE,
    resolve_torch_device,
    solve_adap_adam_torch,
)
from gravmag_joint.plotting.figures import (  # noqa: E402
    plot_convergence_comparison,
    plot_joint_comparison,
    plot_lambda_cg_tradeoff,
    plot_regime_sensitivity,
)
from gravmag_joint.regularization.depth_weighting import sensitivity_depth_weight  # noqa: E402
from gravmag_joint.regularization.selection import sweep_lambda_cg_tradeoff  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SYN_DATA_DIR = REPO_ROOT / "data" / "synthetic"
CHI2_TOL = 1.10


def load_or_make_synthetic_data(
    case,
    noise_pct: float,
    seed: int,
    field: GeomagneticField,
    az_deg: float = 0.0,
    synthetic_dir: Path = DEFAULT_SYN_DATA_DIR,
):
    """Load frozen synthetic dataset from data/synthetic/*.txt (validating metadata or regenerating)."""
    A_g = gravity_kernel_2d(case.mesh, case.obs_x, case.obs_z)
    A_m = magnetic_kernel_2d(case.mesh, case.obs_x, case.obs_z, field, profile_azimuth_deg=az_deg)

    txt_path = Path(synthetic_dir) / synthetic_dataset_filename(case.name, noise_pct)
    obs = None
    if txt_path.exists() and az_deg == 0.0:
        cached = load_synthetic_dataset_txt(txt_path)
        meta_ok = (
            cached.seed == seed
            and abs(cached.noise_pct - noise_pct) < 1e-9
            and abs(cached.inclination_deg - field.inclination_deg) < 1e-6
            and abs(cached.declination_deg - field.declination_deg) < 1e-6
            and abs(cached.B0_nT - field.B0_nT) < 1e-3
            and len(cached.obs_x) == len(case.obs_x)
        )
        if meta_ok:
            obs = cached
    if obs is None:
        obs = generate_synthetic_observations(
            case,
            noise_pct=noise_pct,
            seed=seed,
            field=field,
            profile_azimuth_deg=az_deg,
        )
        if az_deg == 0.0 and not txt_path.exists():
            save_synthetic_dataset_txt(obs, txt_path, description=case.description)

    return A_g, A_m, obs.d_g_obs, obs.d_m_obs, float(obs.sigma_g[0]), float(obs.sigma_m[0])


def _solve_proposed(prob, device: str):
    if device != "cpu" and TORCH_AVAILABLE:
        dev = resolve_torch_device(device)
        if dev.startswith("cuda"):
            import torch

            gpu_name = torch.cuda.get_device_name(0)
            return solve_adap_adam_torch(
                prob,
                device=dev,
                use_float64=True,
                solver_label=f"AdaP-ADAM ({gpu_name})",
            )
    return solve_adap_adam_cpu(prob, solver_label="AdaP-ADAM (Proposed)")


def run_single_synthetic_case(
    case,
    out_dir: Path,
    noise_pct: float = 2.0,
    seed: int = 42,
    field: GeomagneticField = UMBUL_NITI_IGRF,
    device: str = "auto",
    include_gn_fista: bool = False,
    run_tradeoff_check: bool = True,
    synthetic_dir: Path = DEFAULT_SYN_DATA_DIR,
):
    noiseless = noise_pct <= 0.0
    A_g, A_m, d_g, d_m, sig_g, sig_m = load_or_make_synthetic_data(
        case, noise_pct, seed, field, synthetic_dir=synthetic_dir
    )

    # 1. Run end-to-end Self-Adaptive SA-AdaP-CG
    sa = run_self_adaptive_joint_inversion(
        mesh=case.mesh,
        A_g=A_g,
        d_g=d_g,
        sigma_g=sig_g,
        A_m=A_m,
        d_m=d_m,
        sigma_m=sig_m,
        chi2_tol=CHI2_TOL,
        noiseless=noiseless,
        device=device,
    )

    noise_str = f"{noise_pct:g}".replace(".", "p")
    tag = f"{case.name}_noise{noise_str}pct"
    sa.dghc_trace.to_csv(out_dir / f"{tag}_dghc_adaptive_trace.csv", index=False)
    sa.morozov_log.to_csv(out_dir / f"{tag}_morozov_log.csv", index=False)

    # Build identical self-adapted objective so all solvers are compared on the same functional
    w_zg = sensitivity_depth_weight(A_g, 1.0 / sig_g, gamma=0.5)
    w_zm = sensitivity_depth_weight(A_m, 1.0 / sig_m, gamma=0.5)
    prob_jnt = JointInversionProblem(
        mesh=case.mesh,
        A_g=A_g,
        d_g=d_g,
        sigma_g=sig_g,
        A_m=A_m,
        d_m=d_m,
        sigma_m=sig_m,
        w_zg=w_zg,
        w_zm=w_zm,
        lambda_g=sa.lambda_g,
        lambda_m=sa.lambda_m,
        lambda_cg=sa.lambda_cg,
        eps_g_override=sa.eps_g,
        eps_m_override=sa.eps_m,
    )

    # Independent verification of DGHC against 8-point deterministic L-BFGS-B trade-off curve
    if run_tradeoff_check:
        m_unc_vec = np.concatenate([sa.uncoupled_result.m_g, sa.uncoupled_result.m_m])
        sweep_df = sweep_lambda_cg_tradeoff(
            prob_jnt.with_weights(lambda_cg=0.0), chi2_tol=sa.chi2_tol, m0_init=m_unc_vec
        )
        sweep_df.to_csv(out_dir / f"{tag}_lambda_cg_tradeoff.csv", index=False)
        plot_lambda_cg_tradeoff(
            sweep_df,
            sa.lambda_cg,
            sa.chi2_tol,
            title=f"{case.name} (noise {noise_pct:g}%): DGHC Self-Adaptive vs Grid Trade-Off",
            save_path=str(out_dir / f"{tag}_lambda_cg_tradeoff.png"),
            dghc_point=(sa.lambda_cg, sa.joint_result.final_metrics["tau_hat_rms"]),
        )

    # 2. Multi-solver benchmark on identical fixed self-adapted objective (cold start m0=0)
    res_unc = sa.uncoupled_result
    res_1lr = solve_standard_adam_cpu(prob_jnt, lr_g=0.005, lr_m=0.005, solver_label="Standard ADAM (1-LR)")
    res_2lr = solve_standard_adam_cpu(prob_jnt, lr_g=0.008, lr_m=0.0008, solver_label="Dual-LR ADAM (Tuned)")
    res_adap = _solve_proposed(prob_jnt, device=device)
    res_lbfgs = solve_lbfgsb(prob_jnt, solver_label="Jacobi L-BFGS-B")

    results = [res_unc, res_1lr, res_2lr, res_adap, res_lbfgs]
    if include_gn_fista:
        res_fista = solve_gn_fista_cpu(
            prob_jnt, n_outer=10, n_inner=250, solver_label="GN-FISTA (Ref)"
        )
        results.append(res_fista)

    phi_ref = res_lbfgs.final_metrics["phi_total"]
    is_m4 = "NonCoincident" in case.name

    rows = []
    for res in results:
        df_g = data_fit_metrics(d_g, res.d_g_pred, np.full_like(d_g, sig_g))
        df_m = data_fit_metrics(d_m, res.d_m_pred, np.full_like(d_m, sig_m))
        mr_g = model_recovery_metrics(case.rho_true, res.m_g, case.mesh)
        mr_m = model_recovery_metrics(case.chi_true, res.m_m, case.mesh)
        sil = petrophysical_silhouette(res.m_g, res.m_m, case.unit_labels)
        leak = noncoincident_leakage_metrics(res.m_g, res.m_m, case.rho_true, case.chi_true) if is_m4 else {}
        is_joint = not res.solver_name.startswith("Uncoupled")
        phi_gap = (
            100.0 * (res.final_metrics["phi_total"] - phi_ref) / max(abs(phi_ref), 1e-12)
            if is_joint
            else np.nan
        )
        rows.append({
            "model": case.name,
            "noise_pct": noise_pct,
            "solver": res.solver_name,
            "sigma_g_mGal": sig_g,
            "sigma_m_nT": sig_m,
            "lambda_g": sa.lambda_g,
            "lambda_m": sa.lambda_m,
            "lambda_cg": sa.lambda_cg if is_joint else 0.0,
            "selection_mode": sa.flag_g,
            "phi_total": res.final_metrics["phi_total"],
            "phi_gap_to_lbfgsb_pct": phi_gap,
            "chi2_g": res.final_metrics["chi2_g"],
            "chi2_m": res.final_metrics["chi2_m"],
            "rms_g_mGal": df_g["rmse"],
            "r2_g": df_g["r2"],
            "rms_m_nT": df_m["rmse"],
            "r2_m": df_m["r2"],
            "tau_hat_rms": res.final_metrics["tau_hat_rms"],
            "rho_rmse": mr_g["model_rmse"],
            "rho_r": mr_g["pearson_r"],
            "rho_ssim": mr_g["ssim"],
            "chi_rmse": mr_m["model_rmse"],
            "chi_r": mr_m["pearson_r"],
            "chi_ssim": mr_m["ssim"],
            "silhouette": sil,
            "ghost_chi_in_grav_ratio": leak.get("chi_in_grav_only_ratio", np.nan),
            "ghost_rho_in_mag_ratio": leak.get("rho_in_mag_only_ratio", np.nan),
            "n_iters": res.n_iters,
            "converged": res.converged,
            "runtime_sec": res.runtime_sec,
            "sa_total_sec": sa.total_runtime_sec,
        })

    plot_cols = [res_unc, res_1lr, res_adap, res_lbfgs]
    plot_joint_comparison(
        case.mesh,
        case.obs_x,
        d_g,
        d_m,
        plot_cols,
        title=(
            f"{case.name} (I={field.inclination_deg}°, noise={noise_pct:g}%) | "
            f"SA-AdaP-CG: λg={sa.lambda_g:.0f}, λm={sa.lambda_m:.0f}, λCG={sa.lambda_cg:.1f}"
        ),
        save_path=str(out_dir / f"{tag}_comparison.png"),
        rho_true=case.rho_true,
        chi_true=case.chi_true,
    )
    plot_convergence_comparison(
        [res_1lr, res_2lr, res_adap, res_lbfgs],
        title=f"Convergence Benchmark — {case.name} (noise={noise_pct:g}%)",
        save_path=str(out_dir / f"{tag}_convergence.png"),
        chi2_tol=sa.chi2_tol,
    )
    return rows, sa


def run_regime_sensitivity(
    out_dir: Path,
    device: str = "auto",
    scales=(0.001, 0.01, 0.1, 1.0),
    synthetic_dir: Path = DEFAULT_SYN_DATA_DIR,
    sa_cached=None,
):
    """Compare 1-LR ADAM, Dual-LR ADAM, AdaP-ADAM, and L-BFGS-B across conditioning regimes."""
    case = build_model_3_geothermal_qtl()
    A_g, A_m, d_g, d_m, sig_g, sig_m = load_or_make_synthetic_data(
        case, 2.0, 42, UMBUL_NITI_IGRF, synthetic_dir=synthetic_dir
    )
    sa = sa_cached
    if sa is None:
        sa = run_self_adaptive_joint_inversion(
            case.mesh, A_g, d_g, sig_g, A_m, d_m, sig_m, chi2_tol=CHI2_TOL, device=device
        )
    w_zg = sensitivity_depth_weight(A_g, 1.0 / sig_g, gamma=0.5)
    w_zm = sensitivity_depth_weight(A_m, 1.0 / sig_m, gamma=0.5)
    base = JointInversionProblem(
        mesh=case.mesh,
        A_g=A_g,
        d_g=d_g,
        sigma_g=sig_g,
        A_m=A_m,
        d_m=d_m,
        sigma_m=sig_m,
        w_zg=w_zg,
        w_zm=w_zm,
        lambda_g=sa.lambda_g,
        lambda_m=sa.lambda_m,
        lambda_cg=sa.lambda_cg,
        eps_g_override=sa.eps_g,
        eps_m_override=sa.eps_m,
    )

    rows = []
    for s in scales:
        prob = base.with_weights(
            lambda_g=s * sa.lambda_g, lambda_m=s * sa.lambda_m, lambda_cg=s * sa.lambda_cg
        )
        res_l = solve_lbfgsb(prob, solver_label="Jacobi L-BFGS-B")
        res_1 = solve_standard_adam_cpu(prob, lr_g=0.005, lr_m=0.005, solver_label="Standard ADAM (1-LR)")
        res_2 = solve_standard_adam_cpu(prob, lr_g=0.008, lr_m=0.0008, solver_label="Dual-LR ADAM (Tuned)")
        res_p = _solve_proposed(prob, device=device)
        phi_ref = res_l.final_metrics["phi_total"]
        for res in (res_1, res_2, res_p, res_l):
            mr_g = model_recovery_metrics(case.rho_true, res.m_g, case.mesh)
            mr_m = model_recovery_metrics(case.chi_true, res.m_m, case.mesh)
            phi_gap = 100.0 * (res.final_metrics["phi_total"] - phi_ref) / max(abs(phi_ref), 1e-12)
            rows.append({
                "lambda_scale": s,
                "solver": res.solver_name,
                "phi_total": res.final_metrics["phi_total"],
                "phi_gap_pct": phi_gap,
                "chi2_g": res.final_metrics["chi2_g"],
                "chi2_m": res.final_metrics["chi2_m"],
                "tau_hat_rms": res.final_metrics["tau_hat_rms"],
                "rho_r": mr_g["pearson_r"],
                "chi_r": mr_m["pearson_r"],
                "n_iters": res.n_iters,
                "converged": res.converged,
                "runtime_sec": res.runtime_sec,
            })
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "optimizer_regime_sensitivity_model3.csv", index=False)
    plot_regime_sensitivity(
        df,
        title="Model 3: Optimizer Objective Gap vs Regularization Strength",
        save_path=str(out_dir / "optimizer_regime_sensitivity_model3.png"),
    )
    return df


def run_25d_strike_sensitivity(out_dir: Path):
    case = build_model_0_single_block()
    rows = []
    for az_name, az in [("N-S (0.0 deg)", 0.0), ("P1 Field (63.4 deg)", 63.4), ("P2 Field (117.7 deg)", 117.7)]:
        g_2d = gravity_kernel_2d(case.mesh, case.obs_x, case.obs_z) @ case.rho_true
        m_2d = magnetic_kernel_2d(case.mesh, case.obs_x, case.obs_z, UMBUL_NITI_IGRF, az) @ case.chi_true
        for Y in [250.0, 500.0, 1000.0, 2000.0, 5000.0]:
            g_25 = gravity_kernel_25d(case.mesh, case.obs_x, case.obs_z, Y) @ case.rho_true
            m_25 = (
                magnetic_kernel_25d(case.mesh, case.obs_x, case.obs_z, Y, UMBUL_NITI_IGRF, az)
                @ case.chi_true
            )
            rows.append({
                "azimuth": az_name,
                "half_strike_Y_m": Y,
                "grav_25d_rel_err_pct": 100.0 * float(np.linalg.norm(g_25 - g_2d) / np.linalg.norm(g_2d)),
                "mag_25d_rel_err_pct": 100.0 * float(np.linalg.norm(m_25 - m_2d) / np.linalg.norm(m_2d)),
            })
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "strike_25d_sensitivity_with_My.csv", index=False)
    return df


def main():
    parser = argparse.ArgumentParser(description="Experiment 02: Self-Adaptive Synthetic Benchmark Suite")
    parser.add_argument("--synthetic-dir", type=Path, default=DEFAULT_SYN_DATA_DIR)
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "outputs")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    args = parser.parse_args()

    syn_dir = args.out_dir / "01_synthetic"
    syn_dir.mkdir(parents=True, exist_ok=True)

    all_rows = []
    sa_model3_2pct = None
    cases = [
        (build_model_0_single_block(), False),
        (build_model_1_normal_fault(), False),
        (build_model_2_horst_graben(), False),
        (build_model_3_geothermal_qtl(), True),
        (build_model_4_noncoincident_safeguard(), False),
    ]
    for case, with_fista in cases:
        print(f"\n>>> Running {case.name} (2% noise, I=-27.42 deg, device={args.device})...", flush=True)
        rows, sa = run_single_synthetic_case(
            case,
            syn_dir,
            noise_pct=2.0,
            device=args.device,
            include_gn_fista=with_fista,
            synthetic_dir=args.synthetic_dir,
        )
        if case.name == "Model_3_Geothermal_QTl":
            sa_model3_2pct = sa
        print(
            f"    SA-AdaP-CG selected: λg={sa.lambda_g:.1f}, λm={sa.lambda_m:.1f}, "
            f"λCG={sa.lambda_cg:.1f} (total SA time={sa.total_runtime_sec:.2f}s)",
            flush=True,
        )
        all_rows.extend(rows)
        for r in rows:
            print(
                f"    {r['solver']:26s} | phi={r['phi_total']:.5f} (gap {r['phi_gap_to_lbfgsb_pct']:+.4f}%) | "
                f"chi2=({r['chi2_g']:.2f},{r['chi2_m']:.2f}) | rho_r={r['rho_r']:.3f} chi_r={r['chi_r']:.3f} | "
                f"tau={r['tau_hat_rms']:.4f} | Sil={r['silhouette']:.3f} | "
                f"it={r['n_iters']:4d} | conv={r['converged']} | t={r['runtime_sec']:.2f}s",
                flush=True,
            )

    # Morozov noise sweep (1%, 5%, 10%) + 0% noiseless L-curve resolution test
    m3 = build_model_3_geothermal_qtl()
    for npct in [0.0, 1.0, 5.0, 10.0]:
        mode_lbl = "Noiseless L-Curve" if npct == 0.0 else f"Morozov {npct:.0f}% noise"
        print(f"\n>>> Running Model 3 Sensitivity ({mode_lbl})...", flush=True)
        rows, _ = run_single_synthetic_case(
            m3,
            syn_dir,
            noise_pct=npct,
            device=args.device,
            run_tradeoff_check=False,
            synthetic_dir=args.synthetic_dir,
        )
        all_rows.extend(rows)
        for r in rows:
            if r["solver"].startswith(("Uncoupled", "AdaP-ADAM", "Jacobi")):
                print(
                    f"    {r['solver']:26s} | λ=({r['lambda_g']:.0f},{r['lambda_m']:.0f},{r['lambda_cg']:.1f}) | "
                    f"chi2=({r['chi2_g']:.2f},{r['chi2_m']:.2f}) | rho_r={r['rho_r']:.3f} "
                    f"chi_r={r['chi_r']:.3f} | tau={r['tau_hat_rms']:.4f} | conv={r['converged']}",
                    flush=True,
                )

    pd.DataFrame(all_rows).to_csv(syn_dir / "synthetic_benchmark_summary.csv", index=False)

    print("\n>>> Optimizer vs Regularization-Strength Regime Experiment (Model 3, 2% noise)...", flush=True)
    df_reg = run_regime_sensitivity(
        syn_dir,
        device=args.device,
        synthetic_dir=args.synthetic_dir,
        sa_cached=sa_model3_2pct,
    )
    print(
        df_reg[["lambda_scale", "solver", "phi_gap_pct", "rho_r", "chi_r", "n_iters", "converged", "runtime_sec"]]
        .to_string(index=False)
    )

    df_25d = run_25d_strike_sensitivity(syn_dir)
    print("\n=== 2.5D Finite-Strike Sensitivity (with M_y) ===")
    print(df_25d.to_string(index=False))
    print(f"\n[DONE] Synthetic suite saved to {syn_dir}")


if __name__ == "__main__":
    main()
