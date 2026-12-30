#!/usr/bin/env python3
"""
Experiment 03: Umbul Niti Geothermal Area Real Field Joint Inversion (Profiles P1 and P2)
using Self-Adaptive SA-AdaP-CG, convex-hull masking, station topography, distance-weighted
observational uncertainties, 2D FFT Blakely RTP/ASA, and lateral edge-uncertainty shading.

Reads directly from committed `data/umbul_niti/` station CSV tables.

Usage:
    python experiments/run_03_field_umbul_niti.py --device auto --out-dir outputs
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import TwoSlopeNorm  # noqa: E402

from gravmag_joint.constants import (  # noqa: E402
    HOTSPRING_KML_UTM,
    HOTSPRING_TESTPANAS_UTM,
    UMBUL_NITI_IGRF,
)
from gravmag_joint.forward.gravity import gravity_kernel_2d  # noqa: E402
from gravmag_joint.forward.magnetic import magnetic_kernel_2d  # noqa: E402
from gravmag_joint.inversion.adaptive import run_self_adaptive_joint_inversion  # noqa: E402
from gravmag_joint.inversion.objective import JointInversionProblem  # noqa: E402
from gravmag_joint.inversion.solvers_cpu import (  # noqa: E402
    solve_adap_adam_cpu,
    solve_lbfgsb,
    solve_standard_adam_cpu,
)
from gravmag_joint.inversion.solvers_torch import (  # noqa: E402
    TORCH_AVAILABLE,
    resolve_torch_device,
    solve_adap_adam_torch,
)
from gravmag_joint.mesh import make_padded_mesh  # noqa: E402
from gravmag_joint.plotting.figures import (  # noqa: E402
    plot_convergence_comparison,
    plot_joint_comparison,
    plot_lambda_cg_tradeoff,
    set_pub_style,
)
from gravmag_joint.processing.field import (  # noqa: E402
    extract_convex_hull_profile,
    grid_field_maps,
)
from gravmag_joint.regularization.depth_weighting import sensitivity_depth_weight  # noqa: E402
from gravmag_joint.regularization.selection import sweep_lambda_cg_tradeoff  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
CHI2_TOL = 1.10


def plot_field_maps(
    maps: dict,
    grav_df: pd.DataFrame,
    mag_df: pd.DataFrame,
    profiles: list,
    save_path: str,
):
    """4-panel potential-field map: Gravity Residual, TMI Residual, 2D FFT RTP, and 3D ASA."""
    set_pub_style()
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 10.2), constrained_layout=True)

    panels = [
        (
            axes[0, 0],
            maps["g_res_grid"],
            maps["mask_g"],
            "RdBu_r",
            True,
            "Gravity Residual (Poly-1, mGal)",
            "mGal",
        ),
        (
            axes[0, 1],
            maps["m_res_grid"],
            maps["mask_m"],
            "RdBu_r",
            True,
            "Magnetic TMI Residual (QC, nT)",
            "nT",
        ),
        (
            axes[1, 0],
            maps["m_rtp_grid"],
            maps["mask_m"],
            "RdBu_r",
            True,
            "2D FFT RTP (Blakely 1995, I=-27.42°)",
            "nT",
        ),
        (
            axes[1, 1],
            maps["m_asa_grid"],
            maps["mask_m"],
            "viridis",
            False,
            "3D Analytic Signal Amplitude (ASA)",
            "nT/m",
        ),
    ]

    for ax, grid, mask, cmap, diverging, title, unit in panels:
        masked = np.where(mask, grid, np.nan)
        if diverging:
            vmax = float(np.nanpercentile(np.abs(masked), 98))
            norm = TwoSlopeNorm(0.0, vmin=-vmax, vmax=vmax)
            im = ax.pcolormesh(maps["EE"], maps["NN"], masked, cmap=cmap, norm=norm, shading="auto")
        else:
            vmax = float(np.nanpercentile(masked, 98))
            im = ax.pcolormesh(maps["EE"], maps["NN"], masked, cmap=cmap, vmin=0.0, vmax=vmax, shading="auto")
        fig.colorbar(im, ax=ax, shrink=0.85, label=unit)

        ax.scatter(grav_df["utm_e"], grav_df["utm_n"], s=20, c="k", marker="o", label="Grav (25)")
        ax.scatter(
            mag_df["utm_e"],
            mag_df["utm_n"],
            s=14,
            c="none",
            edgecolors="dimgray",
            marker="^",
            label="Mag (49)",
        )
        ax.scatter(
            [HOTSPRING_KML_UTM[0]],
            [HOTSPRING_KML_UTM[1]],
            s=110,
            c="gold",
            edgecolors="k",
            marker="*",
            zorder=10,
            label="Hot Spring (KML)",
        )
        ax.scatter(
            [HOTSPRING_TESTPANAS_UTM[0]],
            [HOTSPRING_TESTPANAS_UTM[1]],
            s=55,
            c="orange",
            edgecolors="k",
            marker="D",
            zorder=9,
            label="TestPanas.txt",
        )

        for prof in profiles:
            ax.plot(
                [prof.start_utm[0], prof.end_utm[0]],
                [prof.start_utm[1], prof.end_utm[1]],
                "k-",
                lw=2.2,
            )
            ax.text(prof.start_utm[0], prof.start_utm[1], f" {prof.name}a", fontsize=8.5, fontweight="bold")
            ax.text(prof.end_utm[0], prof.end_utm[1], f" {prof.name}b", fontsize=8.5, fontweight="bold")

        ax.set_title(title)
        ax.set_xlabel("UTM Easting (m, Zone 48S)")
        ax.set_ylabel("UTM Northing (m)")
        ax.set_aspect("equal")
        ax.grid(True, alpha=0.25)

    axes[0, 0].legend(loc="upper left", fontsize=7.5, framealpha=0.88)
    fig.suptitle(
        "Umbul Niti Geothermal Area (South Lampung) — Convex-Hull Masked Potential Field Maps",
        fontsize=12,
        fontweight="bold",
    )
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def run_field_inversion(data_dir: Path, out_dir: Path, device: str = "auto"):
    fld_dir = out_dir / "02_field_umbul_niti"
    fld_dir.mkdir(parents=True, exist_ok=True)

    grav_fp = data_dir / "gravity_qc_25stations.csv"
    mag_fp = data_dir / "magnetic_qc_49stations.csv"
    grav_df = pd.read_csv(grav_fp)
    mag_df = pd.read_csv(mag_fp)

    maps = grid_field_maps(grav_df, mag_df, grid_step_m=25.0, exclude_mag_spikes=True)
    p1 = extract_convex_hull_profile(
        maps, "P1", (534050.0, 9410600.0), (535550.0, 9411350.0), 55, HOTSPRING_KML_UTM
    )
    p2 = extract_convex_hull_profile(
        maps, "P2", (534000.0, 9411280.0), (535450.0, 9410520.0), 55, HOTSPRING_KML_UTM
    )

    plot_field_maps(maps, grav_df, mag_df, [p1, p2], str(fld_dir / "Fig_UmbulNiti_Maps_4Panel.png"))

    summary_rows = []
    for prof in [p1, p2]:
        print(
            f"\n>>> Field Profile {prof.name}: Length={prof.length_m:.1f} m (Convex Hull), "
            f"Az={prof.azimuth_deg:.1f}°, HotSpring @ s={prof.hotspring_proj_s_m:.1f} m "
            f"(offset={prof.hotspring_offset_m:.1f} m)"
        )
        mesh = make_padded_mesh(
            0.0,
            prof.length_m,
            dx_core=30.0,
            z_top=0.0,
            z_max=550.0,
            nz=22,
            pad_left=3,
            pad_right=3,
            pad_factor=1.35,
        )
        A_g = gravity_kernel_2d(mesh, prof.s_m, prof.obs_z_m)
        A_m = magnetic_kernel_2d(
            mesh, prof.s_m, prof.obs_z_m, UMBUL_NITI_IGRF, profile_azimuth_deg=prof.azimuth_deg
        )

        # End-to-end Self-Adaptive SA-AdaP-CG
        sa = run_self_adaptive_joint_inversion(
            mesh=mesh,
            A_g=A_g,
            d_g=prof.grav_res_mGal,
            sigma_g=prof.grav_sigma_mGal,
            A_m=A_m,
            d_m=prof.mag_res_nT,
            sigma_m=prof.mag_sigma_nT,
            chi2_tol=CHI2_TOL,
            device=device,
        )
        print(
            f"    SA-AdaP-CG selected: λg={sa.lambda_g:.1f}, λm={sa.lambda_m:.1f}, "
            f"λCG={sa.lambda_cg:.1f} (total SA time={sa.total_runtime_sec:.2f}s)"
        )
        sa.dghc_trace.to_csv(fld_dir / f"Field_{prof.name}_dghc_adaptive_trace.csv", index=False)
        sa.morozov_log.to_csv(fld_dir / f"Field_{prof.name}_morozov_log.csv", index=False)

        w_zg = sensitivity_depth_weight(A_g, 1.0 / prof.grav_sigma_mGal, gamma=0.5)
        w_zm = sensitivity_depth_weight(A_m, 1.0 / prof.mag_sigma_nT, gamma=0.5)
        prob_jnt = JointInversionProblem(
            mesh=mesh,
            A_g=A_g,
            d_g=prof.grav_res_mGal,
            sigma_g=prof.grav_sigma_mGal,
            A_m=A_m,
            d_m=prof.mag_res_nT,
            sigma_m=prof.mag_sigma_nT,
            w_zg=w_zg,
            w_zm=w_zm,
            lambda_g=sa.lambda_g,
            lambda_m=sa.lambda_m,
            lambda_cg=sa.lambda_cg,
            eps_g_override=sa.eps_g,
            eps_m_override=sa.eps_m,
        )

        # Independent L-BFGS-B trade-off curve verifying DGHC operating point
        m_unc_vec = np.concatenate([sa.uncoupled_result.m_g, sa.uncoupled_result.m_m])
        sweep_df = sweep_lambda_cg_tradeoff(
            prob_jnt.with_weights(lambda_cg=0.0), chi2_tol=sa.chi2_tol, m0_init=m_unc_vec
        )
        sweep_df.to_csv(fld_dir / f"Field_{prof.name}_lambda_cg_tradeoff.csv", index=False)
        plot_lambda_cg_tradeoff(
            sweep_df,
            sa.lambda_cg,
            sa.chi2_tol,
            title=f"Umbul Niti {prof.name}: DGHC Self-Adaptive vs Grid Trade-Off",
            save_path=str(fld_dir / f"Fig_Field_{prof.name}_lambda_cg_tradeoff.png"),
            dghc_point=(sa.lambda_cg, sa.joint_result.final_metrics["tau_hat_rms"]),
        )

        res_unc = sa.uncoupled_result
        res_1lr = solve_standard_adam_cpu(prob_jnt, lr_g=0.005, lr_m=0.005, solver_label="Standard ADAM (1-LR)")
        res_2lr = solve_standard_adam_cpu(prob_jnt, lr_g=0.008, lr_m=0.0008, solver_label="Dual-LR ADAM (Tuned)")
        dev = resolve_torch_device(device) if (device != "cpu" and TORCH_AVAILABLE) else "cpu"
        if dev.startswith("cuda"):
            import torch

            gpu_name = torch.cuda.get_device_name(0)
            res_adap = solve_adap_adam_torch(
                prob_jnt, device=dev, use_float64=True, solver_label=f"AdaP-ADAM ({gpu_name})"
            )
        else:
            res_adap = solve_adap_adam_cpu(prob_jnt, solver_label="AdaP-ADAM (Proposed)")
        res_lbfgs = solve_lbfgsb(prob_jnt, solver_label="Jacobi L-BFGS-B")
        results = [res_unc, res_1lr, res_2lr, res_adap, res_lbfgs]
        phi_ref = res_lbfgs.final_metrics["phi_total"]

        # Data-driven symmetric color limits clipped inside active core [0, length_m]
        x_cc = mesh.cell_centers_grid()[0].ravel()
        core_mask = (x_cc >= 0.0) & (x_cc <= prof.length_m)
        rho_p99 = np.percentile(np.abs(np.concatenate([r.m_g[core_mask] for r in results])), 99)
        chi_p99 = np.percentile(np.abs(np.concatenate([r.m_m[core_mask] for r in results])), 99)
        rho_lim = max(float(np.ceil(100.0 * rho_p99) / 100.0), 0.10)
        chi_lim = max(float(np.ceil(1000.0 * chi_p99) / 1000.0), 0.003)

        # Edge-uncertainty zone shading: outer 10% lateral margins of convex-hull profile
        edge_zone = (0.10 * prof.length_m, 0.90 * prof.length_m)
        plot_joint_comparison(
            mesh,
            prof.s_m,
            prof.grav_res_mGal,
            prof.mag_res_nT,
            [res_unc, res_1lr, res_adap, res_lbfgs],
            title=(
                f"Umbul Niti Field Profile {prof.name} (Az={prof.azimuth_deg:.1f}°, "
                f"L={prof.length_m:.0f} m, HotSpring @ {prof.hotspring_proj_s_m:.0f} m) | "
                f"SA-AdaP-CG λg={sa.lambda_g:.0f}, λm={sa.lambda_m:.0f}, λCG={sa.lambda_cg:.1f}"
            ),
            save_path=str(fld_dir / f"Fig_Field_{prof.name}_JointComparison.png"),
            rho_lim=rho_lim,
            chi_lim=chi_lim,
            sigma_g=prof.grav_sigma_mGal,
            x_clip=(0.0, prof.length_m),
            hotspring_x=prof.hotspring_proj_s_m,
            edge_mask_x=edge_zone,
        )
        plot_convergence_comparison(
            [res_1lr, res_2lr, res_adap, res_lbfgs],
            title=f"Umbul Niti Field Profile {prof.name} — Optimizer Convergence",
            save_path=str(fld_dir / f"Fig_Field_{prof.name}_Convergence.png"),
            chi2_tol=sa.chi2_tol,
        )

        for res in results:
            fm = res.final_metrics
            is_joint = not res.solver_name.startswith("Uncoupled")
            phi_gap = (
                100.0 * (fm["phi_total"] - phi_ref) / max(abs(phi_ref), 1e-12)
                if is_joint
                else np.nan
            )
            summary_rows.append({
                "profile": prof.name,
                "length_m": prof.length_m,
                "azimuth_deg": prof.azimuth_deg,
                "hotspring_s_m": prof.hotspring_proj_s_m,
                "solver": res.solver_name,
                "lambda_g": sa.lambda_g,
                "lambda_m": sa.lambda_m,
                "lambda_cg": sa.lambda_cg if is_joint else 0.0,
                "phi_total": fm["phi_total"],
                "phi_gap_to_lbfgsb_pct": phi_gap,
                "chi2_g": fm["chi2_g"],
                "chi2_m": fm["chi2_m"],
                "rms_g_mGal": fm["rms_g_mGal"],
                "rms_m_nT": fm["rms_m_nT"],
                "tau_hat_rms": fm["tau_hat_rms"],
                "rho_core_min": float(res.m_g[core_mask].min()),
                "rho_core_max": float(res.m_g[core_mask].max()),
                "chi_core_min": float(res.m_m[core_mask].min()),
                "chi_core_max": float(res.m_m[core_mask].max()),
                "n_iters": res.n_iters,
                "converged": res.converged,
                "runtime_sec": res.runtime_sec,
            })
            print(
                f"    {res.solver_name:24s} | phi={fm['phi_total']:.5f} (gap {phi_gap:+.4f}%) | "
                f"chi2=({fm['chi2_g']:.2f},{fm['chi2_m']:.2f}) | rms_g={fm['rms_g_mGal']:.3f} "
                f"rms_m={fm['rms_m_nT']:.2f} | tau={fm['tau_hat_rms']:.4f} | "
                f"it={res.n_iters:4d} | conv={res.converged} | t={res.runtime_sec:.2f}s"
            )

    pd.DataFrame(summary_rows).to_csv(fld_dir / "field_umbul_niti_summary.csv", index=False)
    print(f"\n[DONE] Field results & maps saved to {fld_dir}")


def main():
    parser = argparse.ArgumentParser(description="Experiment 03: Umbul Niti Real Field Joint Inversion")
    parser.add_argument("--data-dir", type=Path, default=REPO_ROOT / "data" / "umbul_niti")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "outputs")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    args = parser.parse_args()
    run_field_inversion(args.data_dir, args.out_dir, device=args.device)


if __name__ == "__main__":
    main()
