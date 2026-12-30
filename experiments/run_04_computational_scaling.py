#!/usr/bin/env python3
"""
Experiment 04: Computational Scaling Benchmark (Sequential NumPy CPU vs Batched/Single PyTorch):
  1. Batched Multi-Start / Multi-lambda_cg Throughput (B = 1, 4, 8, 16, 32, 64)
     comparing sequential CPU against batched Kronecker-factored PyTorch (float64 & float32).
  2. Mesh-Resolution Scaling (M = 1,200; 4,800; 10,800 cells) quantifying setup_time vs
     solve_time across target compute backends (CPU or CUDA GPU).

Usage:
    python experiments/run_04_gpu_scaling.py --device auto --out-dir outputs
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from gravmag_joint.constants import UMBUL_NITI_IGRF  # noqa: E402
from gravmag_joint.forward.gravity import gravity_kernel_2d  # noqa: E402
from gravmag_joint.forward.magnetic import magnetic_kernel_2d  # noqa: E402
from gravmag_joint.inversion.objective import JointInversionProblem  # noqa: E402
from gravmag_joint.inversion.solvers_cpu import solve_adap_adam_cpu  # noqa: E402
from gravmag_joint.inversion.solvers_torch import (  # noqa: E402
    TORCH_AVAILABLE,
    resolve_torch_device,
    solve_adap_adam_batched_torch,
    solve_adap_adam_torch,
)
from gravmag_joint.mesh import make_uniform_mesh  # noqa: E402
from gravmag_joint.plotting.figures import set_pub_style  # noqa: E402
from gravmag_joint.regularization.depth_weighting import sensitivity_depth_weight  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_mesh_problem(nx: int, nz: int, n_obs: int = 81):
    rng = np.random.default_rng(42)
    mesh = make_uniform_mesh(0.0, 2000.0, nx, 0.0, 600.0, nz)
    obs_x = np.linspace(100.0, 1900.0, n_obs)
    obs_z = np.full_like(obs_x, -1.5)
    A_g = gravity_kernel_2d(mesh, obs_x, obs_z)
    A_m = magnetic_kernel_2d(mesh, obs_x, obs_z, UMBUL_NITI_IGRF)
    X, Z = mesh.cell_centers_grid()
    mask = ((X >= 600) & (X <= 1400) & (Z >= 120) & (Z <= 340)).ravel()
    rho_t = np.where(mask, 0.35, 0.0)
    chi_t = np.where(mask, 0.025, 0.0)
    dg_c, dm_c = A_g @ rho_t, A_m @ chi_t
    sig_g = 0.02 * float(np.ptp(dg_c))
    sig_m = 0.02 * float(np.ptp(dm_c))
    d_g = dg_c + rng.normal(0.0, sig_g, n_obs)
    d_m = dm_c + rng.normal(0.0, sig_m, n_obs)
    w_zg = sensitivity_depth_weight(A_g, 1.0 / sig_g, gamma=0.5)
    w_zm = sensitivity_depth_weight(A_m, 1.0 / sig_m, gamma=0.5)
    return JointInversionProblem(
        mesh=mesh,
        A_g=A_g,
        d_g=d_g,
        sigma_g=sig_g,
        A_m=A_m,
        d_m=d_m,
        sigma_m=sig_m,
        w_zg=w_zg,
        w_zm=w_zm,
        lambda_g=800.0,
        lambda_m=1800.0,
        lambda_cg=80.0,
    )


def run_scaling_benchmark(out_dir: Path, device: str = "auto", n_iters: int = 300):
    if not TORCH_AVAILABLE:
        raise RuntimeError("PyTorch is required for Experiment 04. Install via `pip install torch`.")
    sc_dir = out_dir / "04_computational_scaling"
    sc_dir.mkdir(parents=True, exist_ok=True)
    dev = resolve_torch_device(device)
    print(f"=== Experiment 04: Batched & Mesh Scaling Benchmark (target torch device={dev}) ===")

    # 1. Batched multi-lambda_cg sweep on standard 50x24 = 1,200-cell mesh
    prob_std = _make_mesh_problem(50, 24, n_obs=61)
    # Brief warmup (eliminates first-call BLAS/CUDA allocator & JIT jitter)
    _ = solve_adap_adam_cpu(prob_std, max_iters=10, continuation_stages=None, check_every=20)
    _ = solve_adap_adam_torch(
        prob_std, max_iters=10, continuation_stages=None, check_every=20, device=dev, use_float64=True
    )
    _ = solve_adap_adam_torch(
        prob_std, max_iters=10, continuation_stages=None, check_every=20, device=dev, use_float64=False
    )
    # Single CPU reference time (1 solve of n_iters)
    r_cpu1 = solve_adap_adam_cpu(prob_std, max_iters=n_iters, continuation_stages=None, check_every=n_iters + 1)
    t_cpu_single = r_cpu1.runtime_sec

    batch_rows = []
    for B in [1, 4, 8, 16, 32, 64]:
        lcgs = np.geomspace(1.0, 1000.0, B).tolist()
        t_seq_est = B * t_cpu_single
        for use_f64, prec in [(True, "float64"), (False, "float32")]:
            res_b = solve_adap_adam_batched_torch(
                prob_std, lambda_cg_values=lcgs, max_iters=n_iters, device=dev, use_float64=use_f64
            )
            wall_tot = sum(r.runtime_sec for r in res_b)
            setup_tot = sum(r.setup_time_sec for r in res_b)
            speedup = t_seq_est / max(wall_tot, 1e-9)
            batch_rows.append({
                "batch_B": B,
                "device": dev,
                "precision": prec,
                "cpu_seq_est_sec": t_seq_est,
                "batched_solve_sec": wall_tot,
                "batched_setup_sec": setup_tot,
                "ms_per_inversion": 1000.0 * wall_tot / B,
                "speedup_vs_seq_cpu": speedup,
            })
            print(
                f"  Batch B={B:2d} ({dev:4s} {prec}) | solve={wall_tot:.3f}s "
                f"({1000*wall_tot/B:5.1f} ms/inv) | vs seq CPU={speedup:5.2f}x"
            )

    df_batch = pd.DataFrame(batch_rows)
    df_batch.to_csv(sc_dir / "batched_scaling_benchmark.csv", index=False)

    # 2. Mesh-resolution scaling (1,200 -> 4,800 -> 10,800 cells)
    mesh_rows = []
    for nx, nz in [(50, 24), (100, 48), (150, 72)]:
        M = nx * nz
        prob_m = _make_mesh_problem(nx, nz, n_obs=81)
        rc = solve_adap_adam_cpu(prob_m, max_iters=n_iters, continuation_stages=None, check_every=n_iters + 1)
        rt64 = solve_adap_adam_torch(
            prob_m, max_iters=n_iters, continuation_stages=None, check_every=n_iters + 1, device=dev, use_float64=True
        )
        rt32 = solve_adap_adam_torch(
            prob_m, max_iters=n_iters, continuation_stages=None, check_every=n_iters + 1, device=dev, use_float64=False
        )
        mesh_rows.append({
            "nx": nx,
            "nz": nz,
            "n_cells": M,
            "device": dev,
            "cpu_solve_sec": rc.runtime_sec,
            "torch_f64_setup_sec": rt64.setup_time_sec,
            "torch_f64_solve_sec": rt64.runtime_sec,
            "torch_f32_setup_sec": rt32.setup_time_sec,
            "torch_f32_solve_sec": rt32.runtime_sec,
            "speedup_f64": rc.runtime_sec / max(rt64.runtime_sec, 1e-9),
            "speedup_f32": rc.runtime_sec / max(rt32.runtime_sec, 1e-9),
        })
        print(
            f"  Mesh M={M:5d} ({nx}x{nz}) | CPU={rc.runtime_sec:.3f}s | "
            f"{dev} f64={rt64.runtime_sec:.3f}s (setup {rt64.setup_time_sec:.3f}s) | "
            f"{dev} f32={rt32.runtime_sec:.3f}s"
        )

    df_mesh = pd.DataFrame(mesh_rows)
    df_mesh.to_csv(sc_dir / "mesh_scaling_benchmark.csv", index=False)

    # Plot 2-panel scaling figure
    set_pub_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.2), constrained_layout=True)
    for prec, col, mk in [("float64", "#1b9e77", "o-"), ("float32", "#1f5aa6", "s--")]:
        sub = df_batch[df_batch["precision"] == prec]
        ax1.plot(
            sub["batch_B"],
            sub["speedup_vs_seq_cpu"],
            mk,
            color=col,
            lw=1.8,
            label=f"Batched PyTorch {dev.upper()} ({prec})",
        )
    ax1.axhline(1.0, color="k", ls=":", lw=1.0, label="Sequential CPU Baseline (1x)")
    ax1.set_xscale("log", base=2)
    ax1.set_xlabel("Simultaneous Batch Size B (multi-λCG / multi-start)")
    ax1.set_ylabel("Speedup vs Sequential CPU (×)")
    ax1.set_title("Batched Parallel Throughput (M = 1,200 cells)")
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    ax2.plot(df_mesh["n_cells"], df_mesh["cpu_solve_sec"], "o-", color="#d95f02", lw=1.8, label="NumPy/SciPy CPU (f64)")
    ax2.plot(
        df_mesh["n_cells"],
        df_mesh["torch_f64_solve_sec"],
        "^-",
        color="#1b9e77",
        lw=1.8,
        label=f"PyTorch {dev.upper()} (f64)",
    )
    ax2.plot(
        df_mesh["n_cells"],
        df_mesh["torch_f32_solve_sec"],
        "s--",
        color="#1f5aa6",
        lw=1.8,
        label=f"PyTorch {dev.upper()} (f32)",
    )
    ax2.set_xlabel("Number of 2D Model Cells M")
    ax2.set_ylabel(f"Solve Time for {n_iters} Iters (s)")
    ax2.set_title("Single-Run Scaling vs Mesh Resolution")
    ax2.grid(True, alpha=0.3)
    ax2.legend()

    fig.suptitle(f"Computational Scaling Benchmark — AdaP-ADAM ({dev.upper()})", fontsize=11.5, fontweight="bold")
    fig.savefig(sc_dir / "fig_kronecker_batched_mesh_scaling.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[DONE] Scaling results saved to {sc_dir}")


def main():
    parser = argparse.ArgumentParser(description="Experiment 04: Batched & Mesh Computational Scaling Benchmark")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "outputs")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--iters", type=int, default=300)
    args = parser.parse_args()
    run_scaling_benchmark(args.out_dir, device=args.device, n_iters=args.iters)


if __name__ == "__main__":
    main()
