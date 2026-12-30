#!/usr/bin/env python3
"""
Standalone Synthetic Benchmark Data Generator (`experiments/generate_synthetic_data.py`).

Generates all 9 reproducible 2D gravity and magnetic synthetic datasets (Models 0-4
at 2% noise, plus Model 3 noise-sensitivity sweep at 0%, 1%, 5%, 10% noise) from
closed-form 2D potential-field forward modeling (UMBUL_NITI_IGRF: I=-27.42 deg,
D=+0.584 deg, B0=44,213 nT) and writes ASCII tables under `data/synthetic/`.

Usage:
    python experiments/generate_synthetic_data.py --out-dir data/synthetic
"""
import argparse
import json
from pathlib import Path

from gravmag_joint.benchmarks.io import (
    generate_synthetic_observations,
    save_synthetic_dataset_txt,
    synthetic_dataset_filename,
)
from gravmag_joint.benchmarks.synthetic_models import (
    build_model_0_single_block,
    build_model_1_normal_fault,
    build_model_2_horst_graben,
    build_model_3_geothermal_qtl,
    build_model_4_noncoincident_safeguard,
)
from gravmag_joint.constants import UMBUL_NITI_IGRF

REPO_ROOT = Path(__file__).resolve().parents[1]


def generate_all_synthetic_datasets(out_dir: Path, seed: int = 42) -> list:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    specs = [
        (build_model_0_single_block(), 2.0),
        (build_model_1_normal_fault(), 2.0),
        (build_model_2_horst_graben(), 2.0),
        (build_model_3_geothermal_qtl(), 2.0),
        (build_model_4_noncoincident_safeguard(), 2.0),
        (build_model_3_geothermal_qtl(), 0.0),
        (build_model_3_geothermal_qtl(), 1.0),
        (build_model_3_geothermal_qtl(), 5.0),
        (build_model_3_geothermal_qtl(), 10.0),
    ]

    catalog = []
    for case, noise_pct in specs:
        obs = generate_synthetic_observations(
            case,
            noise_pct=noise_pct,
            seed=seed,
            field=UMBUL_NITI_IGRF,
            profile_azimuth_deg=0.0,
        )
        fname = synthetic_dataset_filename(case.name, noise_pct)
        fpath = save_synthetic_dataset_txt(obs, out_dir / fname, description=case.description)
        entry = {
            "filename": fname,
            "model_name": case.name,
            "description": case.description,
            "noise_pct": noise_pct,
            "seed": seed,
            "n_stations": int(len(obs.obs_x)),
            "sigma_g_mGal": float(obs.sigma_g[0]),
            "sigma_m_nT": float(obs.sigma_m[0]),
            "grav_ptp_mGal": float(obs.d_g_clean.max() - obs.d_g_clean.min()),
            "tmi_ptp_nT": float(obs.d_m_clean.max() - obs.d_m_clean.min()),
        }
        catalog.append(entry)
        print(
            f"[GENERATED] {fpath.name:56s} | N={entry['n_stations']} | "
            f"sig_g={entry['sigma_g_mGal']:.4f} mGal | sig_m={entry['sigma_m_nT']:.2f} nT"
        )

    (out_dir / "synthetic_catalog.json").write_text(json.dumps(catalog, indent=2), encoding="utf-8")

    readme = [
        "# Reproducible Synthetic Benchmark Datasets (`data/synthetic/`)",
        "",
        "Generated from closed-form 2D Talwani/Blakely gravity and magnetic forward kernels",
        f"(South Lampung ambient field: $I = {UMBUL_NITI_IGRF.inclination_deg}^\\circ$, "
        f"$D = {UMBUL_NITI_IGRF.declination_deg}^\\circ$, $B_0 = {UMBUL_NITI_IGRF.B0_nT:.0f}\\text{{ nT}}$)",
        "by running:",
        "```bash",
        "python experiments/generate_synthetic_data.py --out-dir data/synthetic",
        "```",
        "",
        "## Dataset Catalog",
        "| File | Model | Noise (%) | Stations | $\\sigma_g$ (mGal) | $\\sigma_m$ (nT) |",
        "| :--- | :--- | :---: | :---: | :---: | :---: |",
    ]
    for e in catalog:
        noise_lbl = "0%*" if e["noise_pct"] == 0.0 else f"{e['noise_pct']:g}%"
        readme.append(
            f"| `{e['filename']}` | `{e['model_name']}` | {noise_lbl} | {e['n_stations']} | "
            f"{e['sigma_g_mGal']:.4f} | {e['sigma_m_nT']:.2f} |"
        )
    readme.extend([
        "",
        "*Note: For the noiseless (`0%`) resolution test, zero Gaussian noise is added to the",
        "observations; the tabulated $\\sigma_g$ and $\\sigma_m$ values equal 1% of the clean",
        "peak-to-peak signal solely as nominal nondimensionalization weights for the L-curve",
        "inversion.",
    ])
    (out_dir / "README.md").write_text("\n".join(readme) + "\n", encoding="utf-8")
    return catalog


def main():
    parser = argparse.ArgumentParser(
        description="Generate reproducible 2D synthetic gravity-magnetic benchmark datasets"
    )
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "data" / "synthetic")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    generate_all_synthetic_datasets(args.out_dir, seed=args.seed)
    print(f"\n[DONE] Synthetic catalog & 9 ASCII datasets saved to {args.out_dir}")


if __name__ == "__main__":
    main()
