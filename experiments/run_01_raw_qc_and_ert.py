#!/usr/bin/env python3
"""
Experiment 01: Raw Umbul Niti Data Quality Control (QC) and 2.5D Non-Linear
Gauss-Newton ERT Re-Inversion.

Usage:
    python experiments/run_01_raw_qc_and_ert.py --raw-dir /path/to/raw_umbul_niti --out-dir outputs
"""
import argparse
import glob
import json
import os
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import pandas as pd  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
EXP_DIR = Path(__file__).resolve().parent
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

from umbul_niti_qc import (  # noqa: E402
    load_raw_gravity_with_qc,
    load_raw_magnetic_with_qc,
    parse_kml_placemarks,
)

from gravmag_joint.plotting.figures import plot_ert_section  # noqa: E402
from gravmag_joint.validation.ert_25d import invert_ert_25d, parse_res2dinv_dat  # noqa: E402


def _find_one(root: Path, pattern: str):
    hits = sorted(glob.glob(str(root / "**" / pattern), recursive=True))
    return hits[0] if hits else None


def _sanitize_ert_slug(stem: str) -> str:
    """Convert raw RES2DINV filenames (e.g. '1. Lintasan 1 Wenner Schlumberger TOP') to clean ASCII slugs."""
    s = re.sub(r"^\d+\.\s*", "", stem.strip())
    s = re.sub(r"[^A-Za-z0-9]+", "_", s).strip("_").lower()
    return s or "ert_line"


def run_raw_qc_and_ert(raw_dir: Path, out_dir: Path, grav_xlsx: str = None):
    qc_dir = out_dir / "00_raw_qc"
    ert_dir = out_dir / "03_ert_reinversion"
    qc_dir.mkdir(parents=True, exist_ok=True)
    ert_dir.mkdir(parents=True, exist_ok=True)

    kml_fp = _find_one(raw_dir, "*AKUISISI*.kml") or _find_one(raw_dir, "*.kml")
    mag_fp = _find_one(raw_dir, "*Magnetik*.xlsx")
    grav_fp = grav_xlsx or _find_one(raw_dir, "Worksheet Geotermal.xlsx")

    if not (kml_fp and mag_fp and grav_fp):
        raise FileNotFoundError(
            f"Missing raw inputs under {raw_dir}: kml={kml_fp}, mag={mag_fp}, grav={grav_fp}"
        )

    print(f"[INFO] KML     : {kml_fp}")
    print(f"[INFO] Gravity : {grav_fp}")
    print(f"[INFO] Magnetic: {mag_fp}")

    kml_df = parse_kml_placemarks(kml_fp)
    grav_df, grav_logs = load_raw_gravity_with_qc(grav_fp, kml_df=kml_df)
    mag_df, mag_logs = load_raw_magnetic_with_qc(mag_fp, kml_df=kml_df)

    kml_df.to_csv(qc_dir / "kml_coordinates_utm48s.csv", index=False)
    grav_df.to_csv(qc_dir / "gravity_qc_25stations.csv", index=False)
    mag_df.to_csv(qc_dir / "magnetic_qc_49stations.csv", index=False)

    audit = {
        "kml_file": os.path.basename(kml_fp),
        "gravity_file": os.path.basename(grav_fp),
        "magnetic_file": os.path.basename(mag_fp),
        "n_gravity_stations": len(grav_df),
        "n_magnetic_stations": len(mag_df),
        "gravity_qc_log": grav_logs,
        "magnetic_qc_log": mag_logs,
        "gravity_cba_raw_range_mGal": [
            float(grav_df["cba_raw_mGal"].min()),
            float(grav_df["cba_raw_mGal"].max()),
        ],
        "gravity_cba_qc_range_mGal": [
            float(grav_df["cba_qc_mGal"].min()),
            float(grav_df["cba_qc_mGal"].max()),
        ],
        "magnetic_tmi_qc_range_nT": [
            float(mag_df["tmi_qc_nT"].min()),
            float(mag_df["tmi_qc_nT"].max()),
        ],
    }
    (qc_dir / "raw_qc_audit_log.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")

    print("\n=== RAW QC AUDIT LOG ===")
    for msg in grav_logs + mag_logs:
        print(" ", msg)

    dat_files = sorted(glob.glob(str(raw_dir / "**" / "*.dat"), recursive=True))
    print(f"\n=== 2.5D NON-LINEAR GAUSS-NEWTON ERT VALIDATION ({len(dat_files)} files) ===")
    ert_rows = []
    for dat_fp in dat_files:
        ds = parse_res2dinv_dat(dat_fp)
        res = invert_ert_25d(ds, n_iters=10, lam_init=2.0, lam_min=0.08, huber_k=0.18)
        slug = _sanitize_ert_slug(Path(dat_fp).stem)
        fig_path = ert_dir / f"fig_ert_25d_{slug}.png"
        plot_ert_section(res, str(fig_path))
        ert_rows.append({
            "file": os.path.basename(dat_fp),
            "title": ds.title,
            "spacing_m": ds.spacing_m,
            "n_data": len(ds.rho_a),
            "rms_robust_inlier_pct": res.rms_robust_pct,
            "rms_all_pct": res.rms_all_pct,
            "n_outliers_downweighted": res.n_outliers_downweighted,
            "rho_min_ohmm": float(res.rho_2d.min()),
            "rho_median_ohmm": float(pd.Series(res.rho_2d.ravel()).median()),
            "rho_max_ohmm": float(res.rho_2d.max()),
            "runtime_sec": res.runtime_sec,
            "figure": fig_path.name,
        })
        print(
            f"  {os.path.basename(dat_fp):42s} | N={len(ds.rho_a):3d} | "
            f"RMS_inlier={res.rms_robust_pct:5.2f}% | RMS_all={res.rms_all_pct:5.2f}% | "
            f"Outliers={res.n_outliers_downweighted:3d} | "
            f"rho=[{res.rho_2d.min():.1f}, {res.rho_2d.max():.1f}] ohm.m | t={res.runtime_sec:.1f}s"
        )

    if ert_rows:
        pd.DataFrame(ert_rows).to_csv(ert_dir / "ert_reinversion_summary.csv", index=False)
    print(f"\n[DONE] QC tables -> {qc_dir} | ERT sections -> {ert_dir}")


def main():
    parser = argparse.ArgumentParser(description="Experiment 01: Raw Data QC & 2.5D ERT Re-Inversion")
    parser.add_argument("--raw-dir", type=Path, default=REPO_ROOT / "data" / "raw")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "outputs")
    parser.add_argument("--grav-xlsx", default=None)
    args = parser.parse_args()
    run_raw_qc_and_ert(args.raw_dir, args.out_dir, grav_xlsx=args.grav_xlsx)


if __name__ == "__main__":
    main()
