"""Tests for Umbul Niti QC dataset integrity and optional raw Excel/KML reproduction."""
import os
from pathlib import Path

import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_committed_umbul_niti_qc_datasets_integrity():
    """Verify QC'd Umbul Niti station CSVs bundled in data/umbul_niti/."""
    data_dir = REPO_ROOT / "data" / "umbul_niti"
    gdf = pd.read_csv(data_dir / "gravity_qc_25stations.csv")
    mdf = pd.read_csv(data_dir / "magnetic_qc_49stations.csv")
    kdf = pd.read_csv(data_dir / "kml_coordinates_utm48s.csv")

    assert len(gdf) == 25
    assert len(mdf) == 49
    assert not gdf[["utm_e", "utm_n", "elev_m", "cba_qc_mGal"]].isna().any().any()
    assert not mdf[["utm_e", "utm_n", "elev_m", "tmi_qc_nT"]].isna().any().any()

    # Deterministic gravity typo fixes and T-5 KML offset flag
    t1 = gdf[gdf["station"] == "T-1"].iloc[0]
    t24 = gdf[gdf["station"] == "T-24"].iloc[0]
    t5 = gdf[gdf["station"] == "T-5"].iloc[0]
    assert abs((t1["cba_qc_mGal"] - t1["cba_raw_mGal"]) - 6.0) < 1e-6
    assert abs((t24["cba_qc_mGal"] - t24["cba_raw_mGal"]) - (-2.0 / 3.0)) < 1e-6
    assert "KML_OFFSET_1083M_RETAINED" in str(t5["qc_flag"])

    # Magnetic QC flags and KML hot spring coordinate
    for st, flag in [
        ("ST-1", "TRIPLET_FIXED"),
        ("ST-10", "TRIPLET_FIXED"),
        ("ST-12", "COORD_FIXED"),
        ("ST-19", "COORD_FIXED"),
        ("ST-43", "DIURNAL_DAY_FIXED"),
    ]:
        assert flag in mdf[mdf["station"] == st].iloc[0]["qc_flag"]

    hs = kdf[kdf["name"].str.contains("Panas", case=False)].iloc[0]
    assert abs(hs["utm_e"] - 534670.41) < 1.0 and abs(hs["utm_n"] - 9410906.42) < 1.0


def test_raw_excel_and_kml_qc_reproduction():
    """Re-run raw QC from original Excel/KML when UMBUL_NITI_RAW_DIR (or data/raw) is available."""
    raw_root = Path(os.environ.get("UMBUL_NITI_RAW_DIR", str(REPO_ROOT / "data" / "raw")))
    grav_fp = raw_root / "rar_extracted" / "Geotermal" / "Worksheet Geotermal.xlsx"
    mag_fp = raw_root / "Pengolahan Geotermal Magnetik A.xlsx"
    kml_fp = raw_root / "AKUISISI_GEOFISIKA_GEOTHERMAL.kml"
    if not (grav_fp.exists() and mag_fp.exists() and kml_fp.exists()):
        pytest.skip("Optional raw Excel/KML archive not present (set UMBUL_NITI_RAW_DIR to enable).")

    import sys

    exp_dir = str(REPO_ROOT / "experiments")
    if exp_dir not in sys.path:
        sys.path.insert(0, exp_dir)
    from umbul_niti_qc import (
        load_raw_gravity_with_qc,
        load_raw_magnetic_with_qc,
        parse_kml_placemarks,
    )

    kml_df = parse_kml_placemarks(str(kml_fp))
    gdf, _ = load_raw_gravity_with_qc(str(grav_fp), kml_df=kml_df)
    mdf, _ = load_raw_magnetic_with_qc(str(mag_fp), kml_df=kml_df)
    assert len(gdf) == 25 and len(mdf) == 49
    assert "KML_OFFSET_1083M_RETAINED" in str(gdf[gdf["station"] == "T-5"].iloc[0]["qc_flag"])
    assert "DIURNAL_DAY_FIXED" in mdf[mdf["station"] == "ST-49"].iloc[0]["qc_flag"]
