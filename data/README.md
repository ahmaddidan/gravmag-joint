# Benchmark and Field Datasets (`data/`)

This directory bundles both the reproducible synthetic datasets and the quality-controlled Umbul Niti field tables required to execute all experiments directly from the repository.

## 1. Synthetic Benchmark Datasets (`data/synthetic/`)

Contains 9 ASCII observation files (`Data_Synthetic_Model_*.txt`), a JSON manifest (`synthetic_catalog.json`), and a catalog table (`data/synthetic/README.md`) covering Models 0–4 at 2% Gaussian noise plus the Model 3 noise-sensitivity sweep (0%, 1%, 5%, and 10%). Regenerate via:
```bash
python experiments/generate_synthetic_data.py --out-dir data/synthetic
```

## 2. Umbul Niti Geothermal Field Data (`data/umbul_niti/`)

Quality-controlled station tables extracted from the field acquisition workbooks and KML placemarks of the Umbul Niti geothermal survey (South Lampung, Indonesia, WGS84 / UTM Zone 48S), enabling direct execution of `experiments/run_03_field_umbul_niti.py`:

- `gravity_qc_25stations.csv` — 25 Complete Bouguer Anomaly (CBA, $\rho_B = 2.0518\text{ g/cm}^3$) stations containing raw (`cba_raw_mGal`) and quality-controlled (`cba_qc_mGal`) values (`T-1` digit transposition `+6.000 mGal`; `T-24` single-digit typo `-0.6667 mGal`; `T-5` flagged as `KML_OFFSET_1083M_RETAINED` where recorded UTM/Lat-Lon agree internally 1,083 m NNE of the planned KML waypoint).
- `magnetic_qc_49stations.csv` — 49 Total Magnetic Intensity (TMI) stations reduced with per-day diurnal base curves and unified IGRF (`44213.0 nT`, $I = -27.42^\circ$, $D = +0.584^\circ$), documenting triplet corrections (`ST-1`, `ST-10`), KML coordinate restorations (`ST-12`, `ST-19`), Day-2 diurnal formula fixes (`ST-43..ST-49`), and high-gradient cultural spike flags (`ST-13`, `ST-32`, `ST-40`).
- `kml_coordinates_utm48s.csv` — KML placemark coordinates projected to UTM Zone 48S (including `Manifesti Air Panas` at `(534670.41, 9410906.42)`).
- `raw_qc_audit_log.json` — Machine-readable provenance log of all deterministic QC corrections and flags.

## Re-running Raw Extraction and 2.5D ERT Re-Inversion (Optional)

If you have access to the original raw Excel/KML/RES2DINV `.dat` archive (`data/raw/`), run:
```bash
python experiments/run_01_raw_qc_and_ert.py --raw-dir data/raw --out-dir outputs
```
