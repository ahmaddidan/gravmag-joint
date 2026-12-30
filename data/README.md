# Umbul Niti Geothermal Field Data (`data/umbul_niti/`)

This directory contains the forensically quality-controlled (QC) station tables extracted directly from the original field workbooks and KML file of the Umbul Niti geothermal survey (South Lampung, Indonesia, UTM Zone 48S), enabling 100% reproducible execution of `experiments/run_03_field_umbul_niti.py` without requiring Google Drive mounting or proprietary archive extraction.

## Files Included
- `gravity_qc_25stations.csv` — 25 Complete Bouguer Anomaly (CBA, $\rho_B = 2.0518\text{ g/cm}^3$) stations with both raw (`cba_raw_mGal`) and forensically QC'd (`cba_qc_mGal`) values (`T-1` digit transposition `+6.000 mGal`; `T-24` single-digit typo `-0.6667 mGal`).
- `magnetic_qc_49stations.csv` — 49 Total Magnetic Intensity (TMI) stations reduced with pure per-day diurnal correction and unified IGRF (`44213.0 nT`, $I = -27.42^\circ$, $D = +0.584^\circ$), documenting exact fixes (`ST-1`/`ST-10` triplet typos, `ST-12`/`ST-19` KML coordinate fixes, `ST-43..ST-49` cross-day Excel formula bug, and cultural spike flags `ST-13`, `ST-32`, `ST-40`).
- `kml_coordinates_utm48s.csv` — Official KML placemark coordinates projected to UTM Zone 48S (including `Manifesti Air Panas` at `(534670.41, 9410906.42)`).
- `raw_qc_audit_log.json` — Machine-readable provenance log of every deterministic QC correction.

## Re-running Raw Extraction & 2.5D ERT Validation (Optional)
If you have access to the original raw Excel/KML/RES2DINV `.dat` archive (`data/raw/`), run:
```bash
python experiments/run_01_raw_qc_and_ert.py --raw-dir data/raw --out-dir outputs
```
