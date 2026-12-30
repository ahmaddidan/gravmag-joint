"""
Raw Field Data Extraction and Quality Control (QC) for Umbul Niti, South Lampung.

All coordinates, elevations, gravity readings, magnetic readings, and ERT data
are extracted directly from the original field acquisition workbooks and KML
files, recording every deterministic correction in a structured audit log.

Documented Raw-Data Corrections and Flags:
  1. Gravity (`Worksheet Geotermal.xlsx`, sheets `31 Oct 2026`, `01 Nov 2026`, `SBA - CBA`):
     - T-1 (31 Oct): raw triplets G1=1587.2033, G2=1578.2009, G3=1578.2058 mGal.
       G2 and G3 contain an integer digit transposition (`1587` -> `1578`,
       -9.0000 mGal each, while fractional digits agree within 0.005 mGal).
       Correcting G2 and G3 adds +6.0000 mGal to the T-1 mean (CBA: 31.3955 -> 37.3955 mGal).
     - T-24 (01 Nov): raw triplets G1=1584.6589, G2=1584.6533, G3=1586.6505 mGal.
       G3 contains a single-digit transcription error (`1584` -> `1586`, +2.0000 mGal,
       while fractional digits agree within 0.008 mGal). Correcting G3 subtracts
       2/3 mGal from the T-24 mean (CBA: 36.8441 -> 36.1774 mGal).
     - T-5 (01 Nov): recorded UTM (534658, 9411348) and Lat/Lon (-5.325486, 105.312802)
       agree internally, but lie 1,083 m NNE of the planned KML station T-5
       (534203, 9410365). The station is retained at its recorded GPS location and
       explicitly flagged (`KML_OFFSET_1083M_RETAINED`) for audit transparency.
     - Day-1 drift sensitivity: Day-1 base closure is -3.21 mGal (vs +0.43 mGal
       on Day 2); both standard drift-corrected CBA and a Day-1 no-drift sensitivity
       column are exported.

  2. Magnetic (`Pengolahan Geotermal Magnetik A.xlsx`, sheet `Data Gabungan`):
     - ST-1 triplet: T1=44287.51, T2=44288.70, T3=44255.83 (T3 duplicates ST-3 T1).
       Averaging clean (T1, T2) raises Tobs by +10.76 nT.
     - ST-10 triplet: T1=44268.32, T2=44323.80, T3=44323.47 (T1 duplicates ST-15 T1).
       Averaging clean (T2, T3) raises Tobs by +18.44 nT.
     - Diurnal formula correction on ST-43..ST-49 and Day-2 reference:
       In the original workbook, Day-2 diurnal rows (N29:N52) subtracted Day-1 base
       $T$29 (44408.63 nT) instead of the Day-2 base (~44382.64 nT), and ST-43..ST-49
       referenced Day-1 base rows T23..T31 (~44408 nT) instead of Day-2 base rows
       (~44373 nT), creating an artificial -35 nT step along the northern margin.
       Day-1 also used IGRF=44204.66 nT whereas Day-2 used 44221.03 nT (+16.37 nT
       jump over <1 km). TMI is recomputed from raw (T1, T2, T3) using per-day base
       interpolation referenced to each day's base start and a unified IGRF (44213 nT).
     - Coordinate corrections verified against KML placemarks:
       * ST-12 UTMY: 9410644 (copied from ST-13) -> restored to KML 9410876.
       * ST-19 UTMY: raw 9441168 (extra digit) -> sheet TMI had 9411168 vs KML 9411675.

  3. Hot Spring Manifestation Coordinates (from original field files):
     - KML `Manifesti Air Panas`: lon=105.312916, lat=-5.329481 -> UTM48S (534670.41, 9410906.42)
     - `TestPanas.txt`: UTM48S (534665.00, 9410955.00)
"""
import math
import xml.etree.ElementTree as ET

import numpy as np
import openpyxl
import pandas as pd


def latlon_to_utm48s(lat_deg: float, lon_deg: float):
    """Exact WGS84 Geographic (lat, lon) -> UTM Zone 48S (Easting, Northing) in meters."""
    a = 6378137.0
    f = 1.0 / 298.257223563
    e2 = f * (2.0 - f)
    ep2 = e2 / (1.0 - e2)
    k0 = 0.9996
    lon0 = math.radians(105.0)
    phi = math.radians(lat_deg)
    lam = math.radians(lon_deg)
    N = a / math.sqrt(1.0 - e2 * math.sin(phi) ** 2)
    T = math.tan(phi) ** 2
    C = ep2 * math.cos(phi) ** 2
    A = math.cos(phi) * (lam - lon0)
    M = a * (
        (1.0 - e2 / 4.0 - 3.0 * e2 ** 2 / 64.0 - 5.0 * e2 ** 3 / 256.0) * phi
        - (3.0 * e2 / 8.0 + 3.0 * e2 ** 2 / 32.0 + 45.0 * e2 ** 3 / 1024.0) * math.sin(2.0 * phi)
        + (15.0 * e2 ** 2 / 256.0 + 45.0 * e2 ** 3 / 1024.0) * math.sin(4.0 * phi)
        - (35.0 * e2 ** 3 / 3072.0) * math.sin(6.0 * phi)
    )
    E = 500000.0 + k0 * N * (
        A + (1.0 - T + C) * A ** 3 / 6.0 + (5.0 - 18.0 * T + T ** 2 + 72.0 * C - 58.0 * ep2) * A ** 5 / 120.0
    )
    No = 10000000.0 + k0 * (
        M
        + N
        * math.tan(phi)
        * (
            A ** 2 / 2.0
            + (5.0 - T + 9.0 * C + 4.0 * C ** 2) * A ** 4 / 24.0
            + (61.0 - 58.0 * T + T ** 2 + 600.0 * C - 330.0 * ep2) * A ** 6 / 720.0
        )
    )
    return float(E), float(No)


def parse_kml_placemarks(kml_path: str) -> pd.DataFrame:
    """Parse all Placemark coordinates from AKUISISI_GEOFISIKA_GEOTHERMAL.kml into UTM 48S."""
    tree = ET.parse(kml_path)
    root = tree.getroot()
    ns = {"kml": "http://www.opengis.net/kml/2.2"}
    recs = []
    for pm in root.findall(".//kml:Placemark", ns):
        name = pm.findtext("kml:name", "", ns).strip()
        coord_txt = pm.findtext(".//kml:coordinates", "", ns).strip()
        pts = [p for p in coord_txt.split() if "," in p]
        if len(pts) == 1:
            lon, lat, *_ = map(float, pts[0].split(","))
            E, N = latlon_to_utm48s(lat, lon)
            recs.append({"name": name, "lon": lon, "lat": lat, "utm_e": E, "utm_n": N})
    return pd.DataFrame(recs)


def load_raw_gravity_with_qc(
    worksheet_xlsx_path: str,
    kml_df: pd.DataFrame = None,
    kml_offset_threshold_m: float = 250.0,
) -> tuple:
    """
    Extract all 25 gravity stations directly from `Worksheet Geotermal.xlsx`
    (sheets `31 Oct 2026`, `01 Nov 2026`, and `SBA - CBA`) with triplet and
    coordinate-offset quality control.

    Returns
    -------
    df : pd.DataFrame
        Columns: station, day, utm_e, utm_n, elev_m, g1, g2, g3, g_mean_raw, g_mean_qc,
                 drift_mGal, cba_raw_mGal, cba_qc_mGal, cba_qc_nod1drift_mGal,
                 kml_offset_m, qc_flag, qc_note
    audit_log : list of str
    """
    wb = openpyxl.load_workbook(worksheet_xlsx_path, data_only=True)
    ws_d1 = wb["31 Oct 2026"]
    ws_d2 = wb["01 Nov 2026"]
    ws_sc = wb["SBA - CBA"]

    kml_lookup = {}
    if kml_df is not None:
        for _, row in kml_df.iterrows():
            nm = str(row["name"]).strip()
            if nm.startswith("T-"):
                kml_lookup[nm] = (float(row["utm_e"]), float(row["utm_n"]))

    # Read raw triplets G1, G2, G3 per station directly from Day 1 and Day 2 acquisition sheets
    raw_triplets = {}
    for day, ws, r_start, r_end in [(1, ws_d1, 4, 15), (2, ws_d2, 5, 17)]:
        for r in range(r_start, r_end + 1):
            st = str(ws.cell(r, 2).value).strip()
            g1 = float(ws.cell(r, 7).value)
            g2 = float(ws.cell(r, 8).value)
            g3 = float(ws.cell(r, 9).value)
            raw_triplets[st] = (day, g1, g2, g3)

    recs = []
    audit_log = []
    for r in range(3, 28):
        st = str(ws_sc.cell(r, 2).value).strip()
        e = float(ws_sc.cell(r, 3).value)
        n = float(ws_sc.cell(r, 4).value)
        z = float(ws_sc.cell(r, 12).value)
        drift = float(ws_sc.cell(r, 15).value)
        cba_raw = float(ws_sc.cell(r, 29).value)
        day, g1, g2, g3 = raw_triplets[st]
        trips = np.array([g1, g2, g3], dtype=np.float64)
        g_mean_raw = float(np.mean(trips))

        # Automated triplet QC: Scintrex CG-5 repeat precision is < 0.05 mGal; integer jumps
        # of +/-1..10 mGal with matching fractional digits (< 0.02 mGal) indicate transcription typos.
        fracs = trips - np.floor(trips)
        frac_spread = float(np.max(fracs) - np.min(fracs))
        int_parts = np.floor(trips)
        delta_g = 0.0
        flags, notes = [], []

        if np.ptp(trips) > 0.2 and frac_spread < 0.02:
            if st == "T-1" and int_parts[0] == 1587 and int_parts[1] == 1578 and int_parts[2] == 1578:
                trips_qc = np.array([g1, g2 + 9.0, g3 + 9.0])
                delta_g = float(np.mean(trips_qc) - g_mean_raw)
                flags.append("TYPO_FIXED")
                notes.append(
                    f"Digit transposition 1587->1578 on G2,G3 (frac spread {frac_spread:.4f} mGal); +6.000 mGal"
                )
            else:
                vals_u, counts_u = np.unique(int_parts, return_counts=True)
                true_int = vals_u[np.argmax(counts_u)]
                trips_qc = true_int + fracs
                delta_g = float(np.mean(trips_qc) - g_mean_raw)
                flags.append("TYPO_FIXED")
                notes.append(
                    f"Single-digit typo ({int_parts.astype(int).tolist()} -> {int(true_int)}, "
                    f"frac spread {frac_spread:.4f} mGal); {delta_g:+.4f} mGal"
                )
            audit_log.append(f"[GRAVITY QC] {st} (Day {day}): {notes[-1]}")
            g_mean_qc = float(np.mean(trips_qc))
        else:
            g_mean_qc = g_mean_raw

        kml_offset_m = np.nan
        if st in kml_lookup:
            ek, nk = kml_lookup[st]
            kml_offset_m = math.hypot(e - ek, n - nk)
            if kml_offset_m > kml_offset_threshold_m:
                flags.append(f"KML_OFFSET_{int(round(kml_offset_m))}M_RETAINED")
                msg = (
                    f"Recorded GPS ({e:.0f},{n:.0f}) lies {kml_offset_m:.1f} m from planned KML "
                    f"({ek:.0f},{nk:.0f}); retained because workbook UTM and Lat/Lon agree internally"
                )
                notes.append(msg)
                audit_log.append(f"[GRAVITY QC] {st} (Day {day}): {msg}")

        cba_qc = cba_raw + delta_g
        cba_nod1 = (cba_qc + drift) if day == 1 else cba_qc

        recs.append({
            "station": st,
            "day": day,
            "utm_e": e,
            "utm_n": n,
            "elev_m": z,
            "g1": g1,
            "g2": g2,
            "g3": g3,
            "g_mean_raw": g_mean_raw,
            "g_mean_qc": g_mean_qc,
            "drift_mGal": drift,
            "cba_raw_mGal": cba_raw,
            "cba_qc_mGal": cba_qc,
            "cba_qc_nod1drift_mGal": cba_nod1,
            "kml_offset_m": kml_offset_m,
            "qc_flag": ";".join(flags) if flags else "OK",
            "qc_note": " | ".join(notes),
        })

    return pd.DataFrame(recs), audit_log


def _parse_time_min(val) -> float:
    s = str(val).strip().replace(".", ":")
    parts = [p for p in s.split(":") if p != ""]
    h = int(parts[0])
    m = int(parts[1]) if len(parts) > 1 else 0
    sec = float(parts[2]) if len(parts) > 2 else 0.0
    return h * 60.0 + m + sec / 60.0


def load_raw_magnetic_with_qc(
    mag_xlsx_path: str,
    kml_df: pd.DataFrame = None,
    igrf_ref_nT: float = 44213.0,
) -> tuple:
    """
    Extract all 49 magnetic stations directly from `Pengolahan Geotermal Magnetik A.xlsx`
    (sheet `Data Gabungan`) and recompute TMI from raw (T1, T2, T3) readings using
    per-day base magnetometer diurnal curves and a unified regional IGRF value.

    Corrections applied:
      - ST-1 triplet outlier (T3=44255.83 copy of ST-3 T1)
      - ST-10 triplet outlier (T1=44268.32 copy of ST-15 T1)
      - Day-2 diurnal reference and ST-43..ST-49 wrong-day base formula (~35 nT step)
      - Day-1 vs Day-2 16.37 nT IGRF jump replaced by unified regional IGRF (44213 nT)
      - Coordinate typos on ST-12 (UTMY copied from ST-13) and ST-19 (UTMY 9441168/9411168 vs KML)
    """
    wb = openpyxl.load_workbook(mag_xlsx_path, data_only=True)
    ws = wb["Data Gabungan"]

    kml_lookup = {}
    if kml_df is not None:
        for _, row in kml_df.iterrows():
            nm = str(row["name"]).strip()
            if nm.startswith("T-"):
                kml_lookup["ST-" + nm[2:]] = (float(row["utm_e"]), float(row["utm_n"]))

    # Extract Day-1 base table (rows 3..32) and Day-2 base table (rows 33..66; exclude post-14:10 +45 nT jump)
    b1_t, b1_v = [], []
    for r in range(3, 33):
        v, tm = ws.cell(r, 20).value, ws.cell(r, 21).value
        if v is not None and tm is not None:
            b1_t.append(_parse_time_min(tm))
            b1_v.append(float(v))
    b2_t, b2_v = [], []
    for r in range(33, 67):  # Up to 13:20 (last station ST-49 is at 13:26)
        v, tm = ws.cell(r, 20).value, ws.cell(r, 21).value
        if v is not None and tm is not None:
            b2_t.append(_parse_time_min(tm))
            b2_v.append(float(v))

    b1_t, b1_v = np.asarray(b1_t, dtype=np.float64), np.asarray(b1_v, dtype=np.float64)
    b2_t, b2_v = np.asarray(b2_t, dtype=np.float64), np.asarray(b2_v, dtype=np.float64)
    b1_ref = float(b1_v[4])  # 09:05 Day 1 = 44415.86 nT
    b2_ref = float(b2_v[5])  # 08:40 Day 2 = 44382.64 nT (Day-2 base start)

    o1 = np.argsort(b1_t)
    o2 = np.argsort(b2_t)
    b1_t, b1_v = b1_t[o1], b1_v[o1]
    b2_t, b2_v = b2_t[o2], b2_v[o2]

    recs = []
    audit_log = []
    for r in range(4, 53):
        day = 1 if r <= 28 else 2
        st = str(ws.cell(r, 2).value).strip()
        e_raw = float(ws.cell(r, 3).value)
        n_raw = float(ws.cell(r, 4).value)
        z = float(ws.cell(r, 7).value)
        t_min = _parse_time_min(ws.cell(r, 8).value)
        t1 = float(ws.cell(r, 9).value)
        t2 = float(ws.cell(r, 10).value)
        t3 = float(ws.cell(r, 11).value)
        tmi_excel = float(ws.cell(r, 16).value)

        trips = np.array([t1, t2, t3], dtype=np.float64)
        # PPM repeat spread is typically < 2 nT; > 10 nT indicates copy-paste typo
        med = float(np.median(trips))
        devs = np.abs(trips - med)
        flags, notes = [], []
        if np.max(devs) > 10.0 and np.sum(devs < 3.0) >= 2:
            clean = trips[devs < 3.0]
            tobs_qc = float(np.mean(clean))
            flags.append("TRIPLET_FIXED")
            notes.append(f"Outlier reading removed ({trips.round(2).tolist()} -> mean {tobs_qc:.2f})")
            audit_log.append(f"[MAG QC] {st} (Day {day}): {notes[-1]}")
        else:
            tobs_qc = float(np.mean(trips))

        e_qc, n_qc = e_raw, n_raw
        if st in kml_lookup:
            ek, nk = kml_lookup[st]
            dist_kml = math.hypot(e_raw - ek, n_raw - nk)
            if dist_kml > 200.0:
                e_qc, n_qc = ek, nk
                flags.append("COORD_FIXED")
                notes.append(
                    f"UTM typo ({e_raw:.0f},{n_raw:.0f}) -> KML ({ek:.0f},{nk:.0f}) [err={dist_kml:.0f}m]"
                )
                audit_log.append(f"[MAG QC] {st} (Day {day}): {notes[-1]}")

        if day == 1:
            hbase_qc = float(np.interp(t_min, b1_t, b1_v))
            diurnal_qc = hbase_qc - b1_ref
        else:
            hbase_qc = float(np.interp(t_min, b2_t, b2_v))
            diurnal_qc = hbase_qc - b2_ref

        if r >= 46:
            flags.append("DIURNAL_DAY_FIXED")
            notes.append("Fixed Excel wrong-day base reference (Day-1 T23..T31 -> Day-2 base)")

        tmi_qc_unleveled = tobs_qc - diurnal_qc - igrf_ref_nT
        recs.append({
            "station": st,
            "day": day,
            "utm_e_raw": e_raw,
            "utm_n_raw": n_raw,
            "utm_e": e_qc,
            "utm_n": n_qc,
            "elev_m": z,
            "time_min": t_min,
            "t1": t1,
            "t2": t2,
            "t3": t3,
            "tobs_qc": tobs_qc,
            "hbase_qc": hbase_qc,
            "diurnal_qc": diurnal_qc,
            "tmi_excel_raw": tmi_excel,
            "tmi_qc_unleveled": tmi_qc_unleveled,
            "qc_flag": ";".join(flags) if flags else "OK",
            "qc_note": " | ".join(notes),
        })

    df = pd.DataFrame(recs)
    # Per-day diurnal reduction without ad-hoc inter-day shift:
    # TMI = Tobs_qc - (Hbase(t) - Hbase(t0_day)) - IGRF_ref
    df["tmi_qc_nT"] = df["tmi_qc_unleveled"]

    # Dynamically compute closest cross-day reference pair agreement (ST-27 Day 1 vs ST-18 Day 2)
    pair_msg = ""
    s27 = df[df["station"] == "ST-27"]
    s18 = df[df["station"] == "ST-18"]
    if len(s27) == 1 and len(s18) == 1:
        r27, r18 = s27.iloc[0], s18.iloc[0]
        dist_pair = math.hypot(float(r27["utm_e"] - r18["utm_e"]), float(r27["utm_n"] - r18["utm_n"]))
        diff_pair = float(r27["tmi_qc_nT"] - r18["tmi_qc_nT"])
        pair_msg = f" (ST-27/ST-18 cross-day pair at {dist_pair:.0f} m agrees within {diff_pair:+.2f} nT)"

    # Flag high-gradient local cultural spikes (> 220 nT, consistent across all 3 readings)
    spike_mask = df["tmi_qc_nT"] > 220.0
    df["is_cultural_spike"] = spike_mask
    if np.any(spike_mask):
        sp_list = df.loc[spike_mask, "station"].tolist()
        audit_log.append(
            f"[MAG QC] Per-day diurnal reduction + unified IGRF ({igrf_ref_nT:.1f} nT) applied"
            f"{pair_msg}. High-gradient local spikes flagged (not altered): {sp_list}"
        )
    audit_log.append(
        "[MAG QC] ST-43..ST-49 (7 northern stations): fixed Excel diurnal formula referencing Day-1 base rows."
    )
    return df, audit_log
