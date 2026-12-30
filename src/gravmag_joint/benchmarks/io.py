"""
Reproducible I/O for 2D Synthetic Gravity & Magnetic Benchmark Datasets (`data/synthetic/*.txt`).

Stores human-readable, self-documenting whitespace-delimited ASCII files (with `#` metadata
headers and IEEE-754 scientific-notation columns) so synthetic forward data can be audited
directly on GitHub and loaded cleanly by inversion scripts without re-simulating noise.
"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .. import __version__
from ..constants import UMBUL_NITI_IGRF, GeomagneticField
from ..forward.gravity import gravity_kernel_2d
from ..forward.magnetic import magnetic_kernel_2d
from .synthetic_models import SyntheticCase

COLUMNS_HEADER = (
    "Station_X(m) Station_Z(m) "
    "Gravity_Clean(mGal) Gravity_Obs(mGal) Gravity_Sigma(mGal) "
    "TMI_Clean(nT) TMI_Obs(nT) TMI_Sigma(nT)"
)


@dataclass
class SyntheticObservationFile:
    model_name: str
    noise_pct: float
    seed: int
    inclination_deg: float
    declination_deg: float
    b0_nT: float
    profile_azimuth_deg: float
    obs_x: np.ndarray
    obs_z: np.ndarray
    d_g_clean: np.ndarray
    d_g_obs: np.ndarray
    sigma_g: np.ndarray
    d_m_clean: np.ndarray
    d_m_obs: np.ndarray
    sigma_m: np.ndarray

    @property
    def B0_nT(self) -> float:
        return self.b0_nT


def synthetic_dataset_filename(model_name: str, noise_pct: float) -> str:
    """Canonical filename matching `Data_Synthetic_<Model>_noise<N>pct.txt`."""
    pct_str = f"{int(noise_pct)}" if float(noise_pct).is_integer() else f"{noise_pct:g}"
    return f"Data_Synthetic_{model_name}_noise{pct_str}pct.txt"


def generate_synthetic_observations(
    case: SyntheticCase,
    noise_pct: float = 2.0,
    seed: int = 42,
    field: GeomagneticField = UMBUL_NITI_IGRF,
    profile_azimuth_deg: float = 0.0,
) -> SyntheticObservationFile:
    """Compute exact 2D forward responses and add pure relative Gaussian noise."""
    rng = np.random.default_rng(int(seed))
    A_g = gravity_kernel_2d(case.mesh, case.obs_x, case.obs_z)
    A_m = magnetic_kernel_2d(
        case.mesh, case.obs_x, case.obs_z, field, profile_azimuth_deg=profile_azimuth_deg
    )
    dg_clean = A_g @ case.rho_true
    dm_clean = A_m @ case.chi_true

    if noise_pct > 0.0:
        sig_g_val = (float(noise_pct) / 100.0) * float(np.ptp(dg_clean))
        sig_m_val = (float(noise_pct) / 100.0) * float(np.ptp(dm_clean))
        d_g_obs = dg_clean + rng.normal(0.0, sig_g_val, len(dg_clean))
        d_m_obs = dm_clean + rng.normal(0.0, sig_m_val, len(dm_clean))
    else:
        # Clean noiseless data (1% nominal scale used solely for dimensionless L-curve scaling)
        sig_g_val = 0.01 * float(np.ptp(dg_clean))
        sig_m_val = 0.01 * float(np.ptp(dm_clean))
        d_g_obs = dg_clean.copy()
        d_m_obs = dm_clean.copy()

    return SyntheticObservationFile(
        model_name=case.name,
        noise_pct=float(noise_pct),
        seed=int(seed),
        inclination_deg=float(field.inclination_deg),
        declination_deg=float(field.declination_deg),
        b0_nT=float(field.B0_nT),
        profile_azimuth_deg=float(profile_azimuth_deg),
        obs_x=case.obs_x.copy(),
        obs_z=case.obs_z.copy(),
        d_g_clean=dg_clean,
        d_g_obs=d_g_obs,
        sigma_g=np.full_like(dg_clean, sig_g_val),
        d_m_clean=dm_clean,
        d_m_obs=d_m_obs,
        sigma_m=np.full_like(dm_clean, sig_m_val),
    )


def save_synthetic_dataset_txt(obs: SyntheticObservationFile, out_path: Path, description: str = "") -> Path:
    """Write a self-documenting ASCII synthetic dataset `.txt` file with full precision."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        f"# Synthetic 2D Gravity and Magnetic Benchmark Dataset (gravmag-joint v{__version__})",
        f"# model_name: {obs.model_name}",
        f"# description: {description or obs.model_name}",
        f"# noise_pct: {obs.noise_pct:g}",
        f"# seed: {obs.seed}",
        f"# inclination_deg: {obs.inclination_deg:.6f}",
        f"# declination_deg: {obs.declination_deg:.6f}",
        f"# B0_nT: {obs.b0_nT:.2f}",
        f"# profile_azimuth_deg: {obs.profile_azimuth_deg:.6f}",
        f"# n_stations: {len(obs.obs_x)}",
        COLUMNS_HEADER,
    ]
    for i in range(len(obs.obs_x)):
        lines.append(
            f"{obs.obs_x[i]:.12e} {obs.obs_z[i]:.12e} "
            f"{obs.d_g_clean[i]:.12e} {obs.d_g_obs[i]:.12e} {obs.sigma_g[i]:.12e} "
            f"{obs.d_m_clean[i]:.12e} {obs.d_m_obs[i]:.12e} {obs.sigma_m[i]:.12e}"
        )
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path


def load_synthetic_dataset_txt(path: Path) -> SyntheticObservationFile:
    """Load a synthetic dataset `.txt` file and parse both metadata headers and exact arrays."""
    path = Path(path)
    meta = {}
    data_rows = []
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("#"):
            body = line[1:].strip()
            if ":" in body:
                k, v = body.split(":", 1)
                meta[k.strip()] = v.strip()
            continue
        if line.startswith("Station_X"):
            continue
        data_rows.append([float(tok) for tok in line.split()])

    arr = np.asarray(data_rows, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 8:
        raise ValueError(f"Expected 8 columns in {path}, got shape {arr.shape}")

    b0_raw = meta.get("B0_nT", meta.get("b0_nT", UMBUL_NITI_IGRF.B0_nT))
    return SyntheticObservationFile(
        model_name=meta.get("model_name", path.stem),
        noise_pct=float(meta.get("noise_pct", 2.0)),
        seed=int(float(meta.get("seed", 42))),
        inclination_deg=float(meta.get("inclination_deg", UMBUL_NITI_IGRF.inclination_deg)),
        declination_deg=float(meta.get("declination_deg", UMBUL_NITI_IGRF.declination_deg)),
        b0_nT=float(b0_raw),
        profile_azimuth_deg=float(meta.get("profile_azimuth_deg", 0.0)),
        obs_x=arr[:, 0],
        obs_z=arr[:, 1],
        d_g_clean=arr[:, 2],
        d_g_obs=arr[:, 3],
        sigma_g=arr[:, 4],
        d_m_clean=arr[:, 5],
        d_m_obs=arr[:, 6],
        sigma_m=arr[:, 7],
    )
