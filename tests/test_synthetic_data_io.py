"""Unit tests for standalone synthetic ASCII dataset generation and round-trip I/O."""
from pathlib import Path

import numpy as np

from gravmag_joint.benchmarks.io import (
    generate_synthetic_observations,
    load_synthetic_dataset_txt,
    save_synthetic_dataset_txt,
    synthetic_dataset_filename,
)
from gravmag_joint.benchmarks.synthetic_models import build_model_3_geothermal_qtl

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_synthetic_txt_roundtrip_exact_precision(tmp_path):
    case = build_model_3_geothermal_qtl()
    obs = generate_synthetic_observations(case, noise_pct=2.0, seed=42)
    out_path = tmp_path / synthetic_dataset_filename(case.name, 2.0)
    fp = save_synthetic_dataset_txt(obs, out_path, case.description)
    loaded = load_synthetic_dataset_txt(fp)

    assert loaded.model_name == case.name
    assert loaded.noise_pct == 2.0
    assert loaded.seed == 42
    assert loaded.B0_nT == loaded.b0_nT == 44213.0
    assert np.allclose(loaded.obs_x, obs.obs_x, rtol=1e-11, atol=1e-12)
    assert np.allclose(loaded.d_g_obs, obs.d_g_obs, rtol=1e-11, atol=1e-12)
    assert np.allclose(loaded.d_m_obs, obs.d_m_obs, rtol=1e-11, atol=1e-12)
    assert np.allclose(loaded.sigma_g, obs.sigma_g, rtol=1e-11, atol=1e-12)
    assert np.allclose(loaded.sigma_m, obs.sigma_m, rtol=1e-11, atol=1e-12)


def test_committed_synthetic_datasets_present_and_finite():
    syn_dir = REPO_ROOT / "data" / "synthetic"
    expected = [
        "Data_Synthetic_Model_0_SingleBlock_noise2pct.txt",
        "Data_Synthetic_Model_1_NormalFault_noise2pct.txt",
        "Data_Synthetic_Model_2_HorstGraben_noise2pct.txt",
        "Data_Synthetic_Model_3_Geothermal_QTl_noise2pct.txt",
        "Data_Synthetic_Model_4_NonCoincident_Safeguard_noise2pct.txt",
        "Data_Synthetic_Model_3_Geothermal_QTl_noise0pct.txt",
        "Data_Synthetic_Model_3_Geothermal_QTl_noise1pct.txt",
        "Data_Synthetic_Model_3_Geothermal_QTl_noise5pct.txt",
        "Data_Synthetic_Model_3_Geothermal_QTl_noise10pct.txt",
    ]
    for fn in expected:
        loaded = load_synthetic_dataset_txt(syn_dir / fn)
        assert len(loaded.obs_x) == 61
        assert np.all(np.isfinite(loaded.d_g_obs))
        assert np.all(np.isfinite(loaded.d_m_obs))
        assert np.all(loaded.sigma_g > 0.0) and np.all(loaded.sigma_m > 0.0)
