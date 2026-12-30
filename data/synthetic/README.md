# Reproducible Synthetic Benchmark Datasets (`data/synthetic/`)

Generated from closed-form 2D Talwani/Blakely gravity and magnetic forward kernels
(South Lampung ambient field: $I = -27.42^\circ$, $D = 0.584^\circ$, $B_0 = 44213\text{ nT}$)
by running:
```bash
python experiments/generate_synthetic_data.py --out-dir data/synthetic
```

## Dataset Catalog
| File | Model | Noise (%) | Stations | $\sigma_g$ (mGal) | $\sigma_m$ (nT) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `Data_Synthetic_Model_0_SingleBlock_noise2pct.txt` | `Model_0_SingleBlock` | 2% | 61 | 0.0234 | 4.61 |
| `Data_Synthetic_Model_1_NormalFault_noise2pct.txt` | `Model_1_NormalFault` | 2% | 61 | 0.0452 | 7.34 |
| `Data_Synthetic_Model_2_HorstGraben_noise2pct.txt` | `Model_2_HorstGraben` | 2% | 61 | 0.0400 | 9.19 |
| `Data_Synthetic_Model_3_Geothermal_QTl_noise2pct.txt` | `Model_3_Geothermal_QTl` | 2% | 61 | 0.0469 | 11.82 |
| `Data_Synthetic_Model_4_NonCoincident_Safeguard_noise2pct.txt` | `Model_4_NonCoincident_Safeguard` | 2% | 61 | 0.0251 | 5.02 |
| `Data_Synthetic_Model_3_Geothermal_QTl_noise0pct.txt` | `Model_3_Geothermal_QTl` | 0%* | 61 | 0.0234 | 5.91 |
| `Data_Synthetic_Model_3_Geothermal_QTl_noise1pct.txt` | `Model_3_Geothermal_QTl` | 1% | 61 | 0.0234 | 5.91 |
| `Data_Synthetic_Model_3_Geothermal_QTl_noise5pct.txt` | `Model_3_Geothermal_QTl` | 5% | 61 | 0.1172 | 29.54 |
| `Data_Synthetic_Model_3_Geothermal_QTl_noise10pct.txt` | `Model_3_Geothermal_QTl` | 10% | 61 | 0.2344 | 59.09 |

*Note: For the noiseless (`0%`) resolution test, zero Gaussian noise is added to the
observations; the tabulated $\sigma_g$ and $\sigma_m$ values equal 1% of the clean
peak-to-peak signal solely as nominal nondimensionalization weights for the L-curve
inversion.
