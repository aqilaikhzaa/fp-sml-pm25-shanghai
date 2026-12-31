# Hourly PM2.5 forecasting in Shanghai

Code, data and results for the final project of Group 2, Supervised Machine Learning, Data Science, Institut Teknologi Sepuluh Nopember (ITS).

We forecast hourly PM2.5 from 1 hour to 7 days ahead. The zero-shot foundation model Chronos-3 is compared with twelve other set-ups: four naive rules, MSTL + ETS, SARIMAX, LightGBM, N-HiTS and Chronos-2.

**To see the results without running anything, open the notebooks, one per stage:**

1. [`01_data_dan_musiman`](notebooks/01_data_dan_musiman.ipynb): data and seasonal patterns
2. [`02_baseline_dan_tuning`](notebooks/02_baseline_dan_tuning.ipynb): naive rules and tuning of the local models
3. [`03_chronos`](notebooks/03_chronos.ipynb): Chronos forecasts
4. [`04_evaluasi`](notebooks/04_evaluasi.ipynb): errors, tests between models, figures and checks

`00_jalankan_semua.ipynb` runs the whole pipeline in Google Colab.

## Quick start

Tested with Python 3.13.

```bash
pip install -r requirements.txt
python run.py                # rebuilds every table and figure from the stored forecasts (a few minutes, CPU)
python run.py --full         # also retrains all CPU models from the raw data (several hours)
python run.py --full --gpu   # also runs the Chronos models (GPU and internet access)
```

| Part | Hardware | Notes |
|---|---|---|
| `python run.py` | CPU | no training, reads `outputs/forecasts/` |
| MSTL, SARIMAX, LightGBM, N-HiTS | CPU | tuned with 12 settings each |
| Chronos-3, Chronos-2 | GPU (Google Colab T4) | fine-tuning Chronos-2 took about 18 minutes |

Chronos results can differ slightly between GPUs, so their forecasts are stored. `python run.py` was tested from a clean copy. The individual CPU steps were run one by one; the complete `--full` chain has not been run in a single pass.

## Data

- Source: S. Chen (2016), *PM2.5 Data of Five Chinese Cities*, UCI Machine Learning Repository, https://doi.org/10.24432/C52K58 (CC BY 4.0).
- File: `data/raw/ShanghaiPM20100101_20151231.csv`. We use 2013 to 2015 (26,280 hours) and the mean of three sites.
- Split: training 2013–2014, with validation on September to December 2014 (4 folds, 112 origins); test 2015 (344 origins, 25 h apart).

## Steps

| Step | Script | Purpose |
|---|---|---|
| 0 | `src/make_configs.py` | search spaces and forecast origins |
| 1 | `src/01_data_prep.py` | merge sites, fill gaps |
| 2 | `src/02_eda_musiman.py` | seasonal patterns in the training data |
| 3 | `src/03_baseline.py` | naive rules and seasonal climatology |
| 4 | `src/04_statistik.py val`, then `test` | MSTL + ETS, SARIMAX |
| 5 | `src/05_lightgbm.py val`, then `test` | LightGBM without and with weather |
| 6 | `src/06_deep_learning.py val`, then `test` | N-HiTS, 5 seeds |
| 7 | `src/07_foundation.py --model ... --scenario ...` | Chronos models (GPU) |
| 8 | `src/08_evaluasi.py` | metrics, skill, bootstrap intervals |
| 9 | `src/09_uji_dm.py`, `src/09b_ablasi_musiman.py` | Diebold–Mariano tests, calendar ablation |
| 10 | `src/10_laporan.py` | tables and figures of the report |
| 11 | `src/11_cek_kewajaran.py` | sanity checks (duplicates, order, gaps) |
| 12 | `src/12_sensitivitas.py` | sensitivity of the conclusions |
| 13 | `src/13_cek_tambahan.py` | impossible values in the raw data, stationarity of the error differences |

`src/common.py` and `src/dm.py` hold shared functions. Random seeds: 42; N-HiTS uses 42 to 46.

## Where each table and figure comes from

| In the report | Script | Output |
|---|---|---|
| Table 1 (earlier studies) | none | written from the literature |
| Table 2 (descriptive statistics) | `10_laporan.py` | `outputs/report/descriptive.csv` |
| Table 3 (seasonal strength) | `10_laporan.py` | `outputs/report/seasonal_strength.csv` |
| Table 4 (how models treat seasonality) | none | written from the code |
| Table 5 (tuning) | `make_configs.py`, `04`–`06` | `configs/search_space.json`, `outputs/metrics/val_*.csv` |
| Table 6 (MAE per horizon) | `08_evaluasi.py` | `outputs/metrics/test_per_horizon.csv`, `mae_bootstrap_ci.csv` |
| Table 7 (other metrics) | `08_evaluasi.py` | `outputs/metrics/test_ringkasan.csv` |
| Table 8 (tests between models) | `09_uji_dm.py` | `outputs/metrics/dm_tests.csv` |
| Table 9 (calendar terms) | `09b_ablasi_musiman.py` | `outputs/metrics/ablasi_musiman.csv` |
| Fig. 1 to Fig. 5 | `10_laporan.py` | `outputs/report/fig*.png` (300 dpi) and `.pdf` (vector) |
| Accuracy limit | `10_laporan.py` | `outputs/report/accuracy_limit.csv`, `accuracy_limit_summary.csv` |
| Robustness statements | `12_sensitivitas.py` | `outputs/metrics/sensitivity_*.csv` |
| Data and DM assumption checks | `13_cek_tambahan.py` | `outputs/metrics/data_checks.json`, `stationarity_loss_diff.csv` |

## Results on 2015 (MAE, µg/m³)

| Model | 1 h | 2 h | 6 h | 12 h | 24 h | 48 h | 72 h | 168 h | Mean |
|---|---|---|---|---|---|---|---|---|---|
| Persistence | 5.09 | 9.05 | 18.92 | 21.73 | 30.90 | 36.61 | 39.55 | 38.28 | 25.02 |
| Seasonal naive (24 h) | 31.86 | 30.54 | 30.59 | 29.46 | 30.90 | 36.61 | 39.55 | 38.28 | 33.47 |
| Seasonal naive (168 h) | 36.71 | 36.46 | 34.59 | 34.56 | 36.51 | 36.22 | 35.65 | 38.28 | 36.12 |
| Seasonal climatology (month × hour) | 26.65 | 27.01 | 25.58 | 26.88 | 26.84 | 27.19 | 27.01 | 26.01 | 26.65 |
| MSTL + ETS | 6.98 | 9.91 | 19.20 | 24.46 | 34.09 | 38.63 | 40.80 | 40.55 | 26.83 |
| SARIMAX | 4.92 | 9.02 | 17.58 | 20.52 | 26.30 | 28.06 | 28.44 | 26.29 | 20.14 |
| LightGBM | 5.39 | 8.80 | 17.13 | 21.33 | 26.20 | 28.04 | 28.34 | 26.36 | 20.20 |
| LightGBM + weather | 5.30 | 8.77 | 16.73 | 20.39 | 25.30 | 27.60 | 28.28 | 25.56 | 19.74 |
| N-HiTS (mean of 5 seeds) | 5.10 | 8.83 | 18.21 | 21.76 | 28.70 | 33.02 | 34.44 | 30.28 | 22.54 |
| Chronos-2 | 4.38 | 8.09 | 17.24 | 20.26 | 26.20 | 28.59 | 29.17 | 26.18 | 20.01 |
| Chronos-2 fine-tuned | 7.62 | 10.85 | 20.26 | 24.48 | 27.72 | 28.81 | 29.64 | 27.74 | 22.14 |
| Chronos-3 | 4.36 | 8.03 | 17.17 | 19.89 | 26.21 | 28.24 | 28.67 | 25.88 | 19.81 |
| Chronos-3 + weather | 4.13 | 7.77 | 17.01 | 19.54 | 25.87 | 28.18 | 28.45 | 25.52 | 19.56 |

- Chronos-3 with weather has the lowest mean MAE. It is significantly better than SARIMAX and LightGBM with weather only at 1 and 2 hours.
- Accuracy limit: Chronos-3 and SARIMAX are significantly better than seasonal climatology up to 18 hours ahead. After about one day the best models only match it.
- Weather is used only up to the forecast origin. No future weather, observed or forecast, enters any model.

## Notes on leakage and protocol

- `cross_learning=False` is set for the Chronos models. With the default, overlapping windows in one batch could share later data with earlier origins.
- Gaps in 2015 are filled with past values only. Gaps in 2013–2014 are interpolated from both sides.
- The protocol and all deviations are in [`docs/PROTOCOL.md`](docs/PROTOCOL.md). The REFORMS checklist is in [`docs/REFORMS_CHECKLIST.md`](docs/REFORMS_CHECKLIST.md). The use of AI tools is declared at the end of the report.

## Citation

> Violita Karina Putri, Azizah Adilah, Riska Karina Tarigan, Shafa Agnia Ramadhan, Aqila Ikhza K., Najwa Aulia, *Forecasting hourly PM2.5 with multiple seasonal patterns in Shanghai: a zero-shot foundation model versus locally trained models*, final project report, Supervised Machine Learning, Institut Teknologi Sepuluh Nopember, 2026.

## Licence

Code: MIT, see [`LICENSE`](LICENSE). Data: CC BY 4.0, see the source above.
