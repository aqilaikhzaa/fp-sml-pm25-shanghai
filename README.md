# Forecasting PM2.5 Per Jam Kota Shanghai

Final Project Supervised Machine Learning – Kelompok 2, Sains Data ITS.

Peramalan multi-horizon (1 jam sampai 7 hari) konsentrasi PM2.5 per jam kota Shanghai dengan pola musiman ganda (harian, mingguan, tahunan), tanpa data leakage. Metode utama: foundation model Chronos-3; pembanding: Persistence, Seasonal Naive, MSTL+ETS, SARIMAX, LightGBM, N-HiTS, dan Chronos-2.

## Data

- Sumber: Chen, S. (2016). *PM2.5 Data of Five Chinese Cities*. UCI Machine Learning Repository. doi:10.24432/C52K58 (lisensi CC BY 4.0).
- File: `data/raw/ShanghaiPM20100101_20151231.csv`.
- Dipakai: 1 Jan 2013 – 31 Des 2015, rata-rata titik Jing'an, Xuhui, US Post → 26.280 jam.
- Split kronologis: train 2013–2014, test 2015. Validasi (tuning) di Sep–Des 2014.

## Cara menjalankan

```bash
pip install -r requirements.txt
cd src
python 01_data_prep.py
python 02_eda_musiman.py
python 03_baseline.py
python 04_statistik.py val
python 04_statistik.py val mstl_ets_log,sarimax_101_011_log 1344
python 04_statistik.py val sarimax_101_011_log 2688,5376
python 04_statistik.py test
python 05_lightgbm.py val
python 05_lightgbm.py test
python 06_deep_learning.py val
python 06_deep_learning.py test
python 07_foundation.py --model chronos3 --scenario 1   # Colab, butuh akses Hugging Face
python 07_foundation.py --model chronos3 --scenario 2
python 07_foundation.py --model chronos2 --scenario 1
python 07_foundation.py --model chronos2_ft --scenario 1
python 08_evaluasi.py
python 09_uji_dm.py sarimax lgbm_s2_cuaca
```

Atau buka `notebooks/00_jalankan_semua.ipynb` di Google Colab.

## Struktur

```
data/raw/           data asli UCI
data/processed/     data per jam hasil 01_data_prep.py
src/common.py       konfigurasi, origin backtest, metrik
src/01–09_*.py      satu skrip per langkah
outputs/forecasts/  ramalan per model (origin, h, target_ts, actual, pred, model, split)
outputs/metrics/    hasil validasi, metrik test per horizon, ringkasan, uji DM
outputs/figures/    grafik EDA dan evaluasi
notebooks/          notebook Colab untuk menjalankan semua langkah
```

## Desain evaluasi

- Rolling-origin di test 2015: origin digeser tiap 25 jam (343 origin), tiap origin meramal 1–168 jam.
- Horizon yang dilaporkan: 1, 2, 6, 12, 24, 48, 72, 168 jam.
- Metrik: MAE, RMSE, sMAPE, MASE (pembagi: MAE Seasonal Naive s=24 di train = 33,48 µg/m³), dan skill = 1 − MAE model / MAE baseline terkuat di horizon yang sama.

## Hasil test 2015 (MAE, µg/m³)

| Model | 1 jam | 2 jam | 6 jam | 12 jam | 1 hari | 2 hari | 3 hari | 7 hari |
|---|---|---|---|---|---|---|---|---|
| SARIMAX(1,0,1)(0,1,1)24 + Fourier 168, log, konteks 5.376 jam | 4,9 | 9,0 | 17,6 | 20,5 | 26,3 | 28,1 | 28,4 | 26,3 |
| LightGBM skenario 2 (+ cuaca past-only), log | 4,6 | 8,3 | 16,6 | 21,4 | 26,4 | 29,5 | 29,8 | 26,4 |
| LightGBM skenario 1, log | 4,5 | 8,5 | 17,6 | 22,5 | 27,3 | 29,9 | 30,6 | 27,2 |
| Persistence | 5,1 | 9,0 | 18,9 | 21,7 | 30,9 | 36,6 | 39,5 | 38,3 |
| N-HiTS, log | 6,9 | 10,5 | 23,2 | 28,4 | 31,9 | 35,3 | 33,9 | 32,5 |
| MSTL + ETS, log | 8,2 | 10,7 | 19,4 | 24,8 | 33,9 | 38,1 | 40,3 | 40,1 |
| Seasonal Naive s=24 | 31,9 | 30,5 | 30,6 | 29,5 | 30,9 | 36,6 | 39,5 | 38,3 |
| Seasonal Naive s=168 | 36,7 | 36,5 | 34,6 | 34,6 | 36,5 | 36,2 | 35,6 | 38,3 |

Rata-rata PM2.5 aktual di test 2015: 52,2 µg/m³. Hasil Chronos-3 dan Chronos-2 ditambahkan setelah `07_foundation.py` dijalankan di Colab.
