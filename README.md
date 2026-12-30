# Forecasting PM2.5 Per Jam Kota Shanghai

Repositori: https://github.com/aqilaikhzaa/fp-sml-pm25-shanghai

Final Project Supervised Machine Learning – Kelompok 2, Sains Data ITS.

Peramalan multi-horizon (1 jam sampai 7 hari) konsentrasi PM2.5 per jam kota Shanghai dengan pola musiman ganda (harian, mingguan, tahunan), tanpa data leakage. Metode utama: foundation model Chronos-3; pembanding: Persistence, Seasonal Naive, klimatologi musiman, MSTL+ETS, SARIMAX, LightGBM, N-HiTS, dan Chronos-2 (zero-shot dan fine-tuning).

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
python 07_foundation.py --model chronos3 --scenario 1   # butuh GPU (mis. Colab T4)
python 07_foundation.py --model chronos3 --scenario 2
python 07_foundation.py --model chronos2 --scenario 1
python 07_foundation.py --model chronos2_ft --scenario 1
python 08_evaluasi.py
python 09_uji_dm.py sarimax lgbm_s2_cuaca
python 09_uji_dm.py persistence sarimax
python 09_uji_dm.py persistence lgbm_s2_cuaca
python 09_uji_dm.py nhits sarimax
python 09_uji_dm.py lgbm_s1 lgbm_s2_cuaca
python 09_uji_dm.py chronos3_s1 sarimax
python 09_uji_dm.py chronos3_s2 sarimax
python 09_uji_dm.py chronos3_s1 lgbm_s2_cuaca
python 09_uji_dm.py chronos3_s2 lgbm_s2_cuaca
python 09_uji_dm.py chronos3_s1 chronos3_s2
python 09_uji_dm.py chronos2_s1 chronos2_ft_s1
python 09b_ablasi_musiman.py                             # manfaat tiap pola musiman (LightGBM)
python 10_laporan.py                                    # semua tabel dan gambar di laporan
```

Atau buka `notebooks/00_jalankan_semua.ipynb` di Google Colab (runtime GPU).

Catatan replikasi:

- Semua output sudah tersimpan di `outputs/`. Untuk mencocokkan angka laporan saja, cukup jalankan `08_evaluasi.py`, `09_uji_dm.py`, dan `10_laporan.py`.
- Langkah 7 perlu GPU. Fine-tuning Chronos-2 memakan sekitar 18 menit di Colab T4, dan hasilnya bisa sedikit berbeda antar-perangkat.
- `cross_learning=False` dipakai di langkah 7 karena tiap deret adalah origin berbeda dari data yang sama. Tanpa itu, origin awal dapat melihat data dari origin yang lebih akhir (data leakage).

## Struktur

```
data/raw/           data asli UCI
data/processed/     data per jam hasil 01_data_prep.py
src/common.py       konfigurasi, origin backtest, metrik
src/01–10_*.py      satu skrip per langkah
outputs/forecasts/  ramalan per model (origin, h, target_ts, actual, pred, model, split)
outputs/metrics/    hasil validasi, metrik test per horizon, ringkasan, uji DM
outputs/figures/    grafik EDA dan evaluasi
outputs/report/     tabel dan gambar yang dipakai di laporan
notebooks/          notebook Colab untuk menjalankan semua langkah
```

## Desain evaluasi

- Rolling-origin di test 2015: origin digeser tiap 25 jam (344 origin; pada horizon 1 jam ada 343 pasangan karena satu nilai aktual kosong), tiap origin meramal 1–168 jam.
- Horizon yang dilaporkan: 1, 2, 6, 12, 24, 48, 72, 168 jam.
- Metrik: MAE, RMSE, sMAPE, MASE (pembagi: MAE Seasonal Naive s=24 di train = 33,48 µg/m³), dan skill = 1 − MAE model / MAE baseline terkuat (Persistence, Seasonal Naive 24/168, klimatologi musiman) di horizon yang sama.
- Klimatologi musiman = median PM2.5 per bulan × jam dari data train. Dipakai untuk menentukan batas akurasi: ramalan masih berguna selama mengalahkan klimatologi.

## Hasil test 2015 (MAE, µg/m³)

| Model | 1 jam | 2 jam | 6 jam | 12 jam | 1 hari | 2 hari | 3 hari | 7 hari | Rata-rata |
|---|---|---|---|---|---|---|---|---|---|
| Chronos-3 skenario 2 (+ cuaca past-only), zero-shot | 4,1 | 7,8 | 17,0 | 19,5 | 25,9 | 28,2 | 28,5 | 25,5 | 19,56 |
| Chronos-3 skenario 1, zero-shot | 4,4 | 8,0 | 17,2 | 19,9 | 26,2 | 28,2 | 28,7 | 25,9 | 19,81 |
| Chronos-2 skenario 1, zero-shot | 4,4 | 8,1 | 17,2 | 20,3 | 26,2 | 28,6 | 29,2 | 26,2 | 20,01 |
| SARIMAX(1,0,1)(0,1,1)24 + Fourier 168, log, konteks 5.376 jam | 4,9 | 9,0 | 17,6 | 20,5 | 26,3 | 28,1 | 28,4 | 26,3 | 20,14 |
| LightGBM skenario 2 (+ cuaca past-only), log | 4,6 | 8,3 | 16,6 | 21,4 | 26,4 | 29,5 | 29,8 | 26,4 | 20,37 |
| LightGBM skenario 1, log | 4,5 | 8,5 | 17,6 | 22,5 | 27,3 | 29,9 | 30,6 | 27,2 | 21,00 |
| Chronos-2 skenario 1, fine-tuning | 7,6 | 10,9 | 20,3 | 24,5 | 27,7 | 28,8 | 29,6 | 27,7 | 22,14 |
| Persistence | 5,1 | 9,0 | 18,9 | 21,7 | 30,9 | 36,6 | 39,5 | 38,3 | 25,02 |
| N-HiTS, log | 6,9 | 10,5 | 23,2 | 28,4 | 31,9 | 35,3 | 33,9 | 32,5 | 25,32 |
| Klimatologi musiman (bulan × jam) | 26,7 | 27,0 | 25,6 | 26,9 | 26,8 | 27,2 | 27,0 | 26,0 | 26,65 |
| MSTL + ETS, log | 8,2 | 10,7 | 19,4 | 24,8 | 33,9 | 38,1 | 40,3 | 40,1 | 26,96 |
| Seasonal Naive s=24 | 31,9 | 30,5 | 30,6 | 29,5 | 30,9 | 36,6 | 39,5 | 38,3 | 33,47 |
| Seasonal Naive s=168 | 36,7 | 36,5 | 34,6 | 34,6 | 36,5 | 36,2 | 35,6 | 38,3 | 36,12 |

Rata-rata PM2.5 aktual tahun 2015: 52,9 µg/m³. Rata-rata di kolom terakhir dihitung dari 8 horizon yang dilaporkan.

**Batas akurasi:** dalam blok 6 jam, Chronos-3 + cuaca signifikan lebih baik dari klimatologi musiman sampai 18 jam ke depan (uji DM, koreksi Holm). Setelah sekitar 1 hari, akurasinya setara klimatologi. Rincian: `outputs/report/accuracy_limit.csv` dan `outputs/report/seasonal_strength.csv`.
