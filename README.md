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
python run.py                # bangun ulang semua tabel dan gambar laporan dari ramalan tersimpan (beberapa menit, CPU)
python run.py --full         # latih ulang semua model CPU dari data mentah (beberapa jam)
python run.py --full --gpu   # termasuk model Chronos (perlu GPU, mis. Colab T4)
```

Urutan langkah yang dijalankan `run.py` (bisa juga dijalankan satu per satu):

| Langkah | Skrip | Isi |
|---|---|---|
| 0 | `src/make_configs.py` | ruang pencarian (12 setting per keluarga model) dan daftar origin |
| 1 | `src/01_data_prep.py` | gabung 3 titik pantau, isi jam kosong |
| 2 | `src/02_eda_musiman.py` | pola musiman di data latih |
| 3 | `src/03_baseline.py` | Persistence, Seasonal Naive, klimatologi musiman |
| 4 | `src/04_statistik.py val`, lalu `test` | MSTL + ETS, SARIMAX |
| 5 | `src/05_lightgbm.py val`, lalu `test` | LightGBM tanpa dan dengan cuaca |
| 6 | `src/06_deep_learning.py val`, lalu `test` | N-HiTS, 5 seed |
| 7 | `src/07_foundation.py --model ... --scenario ...` | Chronos-3, Chronos-2 (GPU) |
| 8 | `src/08_evaluasi.py` | metrik per horizon, skill, selang bootstrap |
| 9 | `src/09_uji_dm.py`, `src/09b_ablasi_musiman.py` | uji Diebold-Mariano (HLN + Holm), ablasi musiman |
| 10 | `src/10_laporan.py` | semua tabel dan gambar di laporan |
| 11 | `src/11_cek_kewajaran.py` | cek duplikat, urutan waktu, leakage |

Atau buka `notebooks/00_jalankan_semua.ipynb` di Google Colab.

Catatan replikasi:

- Fine-tuning Chronos-2 memakan sekitar 18 menit di Colab T4. Hasil model Chronos bisa sedikit berbeda antar-perangkat, jadi ramalannya disimpan di `outputs/forecasts/`.
- `cross_learning=False` dipakai di langkah 7 karena tiap deret adalah origin berbeda dari data yang sama. Tanpa itu, origin awal dapat melihat data dari origin yang lebih akhir (data leakage).
- Protokol dan perubahannya: `docs/PROTOCOL.md`. Pemakaian AI: `docs/AI_USE_LOG.md`.

## Struktur

```
run.py              satu perintah untuk semua hasil
configs/            ruang pencarian dan daftar origin (split)
data/raw/           data asli UCI
data/processed/     data per jam hasil langkah 1
src/                skrip per langkah; common.py dan dm.py berisi fungsi bersama
outputs/forecasts/  ramalan per model
outputs/metrics/    skor validasi, metrik test, uji statistik
outputs/report/     tabel dan gambar yang dipakai di laporan
docs/               protokol dan log pemakaian AI
notebooks/          notebook Colab
```

## Desain evaluasi

- Rolling-origin di test 2015: 344 origin, geser 25 jam, tiap origin meramal 1–168 jam (343 pasangan pada horizon 1 jam karena satu nilai aktual kosong).
- Tuning: 12 setting untuk tiap keluarga model yang dilatih, di 4 fold validasi (Sep–Des 2014).
- Metrik utama: MAE rata-rata 8 horizon (1, 2, 6, 12, 24, 48, 72, 168 jam). Pembagi MASE: 33,48 µg/m³.
- Skill = 1 − MAE model / MAE baseline terkuat (Persistence, Seasonal Naive 24/168, klimatologi musiman).

## Hasil test 2015 (MAE, µg/m³)

| Model | 1 jam | 2 jam | 6 jam | 12 jam | 1 hari | 2 hari | 3 hari | 7 hari | Rata-rata |
|---|---|---|---|---|---|---|---|---|---|
| Persistence | 5,1 | 9,0 | 18,9 | 21,7 | 30,9 | 36,6 | 39,5 | 38,3 | 25,02 |
| Seasonal Naive (24 jam) | 31,9 | 30,5 | 30,6 | 29,5 | 30,9 | 36,6 | 39,5 | 38,3 | 33,47 |
| Seasonal Naive (168 jam) | 36,7 | 36,5 | 34,6 | 34,6 | 36,5 | 36,2 | 35,6 | 38,3 | 36,12 |
| Klimatologi musiman (bulan × jam) | 26,7 | 27,0 | 25,6 | 26,9 | 26,8 | 27,2 | 27,0 | 26,0 | 26,65 |
| MSTL + ETS | 7,0 | 9,9 | 19,2 | 24,5 | 34,1 | 38,6 | 40,8 | 40,6 | 26,83 |
| SARIMAX | 4,9 | 9,0 | 17,6 | 20,5 | 26,3 | 28,1 | 28,4 | 26,3 | 20,14 |
| LightGBM | 5,4 | 8,8 | 17,1 | 21,3 | 26,2 | 28,0 | 28,3 | 26,4 | 20,20 |
| LightGBM + cuaca | 5,3 | 8,8 | 16,7 | 20,4 | 25,3 | 27,6 | 28,3 | 25,6 | 19,74 |
| N-HiTS (rata-rata 5 seed) | 5,1 | 8,8 | 18,2 | 21,8 | 28,7 | 33,0 | 34,4 | 30,3 | 22,54 |
| Chronos-2 | 4,4 | 8,1 | 17,2 | 20,3 | 26,2 | 28,6 | 29,2 | 26,2 | 20,01 |
| Chronos-2 fine-tuning | 7,6 | 10,9 | 20,3 | 24,5 | 27,7 | 28,8 | 29,6 | 27,7 | 22,14 |
| Chronos-3 | 4,4 | 8,0 | 17,2 | 19,9 | 26,2 | 28,2 | 28,7 | 25,9 | 19,81 |
| Chronos-3 + cuaca | 4,1 | 7,8 | 17,0 | 19,5 | 25,9 | 28,2 | 28,5 | 25,5 | 19,56 |

**Batas akurasi:** dalam blok 6 jam, Chronos-3 + cuaca signifikan lebih baik dari klimatologi musiman sampai 18 jam ke depan. Setelah sekitar 1 hari, model terbaik pun setara klimatologi (`outputs/report/accuracy_limit.csv`).
