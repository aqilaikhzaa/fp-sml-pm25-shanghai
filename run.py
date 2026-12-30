"""Satu perintah untuk membangun ulang semua hasil.

  python run.py            membangun ulang semua tabel dan gambar laporan dari ramalan tersimpan (beberapa menit, CPU)
  python run.py --full     melatih ulang semua model CPU dari data mentah (beberapa jam)
  python run.py --full --gpu   termasuk model Chronos (perlu GPU dan akses internet)
"""
import argparse
import subprocess
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parent / "src"
ap = argparse.ArgumentParser()
ap.add_argument("--full", action="store_true")
ap.add_argument("--gpu", action="store_true")
args = ap.parse_args()

steps = []
if args.full:
    steps += ["make_configs.py", "01_data_prep.py", "02_eda_musiman.py", "03_baseline.py", "04_statistik.py val",
              "04_statistik.py test", "05_lightgbm.py val", "05_lightgbm.py test", "06_deep_learning.py val",
              "06_deep_learning.py test"]
if args.gpu:
    steps += ["07_foundation.py --model chronos3 --scenario 1", "07_foundation.py --model chronos3 --scenario 2",
              "07_foundation.py --model chronos2 --scenario 1", "07_foundation.py --model chronos2_ft --scenario 1"]
steps += ["08_evaluasi.py", "09_uji_dm.py", "09b_ablasi_musiman.py", "10_laporan.py", "11_cek_kewajaran.py", "12_sensitivitas.py",
          "13_cek_tambahan.py"]
for s in steps:
    print("==", s, flush=True)
    subprocess.run([sys.executable, "-W", "ignore", str(SRC / s.split()[0]), *s.split()[1:]], check=True)
