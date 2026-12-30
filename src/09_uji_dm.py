"""Langkah 9: jalankan uji DM (HLN + Holm). Tanpa argumen: semua pasangan yang dipakai di laporan."""
import sys
import pandas as pd
from common import OUT
from dm import dm_table, load_test

PAIRS = [("chronos3_s2", b) for b in ["persistence", "climatology", "sarimax", "lgbm_s2_cuaca", "nhits", "chronos3_s1"]] + \
        [("sarimax", "climatology"), ("lgbm_s2_cuaca", "climatology"), ("lgbm_s2_cuaca", "lgbm_s1"), ("sarimax", "lgbm_s2_cuaca"), ("chronos2_ft_s1", "chronos2_s1")]

if __name__ == "__main__":
    pairs = [tuple(sys.argv[1:3])] if len(sys.argv) > 2 else PAIRS
    res = pd.concat([dm_table(load_test(), a, b) for a, b in pairs])
    if len(sys.argv) <= 2:
        res.to_csv(OUT / "metrics/dm_tests.csv", index=False)
    print("diff_MAE negatif = model_a lebih baik")
    print(res.round(3).to_string(index=False))
