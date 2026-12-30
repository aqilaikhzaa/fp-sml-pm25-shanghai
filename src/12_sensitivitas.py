"""Langkah 12: uji kepekaan kesimpulan. Tidak memilih model dan tidak mengubah hasil utama."""
import importlib.util
from pathlib import Path
import pandas as pd
from common import HORIZONS, OUT, RAW, STATIONS
from dm import dm_stat, dm_table, holm, load_test

spec = importlib.util.spec_from_file_location("uji", Path(__file__).with_name("09_uji_dm.py"))
uji = importlib.util.module_from_spec(spec)
spec.loader.exec_module(uji)
fc = load_test()

# 1. Lebar jendela (lag) varians Newey-West: aturan utama ceil(h/25), lalu 7 dan 14 origin
rows = [dm_table(fc, a, b, lag).assign(lag=lag or "ceil(h/25)") for a, b in uji.PAIRS for lag in (None, 7, 14)]
pd.concat(rows).to_csv(OUT / "metrics/sensitivity_dm_lag.csv", index=False)

full = fc.dropna(subset=["actual", "pred"])
full = full.assign(ae=(full.actual - full.pred).abs(), block=(full.h - 1) // 6)
rows = []
for k in ["chronos3_s2", "chronos3_s1", "sarimax"]:
    w = full[full.model.isin([k, "climatology"]) & (full.block < 12)].groupby(["block", "origin", "model"]).ae.mean().unstack()
    for lag in (None, 7, 14):
        p = holm([dm_stat(g[k] - g.climatology, 6 * b + 6, lag=lag)[1] for b, g in w.groupby("block")])
        rows += [{"model": k, "lag": lag or "ceil(h/25)", "hours": f"{6 * b + 1}-{6 * b + 6}", "p_holm": x} for b, x in enumerate(p)]
pd.DataFrame(rows).to_csv(OUT / "metrics/sensitivity_accuracy_limit.csv", index=False)

# 2. Koreksi Holm atas semua uji sekaligus, bukan per pasangan model
d = pd.read_csv(OUT / "metrics/dm_tests.csv")
d["p_holm_all"] = holm(d.p)
d.to_csv(OUT / "metrics/sensitivity_holm_all.csv", index=False)

# 3. Hanya jam target dengan ketiga titik pantau lengkap; 4. hanya target Sep-Des 2015 (bulan yang sama dengan validasi)
raw = pd.read_csv(RAW)
raw.index = pd.to_datetime(raw[["year", "month", "day", "hour"]])
f = fc[fc.h.isin(HORIZONS)].dropna(subset=["actual", "pred"])
f = f.assign(ae=(f.actual - f.pred).abs(), full=raw[STATIONS].notna().all(axis=1).reindex(f.target_ts).values)
mean = lambda x: x.groupby(["model", "h"]).ae.mean().groupby("model").mean()
r = pd.DataFrame({"MAE_all": mean(f), "MAE_three_sites": mean(f[f.full]), "MAE_sep_dec": mean(f[f.target_ts.dt.month >= 9])})
r.sort_values("MAE_all").to_csv(OUT / "metrics/sensitivity_subsets.csv")
print(r.sort_values("MAE_all").round(2))
