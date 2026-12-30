"""Langkah 8b: uji Diebold-Mariano (loss absolut) antar dua model per horizon."""
import glob
import sys
import numpy as np
import pandas as pd
from scipy import stats
from common import HORIZONS, OUT

a, b = (sys.argv[1], sys.argv[2]) if len(sys.argv) > 2 else ("sarimax", "lgbm_s2_cuaca")
fc = pd.concat([pd.read_csv(p, parse_dates=["origin"]) for p in glob.glob(str(OUT / "forecasts/*.csv"))])
fc = fc[(fc.split == "test") & fc.model.isin([a, b]) & fc.h.isin(HORIZONS)]
w = fc.pivot_table(index=["h", "origin"], columns="model", values=["pred", "actual"]).dropna()
rows = []
for h in HORIZONS:
    d = w.loc[h]
    loss = (d[("actual", a)] - d[("pred", a)]).abs() - (d[("actual", b)] - d[("pred", b)]).abs()
    n, lag = len(loss), int(np.ceil(h / 25))          # lag HAC: tumpang tindih antar origin
    g = loss - loss.mean()
    var = (g @ g) / n + 2 * sum((1 - k / (lag + 1)) * (g[k:].values @ g[:-k].values) / n for k in range(1, lag + 1))
    dm = loss.mean() / np.sqrt(var / n)
    rows.append({"h": h, "selisih_MAE": loss.mean(), "DM": dm, "p_value": 2 * (1 - stats.norm.cdf(abs(dm)))})
res = pd.DataFrame(rows)
res.to_csv(OUT / f"metrics/dm_{a}_vs_{b}.csv", index=False)
print(f"positif = {a} lebih buruk dari {b}")
print(res.round(3).to_string(index=False))
