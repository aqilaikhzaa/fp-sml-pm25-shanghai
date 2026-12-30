"""Langkah 13: nilai yang mustahil atau janggal di data mentah, dan stasioneritas selisih galat untuk uji DM.

Hanya memeriksa. Tidak mengubah data, ramalan, atau pilihan model."""
import importlib.util
import json
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import adfuller, kpss
from common import HORIZONS, OUT, RAW, STATIONS
from dm import holm, load_test

raw = pd.read_csv(RAW)
raw = raw[raw.year >= 2013]
raw.index = pd.to_datetime(raw[["year", "month", "day", "hour"]])
# Batas fisik (kelembapan, tekanan, suhu di dekat permukaan) dan batas alat 0-1000 µg/m³ untuk PM2.5
LIMITS = {**{s: (0, 1000) for s in STATIONS}, "DEWP": (-40, 35), "HUMI": (0, 100), "PRES": (950, 1060),
          "TEMP": (-15, 45), "Iws": (0, np.inf), "precipitation": (0, 200)}
res = {"outside_limits": {c: int(((raw[c] < a) | (raw[c] > b)).sum()) for c, (a, b) in LIMITS.items()}}
gap = raw.DEWP - raw.TEMP
res["dew_point_above_temperature"] = {"hours": int((gap > 0).sum()), "max_degrees": float(gap.max())}
res["longest_run_of_equal_values_hours"] = {}
for s in STATIONS:
    v = raw[s]
    res["longest_run_of_equal_values_hours"][s] = int(v.groupby((v != v.shift()).cumsum()).count().max())
m = raw[STATIONS]
spread = (m.max(axis=1) - m.min(axis=1))[m.notna().sum(axis=1) >= 2]
res["hours_with_site_range_above_100"] = int((spread > 100).sum())
res["largest_site_range"] = float(spread.max())
city = m.mean(axis=1)
jump = city.diff().abs()
res["hours_with_jump_above_100_in_city_mean"] = {str(t): float(x) for t, x in jump[jump > 100].items()}
(OUT / "metrics/data_checks.json").write_text(json.dumps(res, indent=1))
print(json.dumps(res, indent=1))

# Stasioneritas: ADF (H0: ada akar unit) dan KPSS (H0: stasioner) untuk semua pasangan dan horizon di uji DM
spec = importlib.util.spec_from_file_location("uji", Path(__file__).with_name("09_uji_dm.py"))
uji = importlib.util.module_from_spec(spec)
spec.loader.exec_module(uji)
fc = load_test()
fc = fc[fc.h.isin(HORIZONS)].dropna(subset=["actual", "pred"])
fc = fc.assign(ae=(fc.actual - fc.pred).abs())
w = fc.pivot_table(index=["h", "origin"], columns="model", values="ae")
rows = []
for a, b in uji.PAIRS:
    for h in HORIZONS:
        d = (w.loc[h][a] - w.loc[h][b]).dropna().sort_index()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            rows.append({"model_a": a, "model_b": b, "h": h, "p_adf": adfuller(d, autolag="AIC")[1],
                         "p_kpss": kpss(d, regression="c", nlags="auto")[1]})
r = pd.DataFrame(rows)
r["p_adf_holm"], r["p_kpss_holm"] = holm(r.p_adf), holm(r.p_kpss)
r.to_csv(OUT / "metrics/stationarity_loss_diff.csv", index=False)
print(len(r), "uji; ADF menolak akar unit:", int((r.p_adf < .05).sum()), "(Holm:", int((r.p_adf_holm < .05).sum()),
      "); KPSS menolak stasioner:", int((r.p_kpss < .05).sum()), "(Holm:", int((r.p_kpss_holm < .05).sum()), ")")
print(r[(r.p_adf >= .05) | (r.p_kpss < .05)].round(3).to_string())
