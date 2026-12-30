"""Langkah 4: model statistik MSTL+ETS dan SARIMAX(s=24)+Fourier 168, refit di tiap origin.

Pemakaian:  python 04_statistik.py val   -> memilih panjang konteks dan orde di fold validasi
            python 04_statistik.py test  -> menjalankan konfigurasi terpilih di test 2015
"""
import sys
import time
import numpy as np
import pandas as pd
from statsforecast import StatsForecast
from statsforecast.models import MSTL, AutoETS, ARIMA
from common import (load_processed, test_origins, val_folds, long_actuals, metrics,
                    mase_scale, save_forecast, H_MAX, OUT)

df = load_processed()
y = df["pm_filled"]
SCALE = mase_scale(df)


def fourier(idx, period, k):
    t = np.asarray((idx - pd.Timestamp("2013-01-01")) / pd.Timedelta(hours=1))
    cols = {}
    for i in range(1, k + 1):
        cols[f"s{period}_{i}"] = np.sin(2 * np.pi * i * t / period)
        cols[f"c{period}_{i}"] = np.cos(2 * np.pi * i * t / period)
    return pd.DataFrame(cols, index=idx)


def panel(origins, ctx, exog=False, log=False):
    """Satu unique_id per origin: konteks = ctx jam terakhir sampai origin."""
    hist, futr = [], []
    for o in origins:
        idx = pd.date_range(o - pd.Timedelta(hours=ctx - 1), o, freq="h")
        v = y.reindex(idx).values
        h = pd.DataFrame({"unique_id": str(o), "ds": idx, "y": np.log1p(v) if log else v})
        fidx = pd.date_range(o + pd.Timedelta(hours=1), periods=H_MAX, freq="h")
        f = pd.DataFrame({"unique_id": str(o), "ds": fidx})
        if exog:
            h = pd.concat([h, fourier(idx, 168, 2).reset_index(drop=True)], axis=1)
            f = pd.concat([f, fourier(fidx, 168, 2).reset_index(drop=True)], axis=1)
        hist.append(h)
        futr.append(f)
    return pd.concat(hist), pd.concat(futr)


def run(model, alias, origins, ctx, exog=False, log=False):
    hist, futr = panel(origins, ctx, exog, log)
    sf = StatsForecast(models=[model], freq="h", n_jobs=2)
    p = sf.forecast(df=hist, h=H_MAX, X_df=futr if exog else None)
    if log:
        p[alias] = np.expm1(p[alias])
    p["origin"] = pd.to_datetime(p["unique_id"])
    p["h"] = ((p["ds"] - p["origin"]) / pd.Timedelta(hours=1)).astype(int)
    base = long_actuals(df, origins)
    fc = base.merge(p[["origin", "h", alias]], on=["origin", "h"]).rename(columns={alias: "pred"})
    return fc


# nilai: (model, pakai Fourier 168 sebagai exog, transformasi log1p)
CANDIDATES = {
    "mstl_ets": lambda: (MSTL(season_length=[24, 168], trend_forecaster=AutoETS(model="ZZN"), alias="m"), False, False),
    "mstl_ets_log": lambda: (MSTL(season_length=[24, 168], trend_forecaster=AutoETS(model="ZZN"), alias="m"), False, True),
    "sarimax_101_011": lambda: (ARIMA(order=(1, 0, 1), seasonal_order=(0, 1, 1), season_length=24, alias="m"), True, False),
    "sarimax_101_011_log": lambda: (ARIMA(order=(1, 0, 1), seasonal_order=(0, 1, 1), season_length=24, alias="m"), True, True),
    "sarimax_201_111": lambda: (ARIMA(order=(2, 0, 1), seasonal_order=(1, 1, 1), season_length=24, alias="m"), True, False),
}

if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "val"
    if mode == "val":
        only = sys.argv[2].split(",") if len(sys.argv) > 2 else list(CANDIDATES)
        ctxs = [int(c) for c in sys.argv[3].split(",")] if len(sys.argv) > 3 else [336, 672, 1344]
        path = OUT / "metrics/val_statistik.csv"
        rows = pd.read_csv(path).to_dict("records") if path.exists() and len(sys.argv) > 2 else []
        for name in only:
            make = CANDIDATES[name]
            for ctx in ctxs:
                t0 = time.time()
                fcs = []
                for f in val_folds():
                    model, ex, lg = make()
                    fc = run(model, "m", f["origins"], ctx, ex, lg)
                    fcs.append(fc)
                m = metrics(pd.concat(fcs), SCALE)
                m = m[m.h.isin([1, 2, 6, 12, 24, 48, 72, 168])]
                rows.append({"model": name, "ctx": ctx, "MAE_rata2": m.MAE.mean(),
                             **{f"h{r.h}": r.MAE for r in m.itertuples()}, "detik": time.time() - t0})
                print(rows[-1], flush=True)
        pd.DataFrame(rows).to_csv(path, index=False)
    else:
        best = pd.read_csv(OUT / "metrics/val_statistik.csv")
        out = []
        for fam in ["mstl", "sarimax"]:
            r = best[best.model.str.startswith(fam)].sort_values("MAE_rata2").iloc[0]
            model, ex, lg = CANDIDATES[r.model]()
            fc = run(model, "m", test_origins(), int(r.ctx), ex, lg)
            fc["model"], fc["split"] = fam, "test"
            out.append(fc)
            print(fam, r.model, int(r.ctx), flush=True)
        save_forecast(pd.concat(out), "statistik")
