"""Langkah 4: model statistik MSTL+ETS dan SARIMAX(s=24)+Fourier 168, refit di tiap origin.

Pemakaian:  python 04_statistik.py val   -> memilih panjang konteks dan orde di fold validasi
            python 04_statistik.py test  -> menjalankan konfigurasi terpilih di test 2015
"""
import json
import sys
import time
import numpy as np
import pandas as pd
from statsforecast import StatsForecast
from statsforecast.models import MSTL, AutoETS, ARIMA
from common import (load_processed, test_origins, val_folds, long_actuals, metrics,
                    mase_scale, save_forecast, H_MAX, HORIZONS, OUT, ROOT)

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


SPACE = json.loads((ROOT / "configs/search_space.json").read_text())


def build(fam, cfg):
    """Mengembalikan (model, pakai Fourier 168, log1p) untuk satu setting."""
    if fam == "mstl":
        return MSTL(season_length=cfg["periods"], trend_forecaster=AutoETS(model="ZZN"), alias="m"), False, cfg["log"]
    o, so = cfg["order"]
    return ARIMA(order=tuple(o), seasonal_order=tuple(so), season_length=24, alias="m"), True, cfg["log"]


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "val"
    path = OUT / "metrics/val_statistik.csv"
    if mode == "val":
        # opsional: python 04_statistik.py val sarimax 1,2   -> hanya setting tertentu, baris lain dipertahankan
        fams = [sys.argv[2]] if len(sys.argv) > 2 else ["mstl", "sarimax"]
        old = pd.read_csv(path) if path.exists() and len(sys.argv) > 2 else pd.DataFrame(columns=["model", "trial"])
        for fam in fams:
            ids = [int(i) for i in sys.argv[3].split(",")] if len(sys.argv) > 3 else range(len(SPACE[fam]))
            for i in ids:
                cfg, t0 = SPACE[fam][i], time.time()
                model, ex, lg = build(fam, cfg)
                m = metrics(pd.concat([run(model, "m", f["origins"], cfg["ctx"], ex, lg) for f in val_folds()]), SCALE)
                m = m[m.h.isin(HORIZONS)]
                row = {"model": fam, "trial": i, "setting": json.dumps(cfg), "MAE_mean": m.MAE.mean(),
                       **{f"h{r.h}": r.MAE for r in m.itertuples()}, "seconds": round(time.time() - t0, 1)}
                old = pd.concat([old[~((old.model == fam) & (old.trial == i))], pd.DataFrame([row])])
                old.sort_values(["model", "trial"]).to_csv(path, index=False)
                print(fam, i, cfg, round(row["MAE_mean"], 3), row["seconds"], flush=True)
    else:
        best, out = pd.read_csv(path), []
        for fam in ["mstl", "sarimax"]:
            i = int(best[best.model == fam].sort_values("MAE_mean").iloc[0].trial)
            cfg = SPACE[fam][i]
            model, ex, lg = build(fam, cfg)
            out.append(run(model, "m", test_origins(), cfg["ctx"], ex, lg).assign(model=fam, split="test"))
            print("terpilih", fam, i, cfg, flush=True)
        save_forecast(pd.concat(out), "statistik")
