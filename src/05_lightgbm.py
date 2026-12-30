"""Langkah 5: LightGBM strategi direct (satu model per horizon), skenario 1 dan 2.

Pemakaian:  python 05_lightgbm.py val   -> 12 setting dari configs/search_space.json di fold validasi
            python 05_lightgbm.py test  -> latih ulang di seluruh train, ramal test 2015
"""
import json
import sys
import numpy as np
import pandas as pd
import lightgbm as lgb
from common import (load_processed, test_origins, val_folds, long_actuals, metrics, mase_scale,
                    save_forecast, HORIZONS, TRAIN_END, WEATHER, OUT, ROOT, SEED)

df = load_processed()
y = df["pm_filled"]
SCALE = mase_scale(df)


def fourier_cols(ts, period, k, prefix):
    t = np.asarray((ts - pd.Timestamp("2013-01-01")) / pd.Timedelta(hours=1))
    return {f"{prefix}{s}{i}": f(2 * np.pi * i * t / period)
            for i in range(1, k + 1) for s, f in (("s", np.sin), ("c", np.cos))}


def features(h, cfg):
    """Fitur di origin t (hanya data <= t) + kalender jam target t+h."""
    X = pd.DataFrame(index=df.index)
    for k in list(range(0, 24)) + [24, 48, 72, 167, 168]:
        X[f"lag{k}"] = y.shift(k)
    for w in [6, 24, 168]:
        X[f"mean{w}"] = y.rolling(w).mean()
    X["std24"] = y.rolling(24).std()
    tgt = df.index + pd.Timedelta(hours=h)
    X["hour_t"] = tgt.hour
    X["month_t"] = tgt.month
    for name, v in fourier_cols(tgt, 24, 2, "f24").items():
        X[name] = v
    for name, v in fourier_cols(tgt, 8766, 2, "f8766").items():
        X[name] = v
    if cfg.get("weekly"):
        X["dow_t"] = tgt.dayofweek
        for name, v in fourier_cols(tgt, 168, 2, "f168").items():
            X[name] = v
    if cfg.get("weather"):
        for c in WEATHER + ["cbwd"]:
            X[c] = df[c]                      # nilai cuaca di jam origin (past-only)
        X["dTEMP3"] = df["TEMP"] - df["TEMP"].shift(3)
        X["dIws3"] = df["Iws"] - df["Iws"].shift(3)
        X["dHUMI3"] = df["HUMI"] - df["HUMI"].shift(3)
    X["h"] = h
    return X


HP = ["learning_rate", "n_estimators", "num_leaves", "min_child_samples", "subsample", "colsample_bytree"]


def feature_group(c):
    if c == "lag0":
        return "Current PM2.5"
    if c.startswith(("lag", "mean", "std")):
        return "Past PM2.5 (lags, means, SD)"
    if c.startswith("f8766") or c == "month_t":
        return "Annual calendar terms"
    if c.startswith("f168") or c == "dow_t":
        return "Weekly calendar terms"
    if c.startswith("f24") or c == "hour_t":
        return "Daily calendar terms"
    return None if c == "h" else "Weather"


def permutation_importance(model, X, actual, log, repeats=50):
    """Kenaikan MAE di data uji bila satu kelompok fitur diacak bersama-sama antar-origin."""
    ok, rng = ~np.isnan(actual), np.random.default_rng(SEED)
    X, actual = X[ok], actual[ok]
    f = (lambda Z: np.expm1(model.predict(Z))) if log else model.predict
    base, rows = np.abs(f(X) - actual).mean(), []
    groups = {}
    for c in X:
        groups.setdefault(feature_group(c), []).append(c)
    for g, cols in groups.items():
        if g is None:
            continue
        inc = []
        for _ in range(repeats):
            Z = X.copy()
            Z[cols] = X[cols].values[rng.permutation(len(X))]
            inc.append(np.abs(f(Z) - actual).mean() - base)
        rows.append({"group": g, "MAE_increase": np.mean(inc), "sd": np.std(inc, ddof=1), "base_MAE": base})
    return pd.DataFrame(rows).sort_values("MAE_increase", ascending=False)


def fit_predict(cfg, train_end, origins):
    out = []
    for h in HORIZONS:
        X = features(h, cfg)
        target = df["pm"].shift(-h)            # aktual asli, jam kosong dibuang
        last_origin = train_end - pd.Timedelta(hours=h)
        m = (X.index <= last_origin) & target.notna() & X.notna().all(axis=1)
        yt = target[m]
        if cfg.get("log"):
            yt = np.log1p(yt)
        model = lgb.LGBMRegressor(**{k: cfg[k] for k in HP}, objective=cfg["obj"], subsample_freq=1,
                                  random_state=SEED, verbose=-1, n_jobs=1)
        model.fit(X[m], yt)
        p = model.predict(X.reindex(origins))
        if cfg.get("log"):
            p = np.expm1(p)
        out.append(pd.DataFrame({"origin": origins, "h": h, "pred": p}))
        if cfg.get("importance") and h == 24:
            permutation_importance(model, X.reindex(origins), df["pm"].reindex(origins + pd.Timedelta(hours=h)).values,
                                   cfg["log"]).to_csv(OUT / "metrics/permutation_h24.csv", index=False)
    p = pd.concat(out)
    return long_actuals(df, origins, HORIZONS).merge(p, on=["origin", "h"])


TRIALS = json.loads((ROOT / "configs/search_space.json").read_text())["lightgbm"]


def val_trial(args):
    i, weather = args
    cfg = dict(TRIALS[i], weather=weather)
    m = metrics(pd.concat([fit_predict(cfg, f["train_end"], f["origins"]) for f in val_folds()]), SCALE)
    return {"scenario": 2 if weather else 1, "trial": i, "setting": json.dumps(TRIALS[i]), "MAE_mean": m.MAE.mean(),
            **{f"h{r.h}": r.MAE for r in m.itertuples()}}


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "val"
    path = OUT / "metrics/val_lightgbm.csv"
    if mode == "val":
        rows = []
        for i in range(len(TRIALS)):
            rows.append(val_trial((i, False)))
            print(i, round(rows[-1]["MAE_mean"], 3), flush=True)
        best = min(rows, key=lambda r: r["MAE_mean"])["trial"]
        rows.append(val_trial((best, True)))              # skenario 2 mewarisi setting skenario 1
        print("terpilih", best, "| dengan cuaca", round(rows[-1]["MAE_mean"], 3))
        pd.DataFrame(rows).to_csv(path, index=False)
    else:
        val = pd.read_csv(path)
        best = int(val[val.scenario == 1].sort_values("MAE_mean").iloc[0].trial)
        out = []
        for label, extra in [("lgbm_s1", {}), ("lgbm_s2_cuaca", {"weather": True, "importance": True})]:
            out.append(fit_predict(dict(TRIALS[best], **extra), TRAIN_END, test_origins()).assign(model=label, split="test"))
        print("setting terpilih:", best, TRIALS[best])
        save_forecast(pd.concat(out), "lightgbm")
