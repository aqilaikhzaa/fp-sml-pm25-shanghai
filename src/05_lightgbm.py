"""Langkah 5: LightGBM strategi direct (satu model per horizon), skenario 1 dan 2.

Pemakaian:  python 05_lightgbm.py val   -> uji opsi fitur/target di fold validasi
            python 05_lightgbm.py test  -> latih ulang di seluruh train, ramal test 2015
"""
import sys
import numpy as np
import pandas as pd
import lightgbm as lgb
from common import (load_processed, test_origins, val_folds, long_actuals, metrics, mase_scale,
                    save_forecast, HORIZONS, TRAIN_END, WEATHER, OUT, SEED)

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
        model = lgb.LGBMRegressor(n_estimators=700, learning_rate=0.03, num_leaves=31,
                                  min_child_samples=50, subsample=0.8, subsample_freq=1,
                                  colsample_bytree=0.8, objective=cfg.get("obj", "l2"),
                                  random_state=SEED, verbose=-1, n_jobs=1)
        model.fit(X[m], yt)
        p = model.predict(X.reindex(origins))
        if cfg.get("log"):
            p = np.expm1(p)
        out.append(pd.DataFrame({"origin": origins, "h": h, "pred": p}))
        if cfg.get("keep_importance") and h == 24:
            imp = pd.Series(model.booster_.feature_importance("gain"), index=X.columns)
            imp.sort_values(ascending=False).to_csv(OUT / f"metrics/importance_{cfg['name']}_h24.csv")
    p = pd.concat(out)
    return long_actuals(df, origins, HORIZONS).merge(p, on=["origin", "h"])


CONFIGS = {
    "tanpa_mingguan": {},
    "dengan_mingguan": {"weekly": True},
    "mingguan_log": {"weekly": True, "log": True},
    "mingguan_l1": {"weekly": True, "obj": "l1"},
    "tanpa_mingguan_log": {"log": True},
    "mingguan_cuaca": {"weekly": True, "weather": True},
    "mingguan_log_cuaca": {"weekly": True, "log": True, "weather": True},
}

if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "val"
    if mode == "val":
        rows = []
        for name, cfg in CONFIGS.items():
            fc = pd.concat([fit_predict(cfg, f["train_end"], f["origins"]) for f in val_folds()])
            m = metrics(fc, SCALE)
            rows.append({"config": name, "MAE_rata2": m.MAE.mean(), **{f"h{r.h}": r.MAE for r in m.itertuples()}})
            print({k: (round(v, 2) if isinstance(v, float) else v) for k, v in rows[-1].items()}, flush=True)
        pd.DataFrame(rows).to_csv(OUT / "metrics/val_lightgbm.csv", index=False)
    else:
        val = pd.read_csv(OUT / "metrics/val_lightgbm.csv")
        s1 = val[~val.config.str.contains("cuaca")].sort_values("MAE_rata2").iloc[0].config
        cfg1 = dict(CONFIGS[s1], name="s1", keep_importance=True)
        cfg2 = dict(cfg1, weather=True, name="s2")
        out = []
        for label, cfg in [("lgbm_s1", cfg1), ("lgbm_s2_cuaca", cfg2)]:
            fc = fit_predict(cfg, TRAIN_END, test_origins())
            fc["model"], fc["split"] = label, "test"
            out.append(fc)
        print("konfigurasi skenario 1:", s1)
        save_forecast(pd.concat(out), "lightgbm")
