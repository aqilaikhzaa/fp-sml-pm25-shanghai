"""Langkah 6: deep learning dari nol (N-HiTS dan LSTM, neuralforecast), multi-output 168 jam.

Pemakaian:  python 06_deep_learning.py val              -> bandingkan konfigurasi di fold validasi
            python 06_deep_learning.py test             -> N-HiTS terpilih, ramal test 2015
            python 06_deep_learning.py test nhits,lstm  -> ikut LSTM (disarankan di GPU, lambat di CPU)
"""
import sys
import logging
import numpy as np
import pandas as pd
from neuralforecast import NeuralForecast
from neuralforecast.models import NHITS, LSTM
from neuralforecast.losses.pytorch import MAE
from common import (load_processed, test_origins, val_folds, long_actuals, metrics, mase_scale,
                    save_forecast, TRAIN_END, H_MAX, HORIZONS, OUT, SEED)

logging.getLogger("pytorch_lightning").setLevel(logging.ERROR)
df = load_processed()
y = df["pm_filled"]
SCALE = mase_scale(df)


def make_model(name, input_size):
    common = dict(h=H_MAX, input_size=input_size, loss=MAE(), scaler_type="robust",
                  max_steps=500, random_seed=SEED, enable_progress_bar=False,
                  enable_model_summary=False, logger=False, accelerator="cpu")
    if name == "nhits":
        return NHITS(**common, learning_rate=1e-3, batch_size=32)
    return LSTM(**common, learning_rate=1e-3, batch_size=32, encoder_hidden_size=64,
                decoder_hidden_size=64, num_lr_decays=3)


def fit_predict(name, input_size, train_end, origins, log=False):
    f = np.log1p if log else (lambda v: v)
    train = pd.DataFrame({"unique_id": "sh", "ds": y.loc[:train_end].index, "y": f(y.loc[:train_end].values)})
    nf = NeuralForecast(models=[make_model(name, input_size)], freq="h")
    nf.fit(train)
    panel = []
    for o in origins:
        idx = pd.date_range(o - pd.Timedelta(hours=input_size - 1), o, freq="h")
        panel.append(pd.DataFrame({"unique_id": str(o), "ds": idx, "y": f(y.reindex(idx).values)}))
    p = nf.predict(df=pd.concat(panel)).reset_index()
    col = [c for c in p.columns if c not in ("unique_id", "ds", "index")][0]
    p["origin"] = pd.to_datetime(p["unique_id"])
    p["h"] = ((p["ds"] - p["origin"]) / pd.Timedelta(hours=1)).astype(int)
    p = p.rename(columns={col: "pred"})[["origin", "h", "pred"]]
    if log:
        p["pred"] = np.expm1(p["pred"])
    return long_actuals(df, origins).merge(p, on=["origin", "h"])


# nilai: (arsitektur, panjang input, transformasi log1p)
# log1p dipakai karena terbukti membantu di LightGBM dan SARIMAX (lihat val_lightgbm.csv, val_statistik.csv)
CONFIGS = {"nhits_336_log": ("nhits", 336, True), "lstm_336_log": ("lstm", 336, True)}

if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "val"
    if mode == "val":
        path = OUT / "metrics/val_deep_learning.csv"
        rows = pd.read_csv(path).to_dict("records") if path.exists() else []
        done = {r["config"] for r in rows}
        for cname, (name, inp, lg) in CONFIGS.items():
            if cname in done:
                continue
            fc = pd.concat([fit_predict(name, inp, f["train_end"], f["origins"], lg) for f in val_folds()])
            m = metrics(fc, SCALE)
            m = m[m.h.isin(HORIZONS)]
            rows.append({"config": cname, "MAE_rata2": m.MAE.mean(), **{f"h{r.h}": r.MAE for r in m.itertuples()}})
            print({k: (round(v, 2) if isinstance(v, float) else v) for k, v in rows[-1].items()}, flush=True)
            pd.DataFrame(rows).to_csv(path, index=False)
    else:
        val = pd.read_csv(OUT / "metrics/val_deep_learning.csv")
        out = []
        fams = sys.argv[2].split(",") if len(sys.argv) > 2 else ["nhits"]
        for fam in fams:
            r = val[val.config.str.startswith(fam)].sort_values("MAE_rata2").iloc[0]
            name, inp, lg = CONFIGS[r.config]
            fc = fit_predict(name, inp, TRAIN_END, test_origins(), lg)
            fc["model"], fc["split"] = fam, "test"
            out.append(fc)
            print(fam, r.config, flush=True)
        save_forecast(pd.concat(out), "deep_learning")
