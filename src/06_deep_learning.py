"""Langkah 6: deep learning dari nol (N-HiTS, neuralforecast), multi-output 168 jam.

Pemakaian:  python 06_deep_learning.py val              -> 12 setting dari configs/search_space.json di fold validasi
            python 06_deep_learning.py test             -> setting terpilih, 5 seed, ramal test 2015
"""
import json
import sys
import logging
import numpy as np
import pandas as pd
import torch
from neuralforecast import NeuralForecast
from neuralforecast.models import NHITS
from neuralforecast.losses.pytorch import MAE
from common import (load_processed, test_origins, val_folds, long_actuals, metrics, mase_scale,
                    save_forecast, TRAIN_END, H_MAX, HORIZONS, OUT, ROOT, SEED)

torch.set_num_threads(1)          # hasil tidak bergantung pada jumlah inti CPU

logging.getLogger("pytorch_lightning").setLevel(logging.ERROR)
df = load_processed()
y = df["pm_filled"]
SCALE = mase_scale(df)


def make_model(cfg, seed):
    return NHITS(h=H_MAX, input_size=cfg["input_size"], loss=MAE(), scaler_type="robust", max_steps=cfg["max_steps"],
                 learning_rate=cfg["learning_rate"], batch_size=cfg["batch_size"], random_seed=seed,
                 enable_progress_bar=False, enable_model_summary=False, logger=False, accelerator="cpu")


def fit_predict(cfg, train_end, origins, seed=SEED):
    input_size, log = cfg["input_size"], cfg["log"]
    f = np.log1p if log else (lambda v: v)
    train = pd.DataFrame({"unique_id": "sh", "ds": y.loc[:train_end].index, "y": f(y.loc[:train_end].values)})
    nf = NeuralForecast(models=[make_model(cfg, seed)], freq="h")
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


SPACE = json.loads((ROOT / "configs/search_space.json").read_text())

if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "val"
    path = OUT / "metrics/val_deep_learning.csv"
    if mode == "val":
        # opsional: python 06_deep_learning.py val 7,8 berkas.csv  -> sebagian setting ke berkas lain
        ids = [int(i) for i in sys.argv[2].split(",")] if len(sys.argv) > 2 else range(len(SPACE["nhits"]))
        path = OUT / "metrics" / sys.argv[3] if len(sys.argv) > 3 else path
        rows = []
        for i in ids:
            cfg = SPACE["nhits"][i]
            m = metrics(pd.concat([fit_predict(cfg, f["train_end"], f["origins"]) for f in val_folds()]), SCALE)
            m = m[m.h.isin(HORIZONS)]
            rows.append({"model": "nhits", "trial": i, "setting": json.dumps(cfg), "MAE_mean": m.MAE.mean(),
                         **{f"h{r.h}": r.MAE for r in m.itertuples()}})
            print(i, cfg, round(rows[-1]["MAE_mean"], 3), flush=True)
            pd.DataFrame(rows).to_csv(path, index=False)
    else:
        best = int(pd.read_csv(path).sort_values("MAE_mean").iloc[0].trial)
        cfg = SPACE["nhits"][best]
        print("terpilih", best, cfg, flush=True)
        out = [fit_predict(cfg, TRAIN_END, test_origins(), seed).assign(model="nhits", split="test", seed=seed)
               for seed in SPACE["nhits_seeds"]]
        save_forecast(pd.concat(out), "deep_learning")
