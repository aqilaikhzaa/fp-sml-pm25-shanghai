"""Langkah 7: foundation model (Chronos-3 utama, Chronos-2 pembanding). Dijalankan di Google Colab
karena bobot model diunduh dari Hugging Face.

Pemakaian (Colab):
    !pip install "chronos-forecasting>=3.0"
    !python src/07_foundation.py --model chronos3 --scenario 1
    !python src/07_foundation.py --model chronos2 --scenario 1
    !python src/07_foundation.py --model chronos2_ft --scenario 1
    !python src/07_foundation.py --model chronos3 --scenario 2
"""
import argparse
import numpy as np
import pandas as pd
import torch
from common import (load_processed, test_origins, long_actuals, save_forecast, TRAIN_END,
                    WEATHER, H_MAX, SEED)

MODEL_IDS = {
    "chronos3": "amazon/chronos-3-base",   # di CPU: ganti ke ukuran tiny/mini (cek nama persis di Hugging Face)
    "chronos2": "amazon/chronos-2",
    "chronos2_ft": "amazon/chronos-2",
}
CONTEXT = 2048            # jam konteks per origin (±12 minggu)
QUANTILES = [0.1, 0.5, 0.9]

df = load_processed()
y = df["pm_filled"]


def calendar(idx):
    """Kovariat yang sudah diketahui ke depan (known-future)."""
    return pd.DataFrame({"hour": idx.hour, "dow": idx.dayofweek, "month": idx.month}, index=idx)


def build_inputs(origins, scenario):
    hist, futr = [], []
    for o in origins:
        idx = pd.date_range(o - pd.Timedelta(hours=CONTEXT - 1), o, freq="h")
        h = calendar(idx)
        h["target"] = y.reindex(idx).values
        if scenario == 2:
            for c in WEATHER:                       # cuaca hanya sampai origin (past-only)
                h[c] = df[c].reindex(idx).values
        h["item_id"], h["timestamp"] = str(o), idx
        fidx = pd.date_range(o + pd.Timedelta(hours=1), periods=H_MAX, freq="h")
        f = calendar(fidx)
        f["item_id"], f["timestamp"] = str(o), fidx
        hist.append(h.reset_index(drop=True))
        futr.append(f.reset_index(drop=True))
    return pd.concat(hist), pd.concat(futr)


def load_pipeline(name):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if name == "chronos3":
        from chronos import Chronos3Pipeline
        return Chronos3Pipeline.from_pretrained(MODEL_IDS[name], device_map=device)
    from chronos import Chronos2Pipeline
    pipe = Chronos2Pipeline.from_pretrained(MODEL_IDS[name], device_map=device)
    if name == "chronos2_ft":
        # fine-tune ringan hanya dengan data train (<= 2014)
        train = y.loc[:TRAIN_END].values.astype("float32")
        pipe = pipe.fit(inputs=[{"target": train}], prediction_length=H_MAX,
                        num_steps=1000, learning_rate=1e-5, batch_size=32, context_length=CONTEXT)
    return pipe


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=list(MODEL_IDS), default="chronos3")
    ap.add_argument("--scenario", type=int, choices=[1, 2], default=1)
    args = ap.parse_args()
    torch.manual_seed(SEED)

    origins = test_origins()
    hist, futr = build_inputs(origins, args.scenario)
    pipe = load_pipeline(args.model)
    pred = pipe.predict_df(hist, future_df=futr, id_column="item_id", timestamp_column="timestamp",
                           target="target", prediction_length=H_MAX, quantile_levels=QUANTILES, cross_learning=False)
    pred["origin"] = pd.to_datetime(pred["item_id"])
    pred["h"] = ((pd.to_datetime(pred["timestamp"]) - pred["origin"]) / pd.Timedelta(hours=1)).astype(int)
    qcols = {str(q): f"q{int(q * 100)}" for q in QUANTILES}
    pred = pred.rename(columns=qcols)
    pred["pred"] = pred["q50"]                      # median dipakai sebagai ramalan titik
    fc = long_actuals(df, origins).merge(pred[["origin", "h", "pred", "q10", "q90"]], on=["origin", "h"])
    label = f"{args.model}_s{args.scenario}"
    fc["model"], fc["split"] = label, "test"
    save_forecast(fc, label)
    print("tersimpan:", label, "| MAE rata-rata semua h:", round((fc.actual - fc.pred).abs().mean(), 2))
