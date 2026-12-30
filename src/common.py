"""Fungsi bersama: konfigurasi, pemuatan data, origin backtest, dan metrik."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw/ShanghaiPM20100101_20151231.csv"
PROC = ROOT / "data/processed/shanghai_hourly.csv"
OUT = ROOT / "outputs"

STATIONS = ["PM_Jingan", "PM_US Post", "PM_Xuhui"]
WEATHER = ["DEWP", "HUMI", "PRES", "TEMP", "Iws", "precipitation"]
TRAIN_END = pd.Timestamp("2014-12-31 23:00")
TEST_START = pd.Timestamp("2015-01-01 00:00")
HORIZONS = [1, 2, 6, 12, 24, 48, 72, 168]
H_MAX = 168
ORIGIN_STEP = 25          # origin digeser 25 jam agar jam origin bergilir
MASE_SCALE = None         # diisi dari data train (MAE Seasonal Naive s=24)
SEED = 42


def load_processed():
    """Data per jam hasil 01_data_prep.py (kolom: pm, pm_filled, cuaca)."""
    return pd.read_csv(PROC, parse_dates=["ts"], index_col="ts")


def make_origins(start, end, step=ORIGIN_STEP, h_max=H_MAX):
    """Daftar forecast origin: jam terakhir yang dianggap sudah diketahui."""
    first = pd.Timestamp(start) - pd.Timedelta(hours=1)
    last = pd.Timestamp(end) - pd.Timedelta(hours=h_max)
    return pd.date_range(first, last, freq=f"{step}h")


def test_origins():
    return make_origins(TEST_START, "2015-12-31 23:00")


def val_folds():
    """Empat fold validasi di dalam train: Sep, Okt, Nov, Des 2014."""
    folds = []
    for m in ["2014-09", "2014-10", "2014-11", "2014-12"]:
        start = pd.Timestamp(m + "-01")
        month_end = start + pd.offsets.MonthEnd(0) + pd.Timedelta(hours=23)
        # target terjauh dibatasi akhir 2014 agar data 2015 tidak tersentuh
        last_target = min(month_end + pd.Timedelta(hours=H_MAX), TRAIN_END)
        origins = make_origins(start, last_target)
        folds.append({"name": m, "train_end": start - pd.Timedelta(hours=1),
                      "origins": origins[origins < month_end]})
    return folds


def mase_scale(df):
    tr = df.loc[:TRAIN_END, "pm_filled"]
    return float((tr - tr.shift(24)).abs().mean())


def rmsse_scale(df):
    tr = df.loc[:TRAIN_END, "pm_filled"]
    return float(np.sqrt(((tr - tr.shift(24)) ** 2).mean()))


def long_actuals(df, origins, horizons=range(1, H_MAX + 1)):
    """Tabel aktual (origin, h, target_ts, actual) untuk dievaluasi."""
    rows = []
    for o in origins:
        for h in horizons:
            t = o + pd.Timedelta(hours=h)
            rows.append((o, h, t))
    out = pd.DataFrame(rows, columns=["origin", "h", "target_ts"])
    out["actual"] = df["pm"].reindex(out["target_ts"]).values
    return out


def metrics(fc, scale, by="h"):
    """fc: kolom actual, pred (+ model). Jam dengan aktual kosong tidak dihitung."""
    d = fc.dropna(subset=["actual", "pred"]).copy()
    d["ae"] = (d.actual - d.pred).abs()
    d["se"] = (d.actual - d.pred) ** 2
    d["sape"] = 200 * d.ae / (d.actual.abs() + d.pred.abs()).replace(0, np.nan)
    g = d.groupby(by)
    res = pd.DataFrame({
        "MAE": g.ae.mean(),
        "RMSE": np.sqrt(g.se.mean()),
        "sMAPE": g.sape.mean(),
        "n": g.size(),
    })
    res["MASE"] = res.MAE / scale
    return res.reset_index()


def save_forecast(fc, name):
    path = OUT / "forecasts" / f"{name}.csv"
    fc.to_csv(path, index=False)
    return path
