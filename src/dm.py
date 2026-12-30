"""Fungsi uji Diebold-Mariano (galat absolut) antar dua model per horizon.

Varians Newey-West, koreksi sampel kecil Harvey-Leybourne-Newbold (HLN), distribusi t, dan p-value Holm."""
import glob
import numpy as np
import pandas as pd
from scipy import stats
from common import HORIZONS, OUT


def dm_stat(loss, h, step=25, lag=None):
    """loss: selisih galat per origin (terurut waktu). Origin berjarak 25 jam, jadi ramalan h jam
    tumpang tindih dengan ceil(h/25) origin berikutnya. lag dapat diisi manual untuk uji sensitivitas."""
    d = np.asarray(loss, float)
    n, lag = len(d), int(np.ceil(h / step)) if lag is None else lag
    g = d - d.mean()
    var = (g @ g) / n + 2 * sum((1 - k / (lag + 1)) * (g[k:] @ g[:-k]) / n for k in range(1, lag + 1))
    k = lag + 1
    hln = np.sqrt((n + 1 - 2 * k + k * (k - 1) / n) / n)
    z = hln * d.mean() / np.sqrt(var / n)
    return z, 2 * stats.t.sf(abs(z), n - 1)


def holm(p):
    p = np.asarray(p)
    order = np.argsort(p)
    out = np.empty(len(p))
    out[order] = np.minimum(np.maximum.accumulate(p[order] * (len(p) - np.arange(len(p)))), 1)
    return out


def dm_table(fc, a, b, lag=None):
    """fc: ramalan test. Galat model dengan beberapa seed dirata-ratakan per origin dulu."""
    d = fc[fc.model.isin([a, b]) & fc.h.isin(HORIZONS)].dropna(subset=["actual", "pred"])
    d = d.assign(ae=(d.actual - d.pred).abs())
    w = d.pivot_table(index=["h", "origin"], columns="model", values="ae").dropna()
    rows = []
    for h in HORIZONS:
        loss = (w.loc[h][a] - w.loc[h][b]).sort_index()
        z, p = dm_stat(loss, h, lag=lag)
        rows.append({"model_a": a, "model_b": b, "h": h, "diff_MAE": loss.mean(), "DM_HLN": z, "p": p})
    r = pd.DataFrame(rows)
    r["p_holm"] = holm(r.p)
    return r


def load_test():
    fc = pd.concat([pd.read_csv(p, parse_dates=["origin", "target_ts"]) for p in sorted(glob.glob(str(OUT / "forecasts/*.csv")))])
    return fc[fc.split == "test"]

