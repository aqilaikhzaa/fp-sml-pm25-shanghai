"""Langkah 3: baseline Persistence, Seasonal Naive s=24 dan s=168 (test 2015 dan fold validasi)."""
import numpy as np
import pandas as pd
from common import load_processed, test_origins, val_folds, long_actuals, save_forecast, H_MAX

df = load_processed()
y = df["pm_filled"]


def baseline_forecasts(origins, split):
    base = long_actuals(df, origins)
    o, h = base["origin"], base["h"]
    out = []
    lags = {
        "persistence": h * 0,
        "snaive24": h - 24 * np.ceil(h / 24).astype(int),
        "snaive168": h - 168 * np.ceil(h / 168).astype(int),
    }
    for name, shift in lags.items():
        src = o + pd.to_timedelta(shift, unit="h")   # selalu <= origin
        fc = base.copy()
        fc["pred"] = y.reindex(src).values
        fc["model"], fc["split"] = name, split
        out.append(fc)
    return pd.concat(out)


fc_test = baseline_forecasts(test_origins(), "test")
fc_val = pd.concat([baseline_forecasts(f["origins"], f["name"]) for f in val_folds()])
save_forecast(pd.concat([fc_test, fc_val]), "baseline")
print(fc_test.groupby(["model", "h"]).apply(lambda d: (d.actual - d.pred).abs().mean())
      .unstack(0).loc[[1, 2, 6, 12, 24, 48, 72, 168]].round(1))
