"""Langkah 11: pemeriksaan kewajaran (sanity checks) untuk leakage dan data."""
import json
import numpy as np
import pandas as pd
from common import RAW, WEATHER, TEST_START, load_processed, test_origins, val_folds, TRAIN_END, OUT

df, raw, res = load_processed(), pd.read_csv(RAW), {}
raw = raw[raw.year >= 2013]
res["duplicate_timestamps"] = int(raw.duplicated(["year", "month", "day", "hour"]).sum())
res["hours_in_order_no_gaps"] = bool((df.index.to_series().diff().dropna() == pd.Timedelta(hours=1)).all())
gap = df.index[df.pm.isna() & (df.index <= TRAIN_END)]
near = sum(any(abs((g - o) / pd.Timedelta(hours=1)) <= 1 for g in gap) for f in val_folds() for o in f["origins"])
res["missing_train_hours"], res["validation_origins_next_to_a_gap"] = len(gap), int(near)
raw["ts"] = pd.to_datetime(raw[["year", "month", "day", "hour"]])
w = raw.set_index("ts")
vo = [o for f in val_folds() for o in f["origins"]]
res["missing_weather_hours_train"] = {c: int(w.loc[:TRAIN_END, c].isna().sum()) for c in WEATHER + ["cbwd"]}
res["missing_weather_hours_test"] = {c: int(w.loc[TEST_START:, c].isna().sum()) for c in WEATHER + ["cbwd"]}
res["validation_origins_with_interpolated_precipitation"] = int(w.loc[vo, "precipitation"].isna().sum())
res["test_origins_with_carried_forward_precipitation"] = int(w.precipitation.reindex(test_origins()).isna().sum())
res["last_validation_target"] = str(max(o for f in val_folds() for o in f["origins"]) + pd.Timedelta(hours=168))
res["first_test_origin"], res["n_test_origins"] = str(test_origins()[0]), len(test_origins())
f = pd.read_csv(OUT / "forecasts/baseline.csv", parse_dates=["origin", "target_ts"])
res["targets_after_origin"] = bool((f.target_ts > f.origin).all())
(OUT / "metrics/sanity_checks.json").write_text(json.dumps(res, indent=1))
print(json.dumps(res, indent=1))
