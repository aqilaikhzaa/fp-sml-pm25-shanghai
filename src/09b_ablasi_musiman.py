"""Langkah 9b: seberapa berguna tiap pola musiman? Ablasi suku kalender LightGBM (skenario 1, setting terpilih)
di test 2015. Analisis penjelas saja, tidak dipakai untuk memilih model."""
import importlib.util
from pathlib import Path
import pandas as pd
from common import TRAIN_END, test_origins, metrics, mase_scale, load_processed, OUT

spec = importlib.util.spec_from_file_location("lgbm", Path(__file__).with_name("05_lightgbm.py"))
lg = importlib.util.module_from_spec(spec)
spec.loader.exec_module(lg)
full = lg.features
GROUPS = {"daily": ("f24", "hour_t"), "weekly": ("f168", "dow_t"), "annual": ("f8766", "month_t")}
SETS = {"none": [], "daily": ["daily"], "weekly": ["weekly"], "annual": ["annual"],
        "daily+weekly": ["daily", "weekly"], "daily+annual": ["daily", "annual"], "daily+weekly+annual": ["daily", "weekly", "annual"]}
val = pd.read_csv(OUT / "metrics/val_lightgbm.csv")
BEST = lg.TRIALS[int(val[val.scenario == 1].sort_values("MAE_mean").iloc[0].trial)]
rows = []
for name, keep in SETS.items():
    drop = tuple(p for g, ps in GROUPS.items() if g not in keep for p in ps)
    lg.features = lambda h, cfg, d=drop: full(h, cfg).pipe(lambda X: X[[c for c in X if not (d and c.startswith(d))]])
    fc = lg.fit_predict(dict(BEST, weekly=True), TRAIN_END, test_origins())
    m = metrics(fc, mase_scale(load_processed()))
    rows.append({"calendar_terms": name, "MAE_mean": m.MAE.mean(), **{f"h{r.h}": r.MAE for r in m.itertuples()}})
    print({k: v if isinstance(v, str) else round(v, 2) for k, v in rows[-1].items()}, flush=True)
pd.DataFrame(rows).to_csv(OUT / "metrics/ablasi_musiman.csv", index=False)
