"""Langkah 0: tulis ruang pencarian (12 setting per keluarga model) dan daftar origin ke configs/."""
import json
import numpy as np
import pandas as pd
from common import ROOT, SEED, test_origins, val_folds

rng = np.random.default_rng(SEED)
A, B = [[1, 0, 1], [0, 1, 1]], [[2, 0, 1], [1, 1, 1]]
space = {"budget_per_family": 12}
space["mstl"] = [{"log": lg, "ctx": c, "periods": [24, 168]} for lg in (False, True) for c in (336, 672, 1344, 2688)] + \
                [{"log": True, "ctx": c, "periods": [24]} for c in (336, 672, 1344, 2688)]
space["sarimax"] = [{"log": False, "ctx": c, "order": o} for o in (A, B) for c in (336, 672, 1344)] + \
                   [{"log": True, "ctx": c, "order": A} for c in (672, 1344, 2688, 5376, 8064)] + \
                   [{"log": True, "ctx": 1344, "order": B}]
# LightGBM dan N-HiTS: setting awal (versi 1) + 11 tarikan acak
lg = [{"weekly": True, "log": True, "obj": "l2", "learning_rate": 0.03, "n_estimators": 700, "num_leaves": 31,
       "min_child_samples": 50, "subsample": 0.8, "colsample_bytree": 0.8}]
nh = [{"input_size": 336, "log": True, "learning_rate": 1e-3, "max_steps": 500, "batch_size": 32}]
for _ in range(11):
    lg.append({"weekly": bool(rng.integers(2)), "log": bool(rng.integers(2)), "obj": str(rng.choice(["l2", "l1"])),
               "learning_rate": round(float(np.exp(rng.uniform(np.log(0.01), np.log(0.2)))), 4),
               "n_estimators": int(rng.choice([200, 400, 700, 1000])),
               "num_leaves": int(round(np.exp(rng.uniform(np.log(15), np.log(127))))),
               "min_child_samples": int(rng.choice([20, 50, 100, 200])),
               "subsample": float(rng.choice([0.6, 0.8, 1.0])), "colsample_bytree": float(rng.choice([0.6, 0.8, 1.0]))})
    nh.append({"input_size": int(rng.choice([168, 336, 672])), "log": bool(rng.integers(2)),
               "learning_rate": round(float(np.exp(rng.uniform(np.log(1e-4), np.log(1e-2)))), 5),
               "max_steps": int(rng.choice([250, 500, 1000])), "batch_size": int(rng.choice([32, 64]))})
space["lightgbm"], space["nhits"] = lg, nh
space["nhits_seeds"] = [42, 43, 44, 45, 46]
(ROOT / "configs").mkdir(exist_ok=True)
(ROOT / "configs/search_space.json").write_text(json.dumps(space, indent=1))
rows = [(f["name"], o) for f in val_folds() for o in f["origins"]] + [("test", o) for o in test_origins()]
pd.DataFrame(rows, columns=["split", "origin"]).to_csv(ROOT / "configs/split_origins.csv", index=False)
print({k: len(v) for k, v in space.items() if isinstance(v, list)})
