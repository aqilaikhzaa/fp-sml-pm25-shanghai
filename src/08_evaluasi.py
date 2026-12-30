"""Langkah 8: gabungkan semua ramalan test 2015, hitung metrik per horizon, skill, dan batas akurasi."""
import glob
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import load_processed, metrics, mase_scale, rmsse_scale, HORIZONS, OUT

df = load_processed()
SCALE = mase_scale(df)
BASELINES = ["persistence", "snaive24", "snaive168", "climatology"]

fc = pd.concat([pd.read_csv(p, parse_dates=["origin", "target_ts"]) for p in glob.glob(str(OUT / "forecasts/*.csv"))])
fc = fc[(fc.split == "test") & fc.h.isin(HORIZONS)]

# origin yang sama untuk semua model agar perbandingan adil
common_origins = set.intersection(*[set(g.origin) for _, g in fc.groupby("model")])
fc = fc[fc.origin.isin(common_origins)]

m = metrics(fc, SCALE, by=["model", "h"])
m["RMSSE"] = m.RMSE / rmsse_scale(df)
best_base = m[m.model.isin(BASELINES)].groupby("h").MAE.min().rename("MAE_baseline_terkuat")
m = m.merge(best_base, on="h")
m["skill"] = 1 - m.MAE / m.MAE_baseline_terkuat
m.to_csv(OUT / "metrics/test_per_horizon.csv", index=False)


def horizon_skill_positif(g):
    """Horizon terjauh dengan skill > 0 di semua horizon sebelumnya. Deskriptif, TANPA uji signifikansi.
    Batas akurasi resmi (dengan uji) ada di outputs/report/accuracy_limit_summary.csv."""
    ok = g.sort_values("h").skill > 0
    hs = g.sort_values("h").h[ok.cummin()]
    return int(hs.max()) if len(hs) else 0


ringkas = m.groupby("model").agg(MAE_rata2=("MAE", "mean"), RMSE_rata2=("RMSE", "mean"),
                                 sMAPE_rata2=("sMAPE", "mean"), MASE_rata2=("MASE", "mean"), RMSSE_rata2=("RMSSE", "mean"),
                                 skill_rata2=("skill", "mean"))
ringkas["horizon_skill_positif_jam"] = m.groupby("model").apply(horizon_skill_positif)
ringkas = ringkas.sort_values("MAE_rata2")
ringkas.to_csv(OUT / "metrics/test_ringkasan.csv")
print(ringkas.round(3))
print(m.pivot(index="model", columns="h", values="MAE").loc[ringkas.index].round(1))
print(m.pivot(index="model", columns="h", values="skill").loc[ringkas.index].round(3))

# Sebaran antar-seed N-HiTS (MAE rata-rata 8 horizon per seed)
if "seed" in fc:
    s = fc[fc.model == "nhits"].dropna(subset=["actual"]).assign(ae=lambda d: (d.actual - d.pred).abs())
    s.groupby(["seed", "h"]).ae.mean().groupby("seed").mean().rename("MAE_mean").to_csv(OUT / "metrics/nhits_seeds.csv")

# Selang kepercayaan 95% MAE rata-rata: circular block bootstrap atas origin (blok 14 origin, sekitar 2 minggu)
fc["ae"] = (fc.actual - fc.pred).abs()
W = fc.groupby(["model", "origin", "h"]).ae.mean().groupby(["model", "origin"]).mean().unstack(0).sort_index()
rng, n, L = np.random.default_rng(42), len(W), 14
idx = np.array([np.concatenate([np.arange(i, i + L) % n for i in rng.integers(0, n, n // L + 1)])[:n] for _ in range(2000)])
boot = W.values[idx].mean(axis=1)
pd.DataFrame({"model": W.columns, "MAE": W.mean().values, "ci_low": np.percentile(boot, 2.5, axis=0),
              "ci_high": np.percentile(boot, 97.5, axis=0)}).to_csv(OUT / "metrics/mae_bootstrap_ci.csv", index=False)

# Grafik MAE dan skill per horizon
lab = ["1j", "2j", "6j", "12j", "1h", "2h", "3h", "7h"]
for col, fname, ylab in [("MAE", "test_mae_per_horizon.png", "MAE (µg/m³)"),
                         ("skill", "test_skill_per_horizon.png", "Skill vs baseline terkuat")]:
    fig, ax = plt.subplots(figsize=(14, 7), dpi=110)
    for name, g in m.groupby("model"):
        g = g.sort_values("h")
        style = "--" if name in BASELINES else "-o"
        ax.plot(range(len(HORIZONS)), g[col], style, lw=2, ms=5, label=name)
    if col == "skill":
        ax.axhline(0, color="#444", lw=1)
    ax.set_xticks(range(len(HORIZONS)))
    ax.set_xticklabels(["1 jam", "2 jam", "6 jam", "12 jam", "1 hari", "2 hari", "3 hari", "7 hari"])
    ax.set_xlabel("Horizon")
    ax.set_ylabel(ylab)
    ax.grid(axis="y", color="#ddd")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, ncol=2, fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "figures" / fname)
    plt.close(fig)
