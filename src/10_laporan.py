"""Langkah 10: tabel dan gambar (berbahasa Inggris) yang dipakai di laporan.

Dijalankan setelah 08_evaluasi.py. Keluaran: outputs/report/*.csv dan outputs/report/*.png.
"""
import glob
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import statsmodels.api as sm
from matplotlib.patches import Rectangle
from scipy import stats
from statsmodels.tsa.stattools import acf
from common import load_processed, HORIZONS, OUT, TRAIN_END, TEST_START, WEATHER

REP = OUT / "report"
REP.mkdir(exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#888", "axes.grid": True, "axes.grid.axis": "y",
                     "grid.color": "#e4e4e4", "axes.axisbelow": True, "savefig.dpi": 220,
                     "axes.titlesize": 9.5, "axes.titleweight": "bold", "axes.titlelocation": "left"})
BLUE, ORANGE, TEAL, GRAY, PURPLE = "#1f5fa8", "#d9661f", "#12806a", "#8a8a8a", "#7a4fb5"
HLAB = ["1 h", "2 h", "6 h", "12 h", "1 d", "2 d", "3 d", "7 d"]

df = load_processed()
fc = pd.concat([pd.read_csv(p, parse_dates=["origin", "target_ts"]) for p in glob.glob(str(OUT / "forecasts/*.csv"))])
fc = fc[fc.split == "test"].dropna(subset=["actual", "pred"]).copy()
full = fc.assign(ae=(fc.actual - fc.pred).abs())[["model", "origin", "h", "ae"]]     # semua jam 1–168
fc = fc[fc.h.isin(HORIZONS)].copy()
fc["ae"], fc["err"] = (fc.actual - fc.pred).abs(), fc.pred - fc.actual

# ---------- Tabel: statistik deskriptif ----------
rows = []
for name, d in [("PM2.5 train", df.loc[:TRAIN_END, "pm"]), ("PM2.5 test", df.loc[TEST_START:, "pm"])] + [(c, df[c]) for c in WEATHER]:
    rows.append({"variable": name, "n": d.notna().sum(), "mean": d.mean(), "sd": d.std(), "min": d.min(),
                 "median": d.median(), "max": d.max(), "skew": d.skew()})
pd.DataFrame(rows).round(2).to_csv(REP / "descriptive.csv", index=False)


# ---------- Tabel: uji DM + koreksi Holm ----------
def dm_stat(loss, lag):
    """Statistik DM dan p-value dua sisi dengan varians Newey-West."""
    loss = np.asarray(loss)
    n, g = len(loss), loss - loss.mean()
    var = (g @ g) / n + 2 * sum((1 - k / (lag + 1)) * (g[k:] @ g[:-k]) / n for k in range(1, lag + 1))
    z = loss.mean() / np.sqrt(var / n)
    return z, 2 * (1 - stats.norm.cdf(abs(z)))


def holm(p):
    p = np.asarray(p)
    order = np.argsort(p)
    out = np.empty(len(p))
    out[order] = np.minimum(np.maximum.accumulate(p[order] * (len(p) - np.arange(len(p)))), 1)
    return out


def dm_test(a, b):
    w = fc[fc.model.isin([a, b])].pivot_table(index=["h", "origin"], columns="model", values="ae").dropna()
    out = []
    for h in HORIZONS:
        loss = w.loc[h][a] - w.loc[h][b]
        z, p = dm_stat(loss, int(np.ceil(h / 25)))
        out.append({"model_a": a, "model_b": b, "h": h, "diff_MAE": loss.mean(), "DM": z, "p": p})
    r = pd.DataFrame(out)
    r["p_holm"] = holm(r.p)
    return r


PAIRS = [("chronos3_s2", "persistence"), ("chronos3_s2", "climatology"), ("chronos3_s2", "sarimax"), ("chronos3_s2", "lgbm_s2_cuaca"),
         ("chronos3_s2", "chronos3_s1"), ("lgbm_s2_cuaca", "lgbm_s1"), ("sarimax", "lgbm_s2_cuaca"),
         ("chronos2_ft_s1", "chronos2_s1")]
dm = pd.concat([dm_test(a, b) for a, b in PAIRS])
dm.to_csv(REP / "dm_holm.csv", index=False)

# ---------- Tabel: cakupan interval 80%, galat per tingkat polusi dan musim ----------
ci = fc[fc.model.isin(["chronos3_s1", "chronos3_s2"])].copy()
ci["cover"], ci["width"] = (ci.actual >= ci.q10) & (ci.actual <= ci.q90), ci.q90 - ci.q10
cov = ci.groupby(["model", "h"])[["cover", "width"]].mean().reset_index()
allh = ci.groupby("model")[["cover", "width"]].mean().reset_index().assign(h="all")
pd.concat([cov, allh]).round(4).to_csv(REP / "interval_coverage.csv", index=False)
LEV = ["≤35", "35–75", "75–115", ">115"]
fc["level"] = pd.cut(fc.actual, [-1, 35, 75, 115, 1e4], labels=LEV)
lev = fc.groupby(["model", "level"], observed=True).agg(MAE=("ae", "mean"), bias=("err", "mean"), n=("ae", "size")).reset_index()
lev.round(2).to_csv(REP / "error_by_level.csv", index=False)
fc["season"] = fc.target_ts.dt.month.map(lambda m: ["Winter", "Spring", "Summer", "Autumn"][(m % 12) // 3])
fc.groupby(["model", "season"]).ae.mean().unstack().round(2).to_csv(REP / "error_by_season.csv")

# ---------- Tabel: kekuatan tiap pola musiman (regresi harmonik pada log PM2.5, data train) ----------
tr = df.loc[:TRAIN_END, "pm_filled"]
ly, t = np.log1p(tr), np.arange(len(tr))
CYC = {"daily": (24, tr.index.hour), "weekly": (168, tr.index.dayofweek), "monthly": (730.5, tr.index.day),
       "annual": (8766, tr.index.month)}
X = pd.DataFrame({f"{k}_{f.__name__}{i}": f(2 * np.pi * i * t / per) for k, (per, _) in CYC.items()
                  for i in (1, 2) for f in (np.sin, np.cos)}, index=tr.index)
hac = sm.OLS(ly, sm.add_constant(X)).fit(cov_type="HAC", cov_kwds={"maxlags": 168})
rows = []
for k, (per, key) in CYC.items():
    R = np.eye(X.shape[1] + 1)[[i + 1 for i, c in enumerate(X) if c.startswith(k)]]
    g = tr.groupby(key).mean()
    rows.append({"cycle": k, "period_h": per, "range_of_means": g.max() - g.min(),
                 "R2_log_pct": 100 * sm.OLS(ly, sm.add_constant(X[[c for c in X if c.startswith(k)]])).fit().rsquared,
                 "p_HAC": float(hac.wald_test(R, scalar=True).pvalue)})
rows.append({"cycle": "all", "R2_log_pct": 100 * hac.rsquared})
pd.DataFrame(rows).to_csv(REP / "seasonal_strength.csv", index=False)

# ---------- Tabel: batas akurasi, blok 6 jam sampai 3 hari, dibanding klimatologi musiman ----------
full["block"] = (full.h - 1) // 6
rows = []
for k in ["chronos3_s2", "chronos3_s1", "sarimax"]:
    w = full[full.model.isin([k, "climatology"]) & (full.block < 12)].groupby(["block", "origin", "model"]).ae.mean().unstack()
    r = pd.DataFrame([{"model": k, "hours": f"{6 * b + 1}-{6 * b + 6}", "MAE": g[k].mean(), "MAE_climatology": g.climatology.mean(),
                       "p": dm_stat(g[k] - g.climatology, int(np.ceil((6 * b + 6) / 25)))[1]} for b, g in w.groupby("block")])
    r["p_holm"] = holm(r.p)
    rows.append(r)
pd.concat(rows).to_csv(REP / "accuracy_limit.csv", index=False)

# ---------- Gambar 1: pola musiman dan ACF (train) ----------
fig, ax = plt.subplots(2, 2, figsize=(6.9, 4.5))
hod, dow, mon = (tr.groupby(k).mean() for k in (tr.index.hour, tr.index.dayofweek, tr.index.month))
ax[0, 0].plot(hod.index, hod.values, "-o", color=BLUE, ms=3)
ax[0, 0].set(title="(a) Hour of day", xticks=range(0, 24, 4), ylabel="Mean PM$_{2.5}$ (µg/m³)", ylim=(50, 65))
ax[0, 1].bar(["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"], dow.values, color=BLUE, width=.65)
ax[0, 1].set(title="(b) Day of week", ylim=(0, 75))
ax[1, 0].bar(range(1, 13), mon.values, color=BLUE, width=.7)
ax[1, 0].set(title="(c) Month", ylabel="Mean PM$_{2.5}$ (µg/m³)", xticks=range(1, 13))
ax[1, 0].set_xticklabels(list("JFMAMJJASOND"))
a = acf(tr, nlags=360, fft=True)
ax[1, 1].fill_between(range(361), a, color=BLUE, alpha=.25, lw=0)
ax[1, 1].plot(a, color=BLUE, lw=1)
for L in (24, 168, 336):
    ax[1, 1].axvline(L, color=ORANGE, lw=.9, ls="--")
    ax[1, 1].text(L + 4, .9, f"{L} h", color=ORANGE, fontsize=8)
ax[1, 1].set(title="(d) Autocorrelation", xlabel="Lag (hours)", ylim=(0, 1.02), xlim=(0, 360))
fig.tight_layout()
fig.savefig(REP / "fig1_seasonality.png")

# ---------- Gambar 2: rancangan evaluasi ----------
fig, ax = plt.subplots(figsize=(6.9, 2.35))
ax.set(xlim=(0, 36.6), ylim=(0, 5.2))
ax.axis("off")
for x, w, c, t in [(0, 20, "#c9dbef", "Fitting (Jan 2013 to Aug 2014)"), (20, 4, "#f6d3b8", "Validation"),
                   (24, 12, "#c4e5dc", "Test (Jan to Dec 2015)")]:
    ax.add_patch(Rectangle((x, 4), w, .8, fc=c, ec="white", lw=1.5))
    ax.text(x + w / 2, 4.4, t, ha="center", va="center", fontsize=8.5)
for i, x in enumerate([25.2, 27.2, 29.2]):
    y = 2.9 - i * .95
    ax.add_patch(Rectangle((x - 7, y), 7, .5, fc="#d9d9d9", ec="none"))
    ax.add_patch(Rectangle((x, y), 2, .5, fc=TEAL, ec="none"))
    ax.text(x - 3.5, y + .25, "context (past only)", ha="center", va="center", fontsize=7.5)
    ax.text(x + 2.3, y + .25, f"origin {i + 1}: forecast 1 to 168 h", va="center", fontsize=7.5)
ax.text(0, 2.6, "Rolling origin in 2015:\n344 origins, moved by 25 h,\nso each hour of the day\nserves as an origin", fontsize=8, va="top")
ax.text(18.2, .25, "Schematic, not to scale", fontsize=7, color="#666")
fig.savefig(REP / "fig2_design.png", bbox_inches="tight", pad_inches=.05)

# ---------- Gambar 3: skill per horizon dan batas akurasi ----------
m = pd.read_csv(OUT / "metrics/test_per_horizon.csv")
fig, ax = plt.subplots(1, 2, figsize=(6.9, 3.2))
for k, lab, c, st in [("chronos3_s2", "Chronos-3 + weather", BLUE, "-o"), ("sarimax", "SARIMAX", ORANGE, "-s"),
                      ("lgbm_s2_cuaca", "LightGBM + weather", TEAL, "-^")]:
    g = m[m.model == k].sort_values("h")
    ax[0].plot(range(8), g.skill * 100, st, color=c, lw=1.5, ms=4, label=lab)
ax[0].axhline(0, color="#333", lw=1)
ax[0].set(title="(a) Skill over the best naive rule", xticks=range(8), xlabel="Forecast horizon", ylabel="Skill (%)")
ax[0].set_xticklabels(HLAB, fontsize=8)
ax[0].legend(frameon=False, fontsize=7.5, loc="upper right")
b6 = full[full.model.isin(["chronos3_s2", "sarimax", "persistence", "climatology"])].groupby(["model", "block"]).ae.mean()
for k, lab, c, st in [("persistence", "Persistence", GRAY, ":"), ("climatology", "Seasonal climatology", "#222", "--"),
                      ("sarimax", "SARIMAX", ORANGE, "-"), ("chronos3_s2", "Chronos-3 + weather", BLUE, "-")]:
    ax[1].plot(b6[k].index * 6 + 3.5, b6[k].values, st, color=c, lw=1.6, label=lab)
ax[1].axvspan(0, 24, color=BLUE, alpha=.08, lw=0)
ax[1].set(title="(b) MAE by lead time (6-hour blocks)", xticks=range(0, 169, 24), xlabel="Lead time (days)",
          ylabel="MAE (µg/m³)", xlim=(0, 168), ylim=(0, 42))
ax[1].set_xticklabels(range(8))
ax[1].legend(frameon=False, fontsize=7.5, loc="lower right")
fig.tight_layout()
fig.savefig(REP / "fig3_skill.png")

# ---------- Gambar 4: kepentingan fitur LightGBM (skenario 2, h=24), dikelompokkan ----------
imp = pd.read_csv(OUT / "metrics/importance_s2_h24.csv", index_col=0).iloc[:, 0]


def group(n):
    if n == "lag0":
        return "Current PM$_{2.5}$ (lag 0)"
    if n.startswith("lag"):
        return "Other PM$_{2.5}$ lags"
    if n.startswith(("mean", "std")):
        return "Rolling mean and SD"
    if n.startswith("f8766") or n == "month_t":
        return "Annual calendar terms"
    if n.startswith("f168") or n == "dow_t":
        return "Weekly calendar terms"
    if n.startswith("f24") or n == "hour_t":
        return "Daily calendar terms"
    return "Weather" if n != "h" else "h"


g = (imp.groupby(group).sum() / imp.sum() * 100).drop("h").sort_values()
g.round(2).rename("share_pct").rename(lambda s: s.replace("$_{2.5}$", "2.5")).to_csv(REP / "importance_grouped.csv")
fig, ax = plt.subplots(figsize=(6.0, 2.5))
ax.barh(g.index, g.values, color=[ORANGE if i == "Weather" else BLUE for i in g.index], height=.62)
for i, v in enumerate(g.values):
    ax.text(v + .5, i, f"{v:.1f}%", va="center", fontsize=8)
ax.grid(False)
ax.set(xlabel="Share of total gain (%)", xlim=(0, g.max() * 1.15))
fig.tight_layout()
fig.savefig(REP / "fig4_importance.png")

# ---------- Gambar 5: cakupan interval dan galat per tingkat polusi ----------
fig, ax = plt.subplots(1, 2, figsize=(6.9, 2.8))
for k, lab, c, st in [("chronos3_s2", "Chronos-3 + weather", BLUE, "-o"), ("chronos3_s1", "Chronos-3", GRAY, "--s")]:
    ax[0].plot(range(8), cov[cov.model == k].cover * 100, st, color=c, ms=4, label=lab)
ax[0].axhline(80, color=ORANGE, lw=1.1, ls="--")
ax[0].text(4.5, 81, "nominal 80%", color=ORANGE, fontsize=8, ha="center")
ax[0].set(title="(a) Coverage of the 80% interval", ylim=(60, 95), ylabel="Observed coverage (%)",
          xticks=range(8), xlabel="Forecast horizon")
ax[0].set_xticklabels(HLAB, fontsize=8)
ax[0].legend(frameon=False, fontsize=8, loc="lower left")
for j, (k, lab, c) in enumerate([("chronos3_s2", "Chronos-3 + weather", BLUE), ("sarimax", "SARIMAX", ORANGE),
                                 ("lgbm_s2_cuaca", "LightGBM + weather", TEAL)]):
    ax[1].bar(np.arange(4) + (j - 1) * .26, lev[lev.model == k].bias, width=.24, color=c, label=lab)
ax[1].axhline(0, color="#333", lw=.8)
ax[1].set(title="(b) Mean error by observed level", xticks=range(4), ylabel="Forecast minus actual (µg/m³)",
          xlabel="Observed PM$_{2.5}$ (µg/m³)")
ax[1].set_xticklabels(LEV)
ax[1].legend(frameon=False, fontsize=8, loc="lower left")
fig.tight_layout()
fig.savefig(REP / "fig5_uncertainty.png")
print("tersimpan di", REP)
