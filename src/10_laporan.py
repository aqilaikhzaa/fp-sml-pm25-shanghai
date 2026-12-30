"""Langkah 10: tabel dan gambar (berbahasa Inggris) yang dipakai di laporan.

Dijalankan setelah 05, 08, 09, dan 09b. Keluaran: outputs/report/*.csv dan outputs/report/*.png.
"""
import glob
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import statsmodels.api as sm
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
from statsmodels.tsa.stattools import acf
from dm import dm_stat, holm
from common import RAW, load_processed, HORIZONS, OUT, TRAIN_END, TEST_START, WEATHER

REP = OUT / "report"
REP.mkdir(exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#888", "axes.grid": True, "axes.grid.axis": "y",
                     "grid.color": "#e4e4e4", "axes.axisbelow": True, "savefig.dpi": 300, "pdf.fonttype": 42,
                     "axes.titlesize": 9.5, "axes.titleweight": "bold", "axes.titlelocation": "left"})
BLUE, ORANGE, TEAL, GRAY, PURPLE = "#0072B2", "#D55E00", "#009E73", "#7a7a7a", "#CC79A7"   # Okabe-Ito, ramah buta warna
HLAB = ["1 h", "2 h", "6 h", "12 h", "1 d", "2 d", "3 d", "7 d"]

df = load_processed()
fc = pd.concat([pd.read_csv(p, parse_dates=["origin", "target_ts"]) for p in glob.glob(str(OUT / "forecasts/*.csv"))])
fc = fc[fc.split == "test"].dropna(subset=["actual", "pred"]).copy()
full = fc.assign(ae=(fc.actual - fc.pred).abs())[["model", "origin", "h", "ae"]]     # semua jam 1–168
fc = fc[fc.h.isin(HORIZONS)].copy()
fc["ae"], fc["err"] = (fc.actual - fc.pred).abs(), fc.pred - fc.actual

# ---------- Tabel: statistik deskriptif ----------
rows = []
raw = pd.read_csv(RAW)
raw = raw[raw.year >= 2013]
for name, d in [("PM2.5 train", df.loc[:TRAIN_END, "pm"]), ("PM2.5 test", df.loc[TEST_START:, "pm"])] + [(c, df[c]) for c in WEATHER]:
    miss = (raw[name] if name in raw else d).isna().mean() * 100
    rows.append({"variable": name, "missing_pct": miss, "n": d.notna().sum(), "mean": d.mean(), "sd": d.std(), "min": d.min(),
                 "median": d.median(), "max": d.max(), "skew": d.skew()})
pd.DataFrame(rows).round(2).to_csv(REP / "descriptive.csv", index=False)


# ---------- Tabel: skor interval 80% (Winkler) Chronos-3 vs interval klimatologi (kuantil 10-90 per bulan x jam) ----------
ytr = df.loc[:TRAIN_END, "pm_filled"]
q = ytr.groupby([ytr.index.month, ytr.index.hour]).quantile([.1, .9]).unstack()
cl = fc[fc.model == "climatology"].copy()
key = pd.MultiIndex.from_arrays([cl.target_ts.dt.month, cl.target_ts.dt.hour])
cl["q10"], cl["q90"] = q[.1].reindex(key).values, q[.9].reindex(key).values
iv = pd.concat([fc[fc.model.isin(["chronos3_s1", "chronos3_s2"])], cl])
iv["cover"], iv["width"] = (iv.actual >= iv.q10) & (iv.actual <= iv.q90), iv.q90 - iv.q10
iv["score"] = iv.width + 10 * (iv.q10 - iv.actual).clip(lower=0) + 10 * (iv.actual - iv.q90).clip(lower=0)
g = iv.groupby(["model", "h"])[["cover", "width", "score"]].mean().reset_index()
pd.concat([g, iv.groupby("model")[["cover", "width", "score"]].mean().reset_index().assign(h="all")]).round(4).to_csv(REP / "interval_score.csv", index=False)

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
                       "p": dm_stat(g[k] - g.climatology, 6 * b + 6)[1]} for b, g in w.groupby("block")])
    r["p_holm"] = holm(r.p)
    rows.append(r)
lim = pd.concat(rows)
lim.to_csv(REP / "accuracy_limit.csv", index=False)
# Definisi batas akurasi: akhir blok 6 jam terakhir yang signifikan lebih baik dari klimatologi (DM-HLN, Holm, 5%),
# dengan syarat semua blok sebelumnya juga signifikan.
lim["ok"] = (lim.MAE < lim.MAE_climatology) & (lim.p_holm < 0.05)
lim["end"] = lim.hours.str.split("-").str[1].astype(int)
pd.DataFrame([{"model": k, "accuracy_limit_h": int(g.end[g.ok.cummin()].max()) if g.ok.iloc[0] else 0}
              for k, g in lim.groupby("model", sort=False)]).to_csv(REP / "accuracy_limit_summary.csv", index=False)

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
for ext in ("png", "pdf"):
    fig.savefig(REP / f"fig1_seasonality.{ext}")

# ---------- Gambar 2: pipeline ----------
for f, k in [("val_statistik", "mstl"), ("val_statistik", "sarimax"), ("val_deep_learning", "nhits"), ("val_lightgbm", "lightgbm")]:
    v = pd.read_csv(OUT / f"metrics/{f}.csv")
    v = v[v.model == k] if "model" in v else v[v.scenario == 1]
    assert len(v) == 12, (k, len(v))
fig, ax = plt.subplots(figsize=(6.9, 5.5))
ax.set(xlim=(0, 100), ylim=(0, 80))
ax.axis("off")
LB, LO, LG, LGR = "#e3edf8", "#fbe9dc", "#dff1ec", "#f1f1f1"


def box(x, y, w, h, title, text, fc):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.2", fc=fc, ec="#777", lw=.8))
    ax.text(x + 1.5, y + h - 1.6, title, fontsize=8.2, weight="bold", va="top")
    ax.text(x + 1.5, y + h - 5.4, text, fontsize=7.1, va="top", linespacing=1.35)


def arrow(a, b, st="-", c="#444"):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=9, lw=1.1, ls=st, color=c, shrinkA=0, shrinkB=0))


box(0, 61, 31, 19, "1  Data", "UCI, Shanghai, 3 sites, hourly\n2013 to 2015: 26,280 hours\nPM$_{2.5}$ and 7 weather variables", LB)
box(34.5, 61, 31, 19, "2  Cleaning", "mean of available sites\n14 empty hours filled: 13 in\ntraining, 1 in test (past value)\nerrors use observed hours only", LB)
box(69, 61, 31, 19, "3  Inputs at origin $t$", "past PM$_{2.5}$ up to $t$\ncalendar of the target hour\nweather up to $t$ (scenario 2)\nno future weather", LB)
arrow((31, 70.5), (34.5, 70.5)); arrow((65.5, 70.5), (69, 70.5)); arrow((84.5, 61), (84.5, 56.4))
for x, w, c, t in [(0, 55.5, "#bcd3ec", "Training: Jan 2013 to Aug 2014"), (55.5, 11.1, "#f4c6a2", "Validation"), (66.6, 33.4, "#a9dacc", "Test: Jan to Dec 2015")]:
    ax.add_patch(Rectangle((x, 51.4), w, 5, fc=c, ec="white", lw=1.2))
    ax.text(x + w / 2, 53.9, t, ha="center", va="center", fontsize=7.6)
ax.text(0, 48.6, "4  Split, drawn to scale. Validation: 4 monthly folds (Sep to Dec 2014), 112 origins.\n    Training ends before each fold. Test: 344 rolling origins, 25 h apart, horizons 1 to 168 h.", fontsize=6.9, va="top", linespacing=1.35)
box(0, 21, 47, 21.5, "5  Models", "Naive: persistence, seasonal naive (24, 168 h),\n   seasonal climatology\nStatistical: MSTL + ETS, SARIMAX\nMachine learning: LightGBM, N-HiTS (5 seeds)\nFoundation: Chronos-3 (main), Chronos-2", LGR)
box(53, 21, 47, 21.5, "6  Tuning", "12 settings for each of MSTL + ETS, SARIMAX,\nLightGBM and N-HiTS, on the same 4 folds\nchosen by mean MAE over 8 horizons\nChronos models: no tuning\ntest data are never used for selection", LO)
arrow((88, 45), (88, 42.5), "--", ORANGE); ax.plot([63.8, 63.8, 88, 88], [51.4, 50.2, 50.2, 45], color=ORANGE, lw=1.1, ls="--"); arrow((53, 30), (47, 30), "--", ORANGE)
box(0, 0, 63, 16.5, "7  Evaluation on 2015", "MAE per horizon (primary), RMSE, MASE, RMSSE, skill\nDiebold-Mariano test with HLN and Holm corrections\naccuracy limit against climatology; interval score and coverage", LG)
box(68, 0, 32, 16.5, "8  Use", "how many hours ahead a\nforecast can support a\npublic warning", LG)
arrow((23, 21), (23, 16.5)); arrow((63, 8), (68, 8))
ax.plot([53, 58], [18.7, 18.7], color="#444", lw=1.1); ax.text(59, 18.7, "data flow", fontsize=7, va="center")
ax.plot([73, 78], [18.7, 18.7], color=ORANGE, lw=1.1, ls="--"); ax.text(79, 18.7, "model selection", fontsize=7, va="center")
for ext in ("png", "pdf"):
    fig.savefig(REP / f"fig2_pipeline.{ext}", bbox_inches="tight", pad_inches=.04)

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
for ext in ("png", "pdf"):
    fig.savefig(REP / f"fig3_skill.{ext}")

# ---------- Gambar 4: permutation importance LightGBM + cuaca di data uji, h=24 ----------
g = pd.read_csv(OUT / "metrics/permutation_h24.csv").sort_values("MAE_increase")
fig, ax = plt.subplots(figsize=(6.0, 2.3))
ax.barh([x.replace("PM2.5", "PM$_{2.5}$") for x in g.group], g.MAE_increase, xerr=g.sd, height=.6,
        color=[ORANGE if x == "Weather" else BLUE for x in g.group], error_kw={"lw": 1, "ecolor": "#333"})
ax.axvline(0, color="#333", lw=.8)
ax.grid(False)
ax.set(xlabel="Increase in test MAE when the group is shuffled (µg/m³)")
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(REP / f"fig4_importance.{ext}")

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
for ext in ("png", "pdf"):
    fig.savefig(REP / f"fig5_uncertainty.{ext}")
print("tersimpan di", REP)
