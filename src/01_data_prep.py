"""Langkah 1: gabung 3 titik ukur, potong 2013–2015, imputasi tanpa melihat masa depan."""
import pandas as pd
from common import RAW, PROC, STATIONS, WEATHER, TRAIN_END

raw = pd.read_csv(RAW)
raw["ts"] = pd.to_datetime(raw[["year", "month", "day", "hour"]])
raw = raw[raw.year >= 2013].set_index("ts").sort_index()

df = pd.DataFrame(index=raw.index)
df["pm"] = raw[STATIONS].mean(axis=1)          # NaN hanya jika ketiga titik kosong
for c in WEATHER:
    df[c] = raw[c]
df["cbwd"] = raw["cbwd"].astype("category").cat.codes

# Imputasi: train boleh interpolasi (semua titik di train), test hanya forward fill
train = df.loc[:TRAIN_END].copy()
test = df.loc[TRAIN_END + pd.Timedelta(hours=1):].copy()
train["pm_filled"] = train["pm"].interpolate(limit_direction="both")
last_train = train["pm_filled"].iloc[-1]
test["pm_filled"] = test["pm"].ffill().fillna(last_train)
for c in WEATHER:
    train[c] = train[c].interpolate(limit_direction="both")
    test[c] = test[c].ffill()
out = pd.concat([train, test])
out.index.name = "ts"
out.to_csv(PROC)

print("jumlah jam:", len(out))
print("jam PM2.5 kosong (sebelum imputasi): train", int(train.pm.isna().sum()),
      "| test", int(test.pm.isna().sum()))
print("missing per titik (%):", (raw[STATIONS].isna().mean() * 100).round(2).to_dict())
print("missing presipitasi (%):", round(raw["precipitation"].isna().mean() * 100, 2))
