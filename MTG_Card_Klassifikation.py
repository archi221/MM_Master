# %% read Data
# pyright: reportCallIssue=false
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path


GENUTZTE_TYPEN = [
    "commander",
    "core",
    "expansion",
    "draft_innovation",
    "commander",
    "masters",
    "starter",
    "duel_deck",
    "premium_deck",
    "box",
]

local_path = Path.home()
dataPath = local_path.as_posix() + "/MM_Data/"

df = pd.read_parquet(
    (dataPath + "mtg_metadata.parquet"),
    columns=[
        "id",
        "NAME",
        "set_code",
        "bild_id",
    ],
)
df_sets = pd.read_csv(
    dataPath + "sets.csv",
    usecols=[
        "code",
        "name",
        "releaseDate",
        "type",
    ],
)

df_sets = df_sets.rename(columns={"name": "set_name"})
df_sets["releaseDate"] = pd.to_datetime(df_sets["releaseDate"])

df_data = pd.read_csv(
    dataPath + "cards.csv",
    usecols=[
        "artist",
        "manaCost",
        "manaValue",
        "name",
        "setCode",
    ],
)
maske = df_data.duplicated(subset=["setCode", "name"], keep=False)
doppel = df_data[maske].sort_values(["setCode", "name"])
print(len(doppel))  # wie viele Zeilen es insgesamt sind
doppel.head(40)  # nur die ersten 40 ansehen
doppel.to_csv("doppelte.csv")  # alles in eine Datei
# df = df[df["LEGALITIES"].fillna("").astype(str).str.strip().ne("")]
# df.to_csv("test.csv")
print(df.columns.tolist())
print(df_data.columns.tolist())
print(df_sets.columns.tolist())

df = df.merge(
    df_data,
    how="left",
    left_on=["NAME", "set_code"],
    right_on=["name", "setCode"],
    indicator=True,
)

nicht_in_daten = df[df["_merge"] == "left_only"]
print(nicht_in_daten["NAME"])
print(f"nicht in den Neuen Date: {len(nicht_in_daten)}")
df = df[df["_merge"] == "both"]
df = df.drop(columns=["_merge"])


sets_merge = df.merge(
    df_sets, how="left", left_on="set_code", right_on="code", indicator=True
)

nicht_im_set = sets_merge[sets_merge["_merge"] == "left_only"]
print(len(nicht_im_set))
df = sets_merge[sets_merge["_merge"] == "both"]
df = df.drop(columns=["_merge"])

assert isinstance(df, pd.DataFrame)
df = df[df["type"].isin(GENUTZTE_TYPEN)]
assert isinstance(df, pd.DataFrame)

df.to_csv("big_merge.csv")

df_filtered = df.drop_duplicates(subset=["NAME"])  # .dropna(subset=["CMC"])# neuer name


# %% get some infos

print(df_filtered.count())
print(df_filtered.head())
print(df_filtered.columns.tolist())
print(df_filtered.describe())

print(df_sets.columns.tolist())
# %% compare DataSets


print(nicht_im_set.columns.tolist())
assert isinstance(nicht_im_set, pd.DataFrame)
print(nicht_im_set["set_name"].drop_duplicates())
print(len(nicht_im_set))
print(f"len: {len(df_sets)}, len unique: {df_sets['code'].nunique()}")

# %% get some infos

print(
    df.loc[
        df["manaValue"].isna() & (df["set_name"] == "Teenage Mutant Ninja Turtles"),
        "NAME",
    ]
)
agg = df.groupby(by=["set_name"]).agg(
    mean_cmc=("manaValue", "mean"),
    count=("NAME", "count"),
    cmc_count=("manaValue", "count"),
    release_date=("releaseDate", "min"),
)

agg = agg[agg["mean_cmc"] != 0]

assert isinstance(agg, pd.DataFrame)
agg = agg.sort_values("release_date", ascending=True)
print(agg["release_date"])
agg.info()
agg.describe()
agg = agg[agg["mean_cmc"] < 4.5]
agg = agg[agg["mean_cmc"] > 0.5]
agg = agg[agg["count"] > 10]
print(agg)
print(agg[["count", "cmc_count"]])

fig, ax = plt.subplots()
ax.set_title("Durschnitliche CMC pro Set")

window = 10

assert isinstance(agg, pd.DataFrame)
agg["rolling_mean"] = agg["mean_cmc"].rolling(window=window).mean()


x = np.arange(len(agg))

ax.plot(x, agg["mean_cmc"], alpha=0.3, label="Mean CMC")
ax.plot(x, agg["rolling_mean"], linewidth=2, label="Rolling Mean")

ax.set_xticks(x[::12])
ax.set_xticklabels(
    agg["release_date"].dt.strftime("%m/%Y").iloc[::12], rotation=45, ha="right"
)
ax.tick_params(axis="x", labelrotation=45)

ax.set_xlabel("Release Date")
ax.set_ylabel("Average CMC")

plt.tight_layout()
ax.legend()
plt.show()

# %% get information aubout artist

print(df_filtered.columns.tolist())
print(df_filtered["artist"])
print(df_filtered["artist"].nunique())


# %% neuronales netz
