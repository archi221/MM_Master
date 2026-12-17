# %% read Data
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

local_path = Path.home()
dataPath = local_path.as_posix() + "/MM_Data/"

df = pd.read_parquet(dataPath + "mtg_metadata.parquet")
df_sets = pd.read_csv(dataPath + "sets.csv")
df_data = pd.read_csv(dataPath + "cards.csv")
# df = df[df["LEGALITIES"].fillna("").astype(str).str.strip().ne("")]
# df.to_csv("test.csv")
print(df.columns.tolist())
print(df_data.columns.tolist())
print(df_sets.columns.tolist())
df_sets.drop(columns=)

colums_to_drop = [
    "NAME",
    "number",
    "set_code",
    "set_name",
    "tcg",
    "MANA_COST",
    "CMC",
    "TYPE",
    "RARITY",
    "CARD_TEXT",
    "POWER_TOUGHNESS",
    "FIRST_EDITION",
    "NUMBER_OF_EDITIONS",
    "PRICES",
    "LEGALITIES",
    "COLOR_PIE",
]
sets_merge = df.merge(
    df_sets, how="left", left_on="set_code", right_on="code", indicator=True
)
nicht_im_set = sets_merge[sets_merge["_merge"] == "left_only"]
df = sets_merge[sets_merge["_merge"] != "left_only"]
df = df.drop(columns=["code", "tcg", "_merge"])
genutzte_typen = [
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

assert isinstance(df, pd.DataFrame)
df = df[df["type"].isin(genutzte_typen)]
assert isinstance(df, pd.DataFrame)
df_filtered = df.drop_duplicates(subset=["NAME"]).dropna(subset=["CMC"])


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
        df["CMC"].isna() & (df["set_name"] == "Teenage Mutant Ninja Turtles"), "NAME"
    ]
)
agg = df.groupby(by=["set_name"]).agg(
    mean_cmc=("CMC", "mean"),
    count=("NAME", "count"),
    cmc_count=("CMC", "count"),
    release_date=("releaseDate", "min"),
)

agg = agg[agg["mean_cmc"] != 0]

assert isinstance(agg, pd.DataFrame)
agg = agg.sort_values("release_date", ascending=True)
agg.info()
agg.describe()
agg = agg[agg["mean_cmc"] < 4.5]
agg = agg[agg["count"] > 10]
print(agg)
print(agg[["count", "cmc_count"]])
fig, ax = plt.subplots()
ax.plot(np.arange(len(agg)), agg["mean_cmc"])

plt.show()

# %% get some infos
