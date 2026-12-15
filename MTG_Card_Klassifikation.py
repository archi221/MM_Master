# %% read Data
import pandas as pd


df = pd.read_parquet("mtg_metadata.parquet")
df = df[df["LEGALITIES"].fillna("").astype(str).str.strip().ne("")]
assert isinstance(df, pd.DataFrame)
df_filtered = df.drop_duplicates(subset=["NAME"]).dropna(subset=["CMC"])

# %% get some infos

print(df_filtered.count())
print(df_filtered.head())
print(df_filtered.columns.tolist())
print(df_filtered.describe())

# %% get some infos

agg = df.groupby(by=["set_name"])["CMC"].agg(["mean", "count"])
print(agg)
