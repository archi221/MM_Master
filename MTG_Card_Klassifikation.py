# %% read Data from parquet
# pyright: reportCallIssue=false
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import keras
from keras import layers


local_path = Path.home()
dataPath = local_path.as_posix() + "/MM_Data/"

df_sets = pd.read_csv(
    dataPath + "sets.csv",
    usecols=[
        "code",
        "name",
        "releaseDate",
        "type",
    ],
)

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

df = pd.read_parquet("mtg_metadata.parquet")
df_filtered = df.drop_duplicates(subset=["NAME"])

print(df.columns.tolist())
print(df_data.columns.tolist())
print(df_sets.columns.tolist())
print(df.info())
print(df.dtypes)

# %% get some infos

print(df_filtered.count())
print(df_filtered.head())
print(df_filtered.columns.tolist())
print(df_filtered.describe())

print(df_sets.columns.tolist())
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
artists = df["artist"].drop_duplicates()

agg = df.groupby(by=["artist"]).agg(
    count=("NAME", "count"),
    cmc_count=("manaValue", "count"),
)
agg = agg.sort_values("count", ascending=True)
agg = agg[agg["count"] > 300]
print(agg["release_date"])
agg.info()
agg.describe()
artists = artists.to_list()
print(len(agg[agg["count"] > 300]))
print(agg.head())


# %% Testen wie groß die bilder sind
from pathlib import Path
from datasets import load_from_disk

ds_check = load_from_disk(dataPath + "mtg_cards")
print(ds_check)

row = ds_check[0]

# Karte direkt im Notebook anzeigen:
from PIL.PngImagePlugin import PngImageFile

img: PngImageFile = row["image"]  # pyright: ignore[reportAssignmentType]

# pyright: reportAttributeAccessIssue=false
img.show()

img.size
print("Größe (Breite, Höhe):", img.size)
print("Modus:", img.mode)
img_in_MB = len(img.tobytes()) / 1000000
print("Größe im RAM (MB):", img_in_MB)
print("batchsize für 8 GB Ram Nutzung", 8 * 1000 / img_in_MB)

# %% neuronales netz
print(len(df))

inputs = keras.Input(shape=(500, 700, 3))
x = layers.Conv2D(256, 3, activation="relu")(inputs)
x = layers.Conv2D(128, 3, activation="relu")(x)
residual = x = layers.MaxPooling2D(3)(x)

x = layers.Conv2D(256, 3, padding="same")(x)
x = layers.Activation("relu")(x)
x = layers.Conv2D(128, 3, padding="same")(x)
x = layers.Activation("relu")(x)
x = x + residual

x = layers.Conv2D(256, 3, activation="relu")(x)
x = layers.GlobalAveragePooling2D()(x)
outputs = layers.Dense(1574, activation="softmax")(x)

model = keras.Model(inputs, outputs, name="mini_resnet")
keras.utils.plot_model(model, "mini_resnet.png")
# model.fit(, epochs=10, batch_size=5000)
model.save("model.keras")
