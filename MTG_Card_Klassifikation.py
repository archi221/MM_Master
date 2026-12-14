# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: hydrogen
#       format_version: '1.3'
#       jupytext_version: 1.19.6
#   kernelspec:
#     display_name: .venv (3.14.10)
#     language: python
#     name: python3
# ---

# %% [markdown]
# # MTG-Kartendataset – Download & Vorbereitung
#
# Einmaliges Herunterladen von [`acidtib/tcg-mtg-cards`](https://huggingface.co/datasets/acidtib/tcg-mtg-cards):
#
# - **310.175 Kartenbilder** (PNG, 500×700 px) + Metadaten (Name, Edition, Nummer, …)
# - **~164 GB** Download → am Ende liegt **eine** Kopie unter `ZIEL` (unten einstellbar)
# - **Speicherformat:** Hugging Face/Arrow (`save_to_disk`) – framework-neutral, später mit Keras **und** PyTorch nutzbar
# - **Dauer:** je nach Anschluss mehrere Stunden · **Platz:** im Peak ~330 GB (Download-Caches, werden am Ende aufgeräumt)
#
# > **Reihenfolge einhalten.** Wenn der Kernel abstürzt oder der Download abbricht: betroffene Zelle einfach erneut ausführen – bereits geladene Dateien bleiben im Cache, nichts wird doppelt heruntergeladen.
#

# %% [markdown]
# ## 0) Voraussetzungen
#
# In dieser Projekt-Venv (Python 3.14) sind `datasets` 5.2.0 und `hf_xet` (beschleunigter Downloader) bereits installiert – **Pillow fehlt noch** und wird von der nächsten Zelle ergänzt. Auf einem **anderen Rechner** findet die nächste Zelle die Terminal-Befehle zum Anlegen/Aktivieren der Venv und installiert alles aus `requirements.txt` in den laufenden Kernel.
#
# %%
# ── Venv anlegen & aktivieren (einmalig) – TERMINAL-Befehle zum Rauskopieren ──
#   python3 -m venv .venv
#   source .venv/bin/activate
#   → Kernel in Jupyter/VS Code danach auf '.venv' umstellen
#
# ── Pakete installieren: requirements.txt in den laufenden Kernel ──
# (in der Projekt-Venv fehlt bislang nur Pillow – die Zelle ergänzt es)
%pip install -q -r requirements.txt

# %% [markdown]
# ## 1) Einstellungen & freien Platz prüfen

# %%
import shutil
from pathlib import Path
from datasets import load_dataset
import json
import pandas as pd

ZIEL = Path.home() / "MM_Data" / "mtg_cards"
ZIEL.parent.mkdir(parents=True, exist_ok=True)
print(f"Speichere auf Zielordner: {ZIEL}")

# Kann mehrere Stunden dauern. (164GB)
ds = load_dataset("acidtib/tcg-mtg-cards", split="train", verification_mode="no_checks")
# text-Spalte (JSON) in echte Spalten – dekodiert KEINE Bilder, ~1 Minute
meta = [json.loads(t) for t in ds["text"]]
df_meta = pd.DataFrame(meta)
for key in ("id", "name", "set_code", "set_name", "number"):
    ds = ds.add_column(key, [m[key] for m in meta])
# Ich habe ein data dict mit bildern und metadaten

df_karten = pd.read_csv("mtg_cards_unique.csv")  # liegt neben dem Notebook

df_meta = df_meta.rename(columns={"name": "NAME"}).merge(
    df_karten, how="left", on="NAME"
)

df_meta["bild_id"] = range(len(df_meta))
df_meta.to_parquet("mtg_metadata.parquet")

ds = ds.add_column("bild_id", list(range(len(ds))))
ds.save_to_disk(ZIEL)

# 1) Hub-Cache (Parquet-Quelle) löschen. Das Dataset liegt bereits vollständig
#    im Arrow-Cache – ein erneutes load_dataset würde NICHT neu herunterladen.
shutil.rmtree(
    Path.home() / ".cache/huggingface/hub/datasets--acidtib--tcg-mtg-cards",
    ignore_errors=True,
)
# Arrow-Cache aufräumen → am Ende existiert genau EINE Kopie: ZIEL
cache_dir = Path.home() / ".cache/huggingface/datasets"
for p in cache_dir.glob("*tcg*mtg*"):
    print("lösche Cache:", p)
    shutil.rmtree(p, ignore_errors=True)

df_meta.head()

# %% [markdown]
# %%
# %%
# %% [markdown]
# ## 6) Kontrolle (Test)
#
# Lädt das gespeicherte Dataset frisch von der Platte und zeigt eine Beispielkarte.
#

# %%
from pathlib import Path
from datasets import load_from_disk

ds_check = load_from_disk(ZIEL)
print(ds_check)

row = ds_check[0]
print("Name :", row["name"])
print("Set  :", row["set_code"], "–", row["set_name"])
print("Nr.  :", row["number"])
print("Bild :", row["image"].size, row["image"].mode)
print("label:", row["label"], "← nur eine ID, keine Klassenzuordnung")

# Karte direkt im Notebook anzeigen:
row["image"]

# %% [markdown]
# ## 7) Analysen – nur Metadaten, keine Bilder
#
# Lädt nach dem Download **ausschließlich die Metadaten-Spalten** von der Platte – kein Bild wird dekodiert, das dauert Sekunden statt Stunden. Danach ganz normales pandas: filtern, zählen, plotten.
#
# ▶ Voraussetzung: `ZIEL` aus Zelle 1 ist gesetzt (Kernel neu gestartet → Zelle 1 zuerst ausführen).
#

# %%
import pandas as pd
import matplotlib.pyplot as plt
from datasets import load_from_disk

# 'image'/'text' fliegen VOR to_pandas() raus → kein Bild wird dekodiert
meta = load_from_disk(ZIEL).remove_columns(["image", "text"]).to_pandas()

mit_kat = meta["NAME"].notna()
print("Zeilen (Kartenbilder):", f"{len(meta):,}")
print("mit CSV-Kategorien   :", f"{mit_kat.sum():,}", f"({mit_kat.mean():.1%})")
meta.head()

# %%
# Wie oft ist welcher CMC (Manawert) vertreten?  (NaN = kein CSV-Match)
print(meta["CMC"].value_counts(dropna=False).sort_index().to_string())

ax = (
    meta.loc[meta["CMC"] <= 15, "CMC"]
    .value_counts()
    .sort_index()
    .plot.bar(figsize=(9, 3))
)
ax.set(title="Bilder pro CMC", xlabel="CMC (Manawert)", ylabel="Anzahl Bilder")
# %%
# Karten pro Farbe – mehrfarbige Karten ('BRU', 'UW', …) zählen in JEDE ihrer Farben
farben = {"W": "Weiß", "U": "Blau", "B": "Schwarz", "R": "Rot", "G": "Grün"}
cp = meta["COLOR_PIE"].dropna()
pro_farbe = pd.Series({farben[k]: cp.str.contains(k).sum() for k in farben})
print(pro_farbe.sort_values(ascending=False).to_string())

cp2 = cp[cp != "Colorless"]
farblos = int(cp.eq("Colorless").sum())
print()
print("Monofarbig :", f"{cp2.str.len().eq(1).sum():,}")
print("Mehrfarbig :", f"{cp2.str.len().gt(1).sum():,}")
print("Farblos    :", f"{farblos:,}")

ax = pro_farbe.plot.bar(figsize=(7, 3), color="tab:orange")
ax.set(title="Bilder pro Farbe", ylabel="Anzahl Bilder")
# %%
# Kartentyp = letztes Wort vor dem '—' (aus 'Legendary Creature — …' wird 'Creature')
typ = meta["TYPE"].str.split(" — ").str[0].str.split().str[-1]
print(typ.value_counts(dropna=False).head(12).to_string())
print()
print(meta["RARITY"].value_counts(dropna=False).to_string())

fig, axen = plt.subplots(1, 2, figsize=(12, 3.5))
typ.value_counts().head(8).plot.bar(ax=axen[0], title="Bilder pro Kartentyp")
meta["RARITY"].value_counts().plot.bar(ax=axen[1], title="Bilder pro Seltenheit")
# %%
# Bilder pro Edition (Set) und meistgedruckte Karten
print("Anzahl Editionen (Sets):", meta["set_code"].nunique())
print()
print("Top-15 Editionen:")
print(meta["set_name"].value_counts().head(15).to_string())
print()
print("Meistgedruckte Karten:")
print(meta["name"].value_counts().head(12).to_string())

# Stimmt die Editionsanzahl der CSV mit den echten Bildern überein?
v = (
    meta.dropna(subset=["NAME"])
    .groupby("name")
    .agg(bilder=("name", "size"), csv=("NUMBER_OF_EDITIONS", "first"))
)
print()
print(
    "Korrelation CSV-Editionsanzahl ↔ Bilder im Dataset:",
    round(v["csv"].corr(v["bilder"]), 3),
)

ax = meta["set_name"].value_counts().head(15).sort_values().plot.barh(figsize=(7, 4))
ax.set(title="Top-15 Editionen nach Bildanzahl", xlabel="Anzahl Bilder")
# %%
# Bilder nach Erst-Erscheinungsjahr der Karte (FIRST_EDITION aus der CSV)
jahr = pd.to_datetime(meta["FIRST_EDITION"], errors="coerce").dt.year
print(jahr.value_counts().sort_index().to_string())

ax = jahr.value_counts().sort_index().plot.bar(figsize=(12, 3))
ax.set(title="Bilder nach Erst-Erscheinungsjahr", xlabel="Jahr", ylabel="Anzahl Bilder")
# %%
# Stärke/Widerstand der Kreaturen ('1/2'; '*', '{X}' … → NaN und fallen raus)
pt = (
    meta["POWER_TOUGHNESS"].dropna().str.split("/", expand=True).reindex(columns=[0, 1])
)
staerke = pd.to_numeric(pt[0], errors="coerce")
widerstand = pd.to_numeric(pt[1], errors="coerce")
print("Kreaturen mit Werten :", f"{staerke.notna().sum():,}", "von", f"{len(pt):,}")
print(
    "Ø Stärke / Widerstand:", round(staerke.mean(), 2), "/", round(widerstand.mean(), 2)
)
print()
print(staerke.value_counts().sort_index().head(16).to_string())

ax = staerke.value_counts().sort_index().head(12).plot.bar(figsize=(8, 3))
ax.set(
    title="Verteilung der Stärke (Kreaturen)", xlabel="Stärke", ylabel="Anzahl Bilder"
);
