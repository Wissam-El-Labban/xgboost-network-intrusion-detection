"""Builds notebooks/eda.ipynb (exploratory data analysis). Rebuild after editing the cells below:

    .venv/bin/python scripts/make_eda_notebook.py
    .venv/bin/jupyter nbconvert --to notebook --execute --inplace notebooks/eda.ipynb
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
cells = []


def md(s):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip()})


def code(s):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip()})


md("""
# Exploratory data analysis: UNSW-NB15

Reads the raw data directly (no preprocessing from `src/common.py` except label cleaning) and saves figures to `figures/eda_*.png`.

- **Official split** (`data/raw/`): the standard 175,341-row training and 82,332-row test files. The mirror swaps them, so `test.parquet` is the official training set.
- **Full dataset** (`data/full/`): ~2.5M flows with capture timestamps, used for the time-based split (setup B).
""")

code("""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.stats import ks_2samp

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)
NORMAL, ATTACK, TRAIN, TEST = "#257de0", "#f47230", "#257de0", "#00b894"   # validated palette slots
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#e5e5e5", "grid.linewidth": 0.6, "axes.axisbelow": True,
                     "font.size": 10, "axes.titlesize": 11, "axes.edgecolor": "#999999"})
def save(fig, name):
    fig.savefig(FIG / name, dpi=150, bbox_inches="tight")
    print("saved figures/" + name)

train = pd.read_parquet(ROOT / "data/raw/test.parquet")    # official training set (mirror swaps files)
test = pd.read_parquet(ROOT / "data/raw/train.parquet")    # official test set
for d in (train, test):
    d["attack_cat"] = d["attack_cat"].astype(str)
print("official train", train.shape, "test", test.shape)
""")

md("## 1. Class distribution, official split")
code("""
train_dedup = train.drop_duplicates()
classes = train["attack_cat"].value_counts().index
dist = pd.DataFrame({"train (raw)": train["attack_cat"].value_counts(),
                     "train (deduplicated)": train_dedup["attack_cat"].value_counts(),
                     "test": test["attack_cat"].value_counts()}).loc[classes]
share = (dist / dist.sum() * 100).round(2).add_suffix(" %")
display(pd.concat([dist, share], axis=1))

fig, ax = plt.subplots(figsize=(9, 4.5))
y = np.arange(len(classes))
for i, (col, c) in enumerate([("train (deduplicated)", TRAIN), ("test", TEST)]):
    ax.barh(y + (i - 0.5) * 0.4, share[col + " %"], 0.38, color=c, label=col)
ax.set_yticks(y, classes)
ax.invert_yaxis()
ax.set(xlabel="Share of rows (%)", title="Official split: class mix differs between training and test")
ax.legend(frameon=False)
ax.grid(axis="y", visible=False)
save(fig, "eda_class_distribution_official.png")
""")

md("## 2. Duplicates in the official split")
code("""
feats = [c for c in train.columns if c not in ("attack_cat", "label")]
key = lambda d: pd.util.hash_pandas_object(d[feats].astype(str), index=False)
k_train, k_test = key(train), key(test)
in_train = k_test.isin(set(k_train))
dups = pd.DataFrame({
    "train rows": train["attack_cat"].value_counts(),
    "duplicates within train": train.loc[train.duplicated(), "attack_cat"].value_counts(),
    "test rows": test["attack_cat"].value_counts(),
    "duplicates within test": test.loc[test.duplicated(), "attack_cat"].value_counts(),
    "test rows also in train": test.loc[in_train.to_numpy(), "attack_cat"].value_counts(),
}).fillna(0).astype(int).loc[classes]
dups.loc["Total"] = dups.sum()
dups["% of test also in train"] = (dups["test rows also in train"] / dups["test rows"] * 100).round(1)
# rows whose features appear in both files but with a different label
lab_train = pd.Series(train["attack_cat"].to_numpy(), index=k_train.to_numpy())
lab_train = lab_train[~lab_train.index.duplicated()]
conflict = (test.loc[in_train.to_numpy(), "attack_cat"].to_numpy() != lab_train.loc[k_test[in_train].to_numpy()].to_numpy()).sum()
print(f"test rows also in train: {in_train.sum():,} of {len(test):,} ({in_train.mean():.1%}); "
      f"of these, {conflict:,} carry a different attack category in the training file")
dups
""")
code("""
fig, ax = plt.subplots(figsize=(8, 4.5))
d = dups.drop("Total")
ax.barh(d.index, d["% of test also in train"], color=ATTACK)
ax.barh(["Normal"], d.loc[["Normal"], "% of test also in train"], color=NORMAL)
for i, v in enumerate(d["% of test also in train"]):
    ax.text(v + 1, i, f"{v:.0f}%", va="center", fontsize=8)
ax.invert_yaxis()
ax.set(xlim=(0, 100), xlabel="% of official test rows whose features also appear in the training file",
       title="Train/test overlap in the official split (removed in setup A_clean)")
ax.grid(axis="y", visible=False)
save(fig, "eda_duplicates_official.png")
""")

md("""
## 3. Full dataset: two capture sessions

The timestamps show two sessions, about 12 hours each: **2015-01-22 11:49 to 01-23 00:25 UTC** and **2015-02-18 00:23 to 12:21 UTC**.
Setup B trains on the January session and tests on the February session.
""")
code("""
files = sorted((ROOT / "data/full").glob("train-*.parquet"))
cols = ["Stime", "label", "attack_cat", "proto", "service", "state", "sttl", "dttl", "ct_state_ttl",
        "dur", "sbytes", "dbytes", "Sload", "ct_srv_src", "smeansz"]
full = pd.concat([pq.read_table(f, columns=cols).to_pandas() for f in files], ignore_index=True)
full["attack_cat"] = (full["attack_cat"].astype(str).str.strip()
                      .replace({"Backdoors": "Backdoor", "None": "Normal", "nan": "Normal", "": "Normal"}))
t = pd.to_datetime(full.pop("Stime"), unit="s", utc=True)
full["session"] = np.where(t.dt.month == 1, "January (train)", "February (test)")
for s, g in t.groupby(full["session"]):
    print(f"{s:18s} {g.min()} -> {g.max()}  ({len(g):,} flows)")
by_session = pd.crosstab(full["attack_cat"], full["session"])[["January (train)", "February (test)"]]
by_session = by_session.loc[by_session.sum(1).sort_values(ascending=False).index]
by_session.loc["Total"] = by_session.sum()
for col in ["January (train)", "February (test)"]:
    print(f"attack share, {col}: {1 - by_session.loc['Normal', col] / by_session.loc['Total', col]:.1%}")
by_session
""")
code("""
fig, ax = plt.subplots(figsize=(9, 4.5))
att = by_session.drop(["Total", "Normal"])[["January (train)", "February (test)"]]
y = np.arange(len(att))
for i, (col, c) in enumerate([("January (train)", TRAIN), ("February (test)", TEST)]):
    ax.barh(y + (i - 0.5) * 0.4, att[col], 0.38, color=c, label=col)
ax.set_xscale("log")
ax.set_yticks(y, att.index)
ax.invert_yaxis()
ax.set(xlabel="Attack flows (log scale)", title="Attack flows per family in each capture session (before deduplication)")
ax.legend(frameon=False)
ax.grid(axis="y", visible=False)
save(fig, "eda_sessions_full.png")
""")

md("## 4. Feature distributions: normal vs attack (official training set, deduplicated)")
code("""
FEATS = ["sbytes", "dbytes", "dur", "sload", "ct_dst_sport_ltm"]
fig, axes = plt.subplots(1, len(FEATS), figsize=(16, 3.2))
for ax, f in zip(axes, FEATS):
    v = np.log1p(train_dedup[f].clip(lower=0))
    bins = np.linspace(v.min(), v.max(), 40)
    for lab, c, name in [(0, NORMAL, "normal"), (1, ATTACK, "attack")]:
        ax.hist(v[train_dedup["label"] == lab], bins=bins, density=True, histtype="step", lw=2, color=c, label=name)
    ax.set(title=f, xlabel="log(1 + value)")
    ax.set_yticks([])
axes[0].legend(frameon=False)
fig.suptitle("Feature distributions, normal vs attack (official training set)", y=1.03)
save(fig, "eda_feature_distributions.png")
""")

md("""
## 5. The TTL shortcut

Time-to-live values reflect the lab's network layout, not attack behaviour. In UNSW-NB15 a few `sttl` values almost perfectly separate the classes, which is why setup B_nottl drops `sttl`, `dttl` and `ct_state_ttl`.
""")
code("""
ttl = pd.crosstab(full["sttl"], full["label"]).rename(columns={0: "normal", 1: "attack"})
ttl["attack share %"] = (ttl["attack"] / ttl.sum(1) * 100).round(1)
ttl["share of all flows %"] = (ttl[["normal", "attack"]].sum(1) / len(full) * 100).round(2)
ttl.sort_values("share of all flows %", ascending=False).head(10)
""")

md("## 6. Categorical features: cardinality and the top-k grouping")
code("""
rows = []
for c in ["proto", "service", "state"]:
    vc = full[c].astype(str).str.strip().value_counts()
    vt = train[c].astype(str).value_counts()
    rows.append({"feature": c, "distinct values (full)": len(vc), "distinct values (official train)": len(vt),
                 "rows covered by top 10 (official train) %": round(vt.iloc[:10].sum() / vt.sum() * 100, 2),
                 "rows covered by top 15 (full) %": round(vc.iloc[:15].sum() / vc.sum() * 100, 2)})
pd.DataFrame(rows)
""")

md("""
## 7. Normal traffic shifts between training and test

Thresholds chosen on normal training traffic only hold on the test set if normal traffic looks the same in both.
The Kolmogorov-Smirnov statistic (0 = identical distributions, 1 = no overlap) compares normal flows in training vs test.
""")
code("""
def ks_table(a, b, feats):
    return pd.Series({f: ks_2samp(a[f], b[f]).statistic for f in feats}).round(3)
F_off = ["dur", "sbytes", "dbytes", "sload", "dload", "smean", "dmean", "ct_src_dport_ltm", "ct_dst_sport_ltm"]
F_full = ["dur", "sbytes", "dbytes", "Sload", "smeansz", "ct_srv_src", "sttl"]
nj = full[(full["label"] == 0) & (full["session"] == "January (train)")].sample(200_000, random_state=0)
nf = full[(full["label"] == 0) & (full["session"] == "February (test)")].sample(200_000, random_state=0)
display(pd.DataFrame({"official split: normal train vs normal test":
                      ks_table(train_dedup[train_dedup.label == 0], test[test.label == 0], F_off)}))
display(pd.DataFrame({"setup B: normal January vs normal February": ks_table(nj, nf, F_full)}))

fig, axes = plt.subplots(1, 3, figsize=(13, 3.2))
for ax, f in zip(axes, ["sbytes", "dur", "Sload"]):
    a, b = np.log1p(nj[f].clip(lower=0)), np.log1p(nf[f].clip(lower=0))
    bins = np.linspace(min(a.min(), b.min()), max(a.max(), b.max()), 40)
    ax.hist(a, bins=bins, density=True, histtype="step", lw=2, color=TRAIN, label="January (train)")
    ax.hist(b, bins=bins, density=True, histtype="step", lw=2, color=TEST, label="February (test)")
    ax.set(title=f"{f}, normal flows only", xlabel="log(1 + value)")
    ax.set_yticks([])
axes[0].legend(frameon=False)
fig.suptitle("Setup B: normal traffic differs between the two capture sessions", y=1.03)
save(fig, "eda_normal_shift_B.png")
""")

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
for c in nb["cells"]:
    c["source"] = [line + "\n" for line in c["source"].split("\n")]
    c["source"][-1] = c["source"][-1].rstrip("\n")
out = ROOT / "notebooks" / "eda.ipynb"
out.write_text(json.dumps(nb, indent=1))
print("wrote", out)
