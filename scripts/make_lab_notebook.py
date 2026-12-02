"""Builds notebooks/lab.ipynb (figures and tables for the live container-network test). Rebuild:

    .venv/bin/python scripts/make_lab_notebook.py
    .venv/bin/jupyter nbconvert --to notebook --execute --inplace notebooks/lab.ipynb

Reads experiments/lab_results.json, experiments/results_B_portable.json and lab/flows.parquet.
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
# Live container-network test: 2015-era vs modern attacks

Does the UNSW-NB15-trained detector transfer to traffic from a *different* network it has never
seen, and does it still catch attacks invented long after 2015? We built a small isolated Docker
lab (`lab/`), generated benign traffic plus seven attack scenarios with exact ground-truth labels,
extracted UNSW-style flows from the pcaps (the **portable** feature subset, `lab/extract_flows.py`),
and scored them with the portable model (`experiments/portable_model.pkl`).

**Two deployment modes.**
- **as_is:** the model exactly as trained on UNSW-NB15 — same encoding, autoencoder and thresholds. Raw transfer.
- **calibrated:** keep the supervised XGBoost, but re-fit the autoencoder and all thresholds on the lab's own normal baseline. A realistic on-site deployment.

**The thesis under test.** Modern attacks are, by construction, unseen by a 2015 model. The OR rule
gives the autoencoder its own vote on top of XGBoost; the question is whether that catches novel
attacks XGBoost alone misses. The absolute numbers from a few-container lab mean little — the
**2015-vs-modern contrast** is the result.
""")

code("""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
EXP, FIG = ROOT / "experiments", ROOT / "figures"
LAB = json.loads((EXP / "lab_results.json").read_text())
PORT = json.loads((EXP / "results_B_portable.json").read_text())
flows = pd.read_parquet(ROOT / "lab" / "flows.parquet")

plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#e5e5e5", "grid.linewidth": 0.6, "axes.axisbelow": True,
                     "font.size": 10, "axes.titlesize": 11, "axes.edgecolor": "#999999"})
C = {"xgb": "#4C72B0", "ae": "#DD8452", "or": "#55A868", "xgb_ae": "#8172B3", "both": "#937860"}
ERA = {"era2015": "2015-era", "modern": "modern"}
SCEN_ORDER = ["nmap_scan", "syn_flood", "ssh_bruteforce", "slowloris",
              "c2_beacon", "dns_tunnel", "cred_stuffing"]


def savefig(fig, name):
    FIG.mkdir(exist_ok=True)
    fig.savefig(FIG / name, dpi=150, bbox_inches="tight")
    print("wrote", FIG / name)
""")

md("## Flow counts per scenario\nHow much traffic each scenario produced (context for the recall numbers).")

code("""
counts = LAB["flow_counts"]
n = LAB["n_flows"]
print(f"total {n['total']:,} flows  |  normal {n['normal']:,}  |  attack {n['attack']:,}  "
      f"|  normal baseline {n['baseline_normal']:,}")
order = [s for s in SCEN_ORDER if s in counts] + [s for s in counts if s not in SCEN_ORDER]
fig, ax = plt.subplots(figsize=(9, 3.4))
bars = ax.bar(range(len(order)), [counts[s] for s in order],
              color=["#BBBBBB" if s == "Normal" else (C["xgb"] if flows.loc[flows.scenario == s, "era"].iloc[0] == "era2015" else C["or"]) for s in order])
ax.set_xticks(range(len(order))); ax.set_xticklabels(order, rotation=35, ha="right")
ax.set_ylabel("flows"); ax.set_title("Flows per scenario (blue 2015-era, green modern, grey normal)")
for b, s in zip(bars, order):
    ax.text(b.get_x() + b.get_width() / 2, b.get_height(), f"{counts[s]:,}", ha="center", va="bottom", fontsize=8)
savefig(fig, "lab_flow_counts.png"); plt.show()
""")

md("""
## Headline: recall per scenario — XGBoost alone vs the OR rule

Recall at a **5% lab false-alarm budget**, both deployment modes.

**Read the `as_is` panel with care.** Its recall looks perfect, but the UNSW thresholds do not hold on
a different network: they flag most lab normal traffic (the realised false-alarm rate is printed under
the panel title). High recall at a 58–100% false-alarm rate is worthless — this panel is the negative
result that motivates calibration, not a success. The **calibrated** panel is the one to read for
detection quality, because there the false-alarm rate is actually near 5%.
""")

code("""
def recall(mode, budget, scen, model):
    blk = LAB["modes"][mode][budget]
    key = f"scenario:{scen}"
    return blk[key][model] if key in blk and blk[key][model] is not None else np.nan

scens = [s for s in SCEN_ORDER if f"scenario:{s}" in LAB["modes"]["as_is"]["5pct"]]
fig, axes = plt.subplots(1, 2, figsize=(15, 4.6), sharey=True)
for ax, mode in zip(axes, ["as_is", "calibrated"]):
    x = np.arange(len(scens)); w = 0.38
    ax.bar(x - w/2, [recall(mode, "5pct", s, "xgb") for s in scens], w, color=C["xgb"], label="XGBoost alone")
    ax.bar(x + w/2, [recall(mode, "5pct", s, "or@0.5") for s in scens], w, color=C["or"], label="OR rule (share 0.5)")
    n_2015 = sum(1 for s in scens if flows.loc[flows.scenario == s, "era"].iloc[0] == "era2015")
    ax.axvline(n_2015 - 0.5, color="#999999", ls="--", lw=1)
    ax.text(n_2015/2 - 0.5, 1.02, "2015-era", ha="center", fontsize=9, color="#555")
    ax.text((n_2015 + len(scens))/2 - 0.5, 1.02, "modern", ha="center", fontsize=9, color="#555")
    ax.set_xticks(x); ax.set_xticklabels(scens, rotation=35, ha="right")
    fa = LAB["modes"][mode]["5pct"]["_false_alarm"]
    note = (f"realised lab false alarms: XGBoost {fa['xgb']:.0%}, OR rule {fa['or@0.5']:.0%}"
            + ("  — NOT calibrated, recall is meaningless" if mode == "as_is" else "  — near the 5% target"))
    ax.set_title(f"mode: {mode}\\n{note}", fontsize=10)
    ax.set_ylim(0, 1.12)
axes[0].set_ylabel("recall @ 5% false-alarm budget"); axes[0].legend(loc="lower left", framealpha=0.95)
fig.suptitle("Attack recall per scenario — does the autoencoder's vote help?", y=1.06, fontsize=12)
savefig(fig, "lab_recall_by_scenario.png"); plt.show()
""")

md("""
## Era summary and the full model comparison

Recall by era for every model and threshold, both modes. `_false_alarm` is the realised
false-alarm rate on lab normal flows at that budget — for the *as_is* mode this shows how far the
UNSW thresholds land from the target once the network changes.
""")

code("""
rows = []
for mode in ["as_is", "calibrated"]:
    for budget in ["1pct", "5pct"]:
        blk = LAB["modes"][mode][budget]
        fa = blk["_false_alarm"]
        for grp in ["era:era2015", "era:modern", "all_attacks"]:
            r = blk[grp]
            rows.append({"mode": mode, "budget": budget, "group": grp.replace("era:", ""),
                         "xgb": r["xgb"], "ae": r["ae"], "or@0.5": r["or@0.5"], "or@0.7": r["or@0.7"],
                         "or@0.9": r["or@0.9"], "xgb_ae": r["xgb_ae"],
                         "FA_xgb": fa["xgb"], "FA_or@0.5": fa["or@0.5"]})
tab = pd.DataFrame(rows)
display(tab.set_index(["mode", "budget", "group"]).round(3))
""")

md("## Who caught each attack? (alarm source for the OR rule, share 0.5)\nFor every caught attack flow: did XGBoost flag it, the autoencoder, or both? The autoencoder's distinctive contribution is the orange slice — attacks it caught that XGBoost missed.")

code("""
fig, axes = plt.subplots(1, 2, figsize=(15, 4.2), sharey=True)
for ax, mode in zip(axes, ["as_is", "calibrated"]):
    blk = LAB["modes"][mode]["5pct"]
    scens = [s for s in SCEN_ORDER if f"scenario:{s}" in blk]
    xo, ao, bo = [], [], []
    for s in scens:
        src = blk[f"scenario:{s}"]["or@0.5_source"]
        tot = max(src["xgb_only"] + src["ae_only"] + src["both"], 1)
        xo.append(src["xgb_only"]/tot); ao.append(src["ae_only"]/tot); bo.append(src["both"]/tot)
    x = np.arange(len(scens))
    ax.bar(x, xo, color=C["xgb"], label="XGBoost only")
    ax.bar(x, ao, bottom=xo, color=C["ae"], label="autoencoder only")
    ax.bar(x, bo, bottom=np.array(xo)+np.array(ao), color=C["both"], label="both")
    ax.set_xticks(x); ax.set_xticklabels(scens, rotation=35, ha="right")
    ax.set_title(f"mode: {mode}"); ax.set_ylim(0, 1)
axes[0].set_ylabel("share of caught attack flows"); axes[0].legend(loc="lower left", framealpha=0.95)
fig.suptitle("Alarm source per scenario (OR rule, 5% budget)", y=1.03, fontsize=12)
savefig(fig, "lab_alarm_sources.png"); plt.show()
""")

md("""
## The transfer gap: UNSW-NB15 (portable model) vs the lab

The left column is how the portable model scores on the UNSW-NB15 February test set (its own
distribution); the right is the lab. The gap is the cost of moving to a different network and, for
the modern scenarios, to genuinely unseen attack types.
""")

code("""
pk = PORT["known"]
def unsw(model, b): return pk[model][f"val_recall@{b}"]["mean"]
lab_all = {b: LAB["modes"]["calibrated"][b]["all_attacks"] for b in ["1pct", "5pct"]}
comp = pd.DataFrame({
    "UNSW @1%": {"XGBoost": unsw("xgb", "1pct"), "autoencoder": unsw("ae", "1pct"), "OR rule": unsw("xgb|ae@0.5", "1pct")},
    "UNSW @5%": {"XGBoost": unsw("xgb", "5pct"), "autoencoder": unsw("ae", "5pct"), "OR rule": unsw("xgb|ae@0.5", "5pct")},
    "lab @1% (calib)": {"XGBoost": lab_all["1pct"]["xgb"], "autoencoder": lab_all["1pct"]["ae"], "OR rule": lab_all["1pct"]["or@0.5"]},
    "lab @5% (calib)": {"XGBoost": lab_all["5pct"]["xgb"], "autoencoder": lab_all["5pct"]["ae"], "OR rule": lab_all["5pct"]["or@0.5"]},
})
display(comp.round(3))
print("\\nPortable model keeps", PORT["setup"]["n_features"], "encoded features vs full setup B.")
""")

# assemble
nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python",
      "name": "python3"}, "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
out = ROOT / "notebooks" / "lab.ipynb"
out.write_text(json.dumps(nb, indent=1))
print("wrote", out)
