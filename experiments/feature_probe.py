"""Is the modern-attack miss a feature problem or a label problem?

The transfer test (experiments/lab_score.py) showed the detector catches 2015-era attacks but
misses the modern ones (C2 beacon, DNS tunnel, credential stuffing). Crucially the *autoencoder* --
which flags anything unlike normal, without ever training on attacks -- missed them too. That points
at the feature representation: in portable flow space these attacks look like normal HTTPS/DNS traffic.

This is a lab-internal diagnostic (the enriched features do not exist in UNSW-NB15, so this cannot use
the train-on-UNSW pipeline). It asks: given richer features extracted from the *same* pcaps, do the
modern attacks become separable from lab-normal? Two honest framings, both vs the normal baseline:

  (B) Separability -- per feature, the univariate ROC-AUC of attack vs normal. Leakage-free: no model
      is trained, we only ask whether each feature is distributed differently. We report the best
      single PORTABLE feature vs the best single ENRICHED feature per scenario.
  (A) Autoencoder -- train the AE on normal-baseline flows (no attack labels) in portable space and in
      portable+enriched space; recall at a 5% false-alarm budget per scenario. If enriched space lets
      the AE reconstruct normal but not the attacks, recall rises -- the thesis, with better features.

Usage:  python experiments/feature_probe.py
Output: experiments/feature_probe_results.json, figures/feature_probe_*.png
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from common import PORTABLE, ROOT, ae_outputs, threshold, train_ae  # noqa: E402

PORT_NUM = [c for c in PORTABLE if c != "is_sm_ips_ports"]  # numeric portable features
ENRICHED = ["grp_gap_cv", "grp_conn_count", "grp_gap_mean", "grp_sbytes_cv",
            "dns_qname_entropy", "dns_qname_len", "dns_qcount", "src_sz_cv"]
SCENARIOS = ["c2_beacon", "dns_tunnel", "cred_stuffing", "nmap_scan", "slowloris"]  # modern + 2015 controls
FIG = ROOT / "figures"
C = {"portable": "#4C72B0", "enriched": "#55A868", "attack": "#DD8452", "normal": "#BBBBBB"}


def best_auc(df, scen, feats):
    """Best single-feature |AUC-0.5|-maximising ROC-AUC of this scenario's attacks vs normal baseline."""
    a = df[(df.scenario == scen) & (df.label == 1)]
    n = df[(df.label == 0) & df.is_baseline]
    y = np.r_[np.ones(len(a)), np.zeros(len(n))]
    out = {}
    for c in feats:
        x = np.r_[a[c].to_numpy(), n[c].to_numpy()]
        if np.allclose(x, x[0]):
            out[c] = 0.5
            continue
        auc = roc_auc_score(y, x)
        out[c] = round(max(auc, 1 - auc), 4)   # a feature separates whichever way it points
    bf = max(out, key=out.get)
    return bf, out[bf], out


def ae_recall(df, feats, seed=0):
    """Train the AE on half the normal baseline (feats), threshold on the other half, recall per scenario."""
    norm = df[(df.label == 0) & df.is_baseline]
    scaler = StandardScaler().fit(norm[feats])
    X_all = scaler.transform(df[feats]).astype("float32")
    bi = np.where((df["label"].to_numpy() == 0) & df["is_baseline"].to_numpy())[0]
    rng = np.random.default_rng(seed)
    rng.shuffle(bi)
    fit, cal = bi[:len(bi) // 2], bi[len(bi) // 2:]
    ae = train_ae(X_all[fit], seed, epochs=60, batch=128)
    s_all, _ = ae_outputs(ae, X_all)
    out = {}
    for b in (0.01, 0.05):
        t = threshold(s_all[cal], b)
        tag = f"{int(b*100)}pct"
        for scen in SCENARIOS:
            m = (df["scenario"].to_numpy() == scen) & (df["label"].to_numpy() == 1)
            out.setdefault(scen, {})[tag] = round(float((s_all[m] > t).mean()), 4)
        out.setdefault("_false_alarm", {})[tag] = round(float((s_all[df["is_baseline"].to_numpy()] > t).mean()), 4)
    return out


def main():
    df = pd.read_parquet(ROOT / "lab" / "flows_enriched.parquet")
    print(f"{len(df)} flows, {df.shape[1]} cols")

    # ---- (B) univariate separability
    sep = {}
    for scen in SCENARIOS:
        bp, ap_, allp = best_auc(df, scen, PORT_NUM)
        be, ae_, alle = best_auc(df, scen, ENRICHED)
        sep[scen] = {"best_portable": {"feature": bp, "auc": ap_},
                     "best_enriched": {"feature": be, "auc": ae_},
                     "enriched_per_feature": alle}
        print(f"{scen:16s} best portable {bp} {ap_:.3f}  ->  best enriched {be} {ae_:.3f}")

    # ---- (A) autoencoder, portable vs enriched feature space (mean over 3 seeds)
    ae_res = {}
    for name, feats in [("portable", PORT_NUM), ("enriched", PORT_NUM + ENRICHED)]:
        seeds = [ae_recall(df, feats, s) for s in (0, 1, 2)]
        agg = {}
        for scen in SCENARIOS + ["_false_alarm"]:
            agg[scen] = {tag: round(float(np.mean([s[scen][tag] for s in seeds])), 4) for tag in ("1pct", "5pct")}
        ae_res[name] = agg
        print(f"AE {name:9s} recall@5%: " + ", ".join(f"{s} {ae_res[name][s]['5pct']}" for s in SCENARIOS))

    results = {"separability": sep, "autoencoder": ae_res,
               "portable_features": PORT_NUM, "enriched_features": ENRICHED,
               "note": "Lab-internal diagnostic; group features are near-constant within a scenario, "
                       "so framing (B) is univariate (no trained model) and (A) is unsupervised."}
    (ROOT / "experiments" / "feature_probe_results.json").write_text(json.dumps(results, indent=2))
    print("wrote experiments/feature_probe_results.json")

    make_figures(df, sep, ae_res)


def make_figures(df, sep, ae_res):
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                         "grid.color": "#e5e5e5", "grid.linewidth": 0.6, "axes.axisbelow": True,
                         "font.size": 10, "axes.titlesize": 11, "axes.edgecolor": "#999999"})
    FIG.mkdir(exist_ok=True)

    # 1. distributions of the two principled signals
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    norm = df[(df.label == 0) & df.is_baseline]
    c2 = df[(df.scenario == "c2_beacon") & (df.label == 1)]
    axes[0].hist(norm["grp_gap_cv"], bins=30, color=C["normal"], label="normal", density=True, alpha=0.8)
    axes[0].hist(c2["grp_gap_cv"], bins=30, color=C["attack"], label="C2 beacon", density=True, alpha=0.8)
    axes[0].set_title("Connection-timing regularity (beacon)"); axes[0].set_xlabel("grp_gap_cv (low = clockwork)")
    axes[0].legend()
    tun = df[(df.scenario == "dns_tunnel") & (df.label == 1)]
    axes[1].hist(norm["dns_qname_entropy"], bins=30, color=C["normal"], label="normal", density=True, alpha=0.8)
    axes[1].hist(tun["dns_qname_entropy"], bins=30, color=C["attack"], label="DNS tunnel", density=True, alpha=0.8)
    axes[1].set_title("DNS query-name entropy (tunnelling)"); axes[1].set_xlabel("Shannon entropy (bits/char)")
    axes[1].legend()
    fig.suptitle("Enriched features separate modern attacks the portable set could not see", y=1.02)
    fig.savefig(FIG / "feature_probe_distributions.png", dpi=150, bbox_inches="tight"); plt.close(fig)

    # 2. best single-feature AUC: portable vs enriched, per scenario
    fig, ax = plt.subplots(figsize=(9, 4))
    x = np.arange(len(SCENARIOS)); w = 0.38
    ax.bar(x - w/2, [sep[s]["best_portable"]["auc"] for s in SCENARIOS], w, color=C["portable"], label="best portable feature")
    ax.bar(x + w/2, [sep[s]["best_enriched"]["auc"] for s in SCENARIOS], w, color=C["enriched"], label="best enriched feature")
    ax.axhline(0.5, color="#999999", ls="--", lw=1)
    ax.set_xticks(x); ax.set_xticklabels(SCENARIOS, rotation=25, ha="right")
    ax.set_ylabel("ROC-AUC vs normal"); ax.set_ylim(0.4, 1.03)
    ax.set_title("Single-feature separability: portable vs enriched"); ax.legend(loc="lower right")
    fig.savefig(FIG / "feature_probe_auc.png", dpi=150, bbox_inches="tight"); plt.close(fig)

    # 3. autoencoder recall@5%, portable vs enriched feature space
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.bar(x - w/2, [ae_res["portable"][s]["5pct"] for s in SCENARIOS], w, color=C["portable"], label="AE, portable space")
    ax.bar(x + w/2, [ae_res["enriched"][s]["5pct"] for s in SCENARIOS], w, color=C["enriched"], label="AE, +enriched space")
    ax.set_xticks(x); ax.set_xticklabels(SCENARIOS, rotation=25, ha="right")
    ax.set_ylabel("recall @ 5% false alarms"); ax.set_ylim(0, 1.05)
    ax.set_title("Autoencoder recall by feature space (lab-internal)"); ax.legend(loc="upper right")
    fig.savefig(FIG / "feature_probe_ae_recall.png", dpi=150, bbox_inches="tight"); plt.close(fig)
    print("wrote 3 figures to figures/feature_probe_*.png")


if __name__ == "__main__":
    main()
