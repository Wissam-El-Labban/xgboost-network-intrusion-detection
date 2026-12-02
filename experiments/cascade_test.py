"""OR-rule test: alarm if XGBoost says attack OR an anomaly detector says "very weird".

The pilot fed the autoencoder's outputs into XGBoost as extra features and saw no
gain (XGBoost learned to ignore them). Here the detector gets its own vote instead.

Models (all judged at the same false-alarm budget on normal test traffic):
  xgb          XGBoost on raw features
  ae / iforest anomaly detectors trained on normal traffic only
  xgb|ae       OR rule: alarm if either XGBoost or the AE is extreme
  xgb|iforest  OR rule with Isolation Forest
  xgb+ae_feat  old approach (AE outputs as extra XGBoost features), for reference

Tests:
  known   train on all attack families, measure attack recall
  unseen  train the supervised part on Normal + ONE family, measure recall on the others

OR rule as one score: each model's score is turned into its percentile among normal
test flows; the combined score is the max. Thresholding it at the (1 - budget) normal
quantile means "alarm if either one is extreme", with the total false-alarm rate fixed.
Same oracle-threshold convention as the pilot's recall@FA numbers.

Data handling as pilot/nn_test.py: official split from the mirror (files swapped),
dedup, top-10 protocols, log1p, one-hot, StandardScaler fitted on train.
"""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import xgboost as xgb
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
OUT = Path(__file__).resolve().parent / "cascade_results.json"
CATS = ["proto", "service", "state"]
SEEDS = [0, 1, 2]
BUDGETS = [0.01, 0.05]
KNOWN_FAMILIES = ["Generic", "Exploits", "DoS", "Fuzzers"]
torch.set_num_threads(8)
T0 = time.time()


def log(msg):
    print(f"[{time.time() - T0:6.1f}s] {msg}", flush=True)


# ---------------------------------------------------------------- data (as nn_test.py)
train = pd.read_parquet(ROOT / "data/raw/test.parquet").drop_duplicates().reset_index(drop=True)  # official train
test = pd.read_parquet(ROOT / "data/raw/train.parquet")                                           # official test
assert len(test) == 82_332, "mirror layout changed: expected the official 82,332-row test set"
for d in (train, test):
    for c in CATS + ["attack_cat"]:
        d[c] = d[c].astype(str)
num_cols = [c for c in train.columns if c not in CATS + ["attack_cat", "label"]]
top_proto = train["proto"].value_counts().index[:10]


def encode(df):
    d = df.copy()
    d["proto"] = d["proto"].where(d["proto"].isin(top_proto), "other")
    return pd.concat([np.log1p(d[num_cols].clip(lower=0).astype("float64")),
                      pd.get_dummies(d[CATS], dtype="float64")], axis=1)


Xtr_df = encode(train)
Xte_df = encode(test).reindex(columns=Xtr_df.columns, fill_value=0.0)
scaler = StandardScaler().fit(Xtr_df)
X_train = scaler.transform(Xtr_df).astype("float32")
X_test = scaler.transform(Xte_df).astype("float32")
y_train, y_test = train["label"].to_numpy(), test["label"].to_numpy()
cat_train, cat_test = train["attack_cat"].to_numpy(), test["attack_cat"].to_numpy()
test_normal = y_test == 0
log(f"train {X_train.shape}, test {X_test.shape}")


# ---------------------------------------------------------------- models
def make_xgb(seed):
    return xgb.XGBClassifier(n_estimators=300, max_depth=8, learning_rate=0.1, subsample=0.8,
                             colsample_bytree=0.8, tree_method="hist", n_jobs=8, random_state=seed)


class AE(nn.Module):
    def __init__(self, d, z=12):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(d, 96), nn.ReLU(), nn.Linear(96, 48), nn.ReLU(), nn.Linear(48, z))
        self.dec = nn.Sequential(nn.Linear(z, 48), nn.ReLU(), nn.Linear(48, 96), nn.ReLU(), nn.Linear(96, d))

    def forward(self, x):
        z = self.enc(x)
        return self.dec(z), z


def train_ae(X, seed, epochs=60):
    torch.manual_seed(seed)
    ae = AE(X.shape[1])
    opt = torch.optim.Adam(ae.parameters(), lr=1e-3)
    Xa = torch.from_numpy(X)
    for _ in range(epochs):
        perm = torch.randperm(len(Xa))
        for i in range(0, len(Xa), 256):
            xb = Xa[perm[i:i + 256]]
            rec, _ = ae(xb + 0.1 * torch.randn_like(xb))  # denoising
            loss = ((rec - xb) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    return ae.eval()


@torch.no_grad()
def ae_outputs(ae, X):
    """Returns (anomaly score, feature block [z | per-feature log errors | log total error])."""
    Xt = torch.from_numpy(X)
    rec, z = ae(Xt)
    per_feat = (rec - Xt) ** 2
    total = per_feat.mean(1, keepdim=True)
    feats = np.hstack([z.numpy(), np.log1p(per_feat.numpy()), np.log1p(total.numpy())]).astype("float32")
    return total.squeeze(1).numpy(), feats


# ---------------------------------------------------------------- scoring
def normal_percentile(s):
    """Each test score's percentile among normal test scores (0..1)."""
    ref = np.sort(s[test_normal])
    return np.searchsorted(ref, s, side="right") / len(ref)


def recall_at_budget(s, positives):
    out = {}
    for b in BUDGETS:
        thr = np.quantile(s[test_normal], 1 - b)
        out[f"recall@{int(b * 100)}pct_fa"] = round(float((s[positives] > thr).mean()), 4)
        out[f"actual_fa@{int(b * 100)}pct"] = round(float((s[test_normal] > thr).mean()), 4)
    return out


def all_scores(p_xgb, s_ae, s_if, p_fused):
    return {
        "xgb": p_xgb,
        "ae": s_ae,
        "iforest": s_if,
        "xgb|ae": np.maximum(normal_percentile(p_xgb), normal_percentile(s_ae)),
        "xgb|iforest": np.maximum(normal_percentile(p_xgb), normal_percentile(s_if)),
        "xgb+ae_feat": p_fused,
    }


# ---------------------------------------------------------------- run
rng = np.random.default_rng(42)
normal_idx = np.where(y_train == 0)[0]
det_idx = rng.choice(normal_idx, size=len(normal_idx) // 2, replace=False)  # detectors only
clf_mask = np.ones(len(y_train), dtype=bool)
clf_mask[det_idx] = False                                                   # classifiers only
log(f"detector rows {len(det_idx):,} (normal only); classifier rows {clf_mask.sum():,}")

runs = {"known": [], "unseen": {k: [] for k in KNOWN_FAMILIES}}
for seed in SEEDS:
    ae = train_ae(X_train[det_idx], seed)
    s_ae, F_test = ae_outputs(ae, X_test)
    _, F_train = ae_outputs(ae, X_train)
    H_train, H_test = np.hstack([X_train, F_train]), np.hstack([X_test, F_test])
    iso = IsolationForest(n_estimators=300, random_state=seed, n_jobs=8).fit(X_train[det_idx])
    s_if = -iso.score_samples(X_test)
    log(f"seed {seed}: detectors trained")

    # known attacks: supervised part sees every family
    m = clf_mask
    p_xgb = make_xgb(seed).fit(X_train[m], y_train[m]).predict_proba(X_test)[:, 1]
    p_fused = make_xgb(seed).fit(H_train[m], y_train[m]).predict_proba(H_test)[:, 1]
    row = {k: recall_at_budget(s, y_test == 1) for k, s in all_scores(p_xgb, s_ae, s_if, p_fused).items()}
    runs["known"].append(row)
    log(f"seed {seed} known : " + ", ".join(f"{k} {v['recall@1pct_fa']:.3f}" for k, v in row.items()))

    # unseen attacks: supervised part sees Normal + one family only
    for known in KNOWN_FAMILIES:
        m = clf_mask & np.isin(cat_train, ["Normal", known])
        unseen = (y_test == 1) & (cat_test != known)
        p_xgb = make_xgb(seed).fit(X_train[m], y_train[m]).predict_proba(X_test)[:, 1]
        p_fused = make_xgb(seed).fit(H_train[m], y_train[m]).predict_proba(H_test)[:, 1]
        row = {k: recall_at_budget(s, unseen) for k, s in all_scores(p_xgb, s_ae, s_if, p_fused).items()}
        runs["unseen"][known].append(row)
        log(f"seed {seed} only {known:8s} known: "
            + ", ".join(f"{k} {v['recall@5pct_fa']:.3f}" for k, v in row.items()) + "  (recall @5% FA)")


def summarize(rows):
    out = {}
    for model in rows[0]:
        out[model] = {}
        for metric in rows[0][model]:
            vals = [r[model][metric] for r in rows]
            out[model][metric] = {"mean": round(float(np.mean(vals)), 4), "std": round(float(np.std(vals)), 4)}
    return out


results = {
    "setup": {"data": "official split (mirror files swapped back), deduplicated train",
              "seeds": SEEDS, "budgets": BUDGETS, "detector_rows": int(len(det_idx)),
              "classifier_rows": int(clf_mask.sum()), "test_rows": int(len(y_test))},
    "known": summarize(runs["known"]),
    "unseen": {k: summarize(v) for k, v in runs["unseen"].items()},
    "per_seed": runs,
}
log("summary, mean over seeds (recall @1% FA | @5% FA):")
for name, block in [("known", results["known"])] + [(f"only {k} known", v) for k, v in results["unseen"].items()]:
    log(f"  {name}")
    for model, v in block.items():
        log(f"    {model:12s} {v['recall@1pct_fa']['mean']:.3f} ± {v['recall@1pct_fa']['std']:.3f} | "
            f"{v['recall@5pct_fa']['mean']:.3f} ± {v['recall@5pct_fa']['std']:.3f}")
results["runtime_seconds"] = round(time.time() - T0, 1)
OUT.write_text(json.dumps(results, indent=2))
log(f"done, wrote {OUT}")
