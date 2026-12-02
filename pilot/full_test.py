"""Harder test on the FULL UNSW-NB15 (2.28M rows in this mirror, 47 features).

Differences from pilot.py / nn_test.py:
  * all four raw CSVs (via Hugging Face Mouwiya/UNSW-NB15), all features incl. TTL
  * time-based split: train on the Jan 22 capture, test on the Feb 17-18 capture
  * 3 seeds for the main comparison
  * false-alarm budgets of 1% and 5% (normal traffic is ~89% of the data)
  * hard zero-day: train on Normal + one attack family, detect all others
Identifiers (IPs, ports, timestamps) are dropped so models can't memorise hosts.
Written to fit in ~2 GB of free RAM.
"""
import gc
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
import torch.nn as nn
import xgboost as xgb
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
OUT = Path(__file__).resolve().parent / "full_results.json"
CATS = ["proto", "service", "state"]
SKIP = {"srcip", "sport", "dstip", "dsport", "Ltime"}
SEEDS = [0, 1, 2]
AE_ROWS = 100_000
NORMAL_FRAC = 0.35
torch.set_num_threads(8)
T0 = time.time()
results = {}


def log(msg):
    print(f"[{time.time() - T0:6.1f}s] {msg}", flush=True)


# ---------------------------------------------------------------- load (file by file)
files = sorted((ROOT / "data/full").glob("train-*.parquet"))
need = [c for c in pq.ParquetFile(files[0]).schema_arrow.names if c not in SKIP and not c.startswith("__")]
parts = []
for f in files:
    d = pq.read_table(f, columns=need, read_dictionary=CATS + ["attack_cat", "ct_ftp_cmd"]).to_pandas()
    d["attack_cat"] = (d["attack_cat"].astype(str).str.strip().replace({"Backdoors": "Backdoor", "None": "Normal",
                                                                         "nan": "Normal", "": "Normal"}))
    d["ct_ftp_cmd"] = pd.to_numeric(d["ct_ftp_cmd"].astype(str).str.strip(), errors="coerce")
    for c in CATS:
        d[c] = d[c].astype(str).str.strip()
    d["is_train"] = pd.to_datetime(d.pop("Stime"), unit="s").dt.strftime("%m-%d").eq("01-22")
    for c in d.columns:
        if c not in CATS + ["attack_cat", "label", "is_train"]:
            d[c] = d[c].astype("float32").fillna(0)
    d["label"] = d["label"].astype("int8")
    for c in CATS + ["attack_cat"]:
        d[c] = d[c].astype("category")
    d = d.drop_duplicates()
    # Keep every attack; sample normal traffic so everything fits in RAM.
    # Recall at a fixed false-alarm rate does not depend on the normal:attack ratio.
    normal = d.index[d["label"] == 0]
    drop = normal.difference(pd.Index(np.random.default_rng(7).choice(
        normal, size=int(len(normal) * NORMAL_FRAC), replace=False)))
    parts.append(d.drop(index=drop).reset_index(drop=True))
    log(f"read {f.name}: {len(d):,} rows after dedup, {len(parts[-1]):,} after sampling normals")
    del d
    gc.collect()

for c in CATS + ["attack_cat"]:
    union = sorted(set().union(*[set(p[c].cat.categories) for p in parts]))
    for p in parts:
        p[c] = p[c].cat.set_categories(union)
df = pd.concat(parts, ignore_index=True)
del parts
gc.collect()
df = df.drop_duplicates().reset_index(drop=True)
log(f"total after global dedup: {len(df):,} rows")
results["normal_sampling_fraction"] = NORMAL_FRAC

tr_mask = df["is_train"].to_numpy()
y_all = df["label"].to_numpy()
cat_all = df["attack_cat"].astype(str).to_numpy()
num_cols = [c for c in df.columns if c not in CATS + ["attack_cat", "label", "is_train"]]
results["data"] = {
    "rows_after_dedup": {"train_jan22": int(tr_mask.sum()), "test_feb17_18": int((~tr_mask).sum())},
    "train_classes": pd.Series(cat_all[tr_mask]).value_counts().to_dict(),
    "test_classes": pd.Series(cat_all[~tr_mask]).value_counts().to_dict(),
}
log(f"train classes {results['data']['train_classes']}")
log(f"test classes  {results['data']['test_classes']}")

# encode: log1p numerics, one-hot top-15 categories; scale with train stats, in place, float32
blocks = [np.log1p(df[num_cols].clip(lower=0).to_numpy(dtype="float32"))]
for c in CATS:
    top = pd.Series(df.loc[tr_mask, c]).value_counts().index[:15]
    s = df[c].astype(str).where(df[c].isin(top), "other")
    blocks.append(pd.get_dummies(s, dtype="float32").to_numpy())
del df
gc.collect()
X = np.hstack(blocks)
del blocks
gc.collect()
mu = X[tr_mask].mean(0)
sd = X[tr_mask].std(0) + 1e-6
X -= mu
X /= sd
X_train, X_test = X[tr_mask], X[~tr_mask]
del X
gc.collect()
y_train, y_test = y_all[tr_mask], y_all[~tr_mask]
cat_train, cat_test = cat_all[tr_mask], cat_all[~tr_mask]
results["data"]["n_encoded_features"] = int(X_train.shape[1])
log(f"encoded: train {X_train.shape}, test {X_test.shape}")

# Fixed split of the training period: AE_ROWS normal rows fit the autoencoder only,
# everything else trains the classifiers (so they never see "too easy" reconstructions).
rng = np.random.default_rng(123)
normal_idx = np.where(y_train == 0)[0]
ae_rows = np.zeros(len(y_train), dtype=bool)
ae_rows[rng.choice(normal_idx, size=min(AE_ROWS, len(normal_idx) // 2), replace=False)] = True
X_ae = X_train[ae_rows]
X_train, y_train, cat_train = X_train[~ae_rows], y_train[~ae_rows], cat_train[~ae_rows]
gc.collect()
log(f"autoencoder rows {len(X_ae):,}; classifier rows {len(X_train):,}")


# ---------------------------------------------------------------- helpers
def budget_scores(p, y):
    out = {"roc_auc": round(roc_auc_score(y, p), 4), "pr_auc": round(average_precision_score(y, p), 4)}
    for fpr in (0.01, 0.05):
        thr = np.quantile(p[y == 0], 1 - fpr)
        out[f"recall@{int(fpr * 100)}pct_fa"] = round(float((p[y == 1] > thr).mean()), 4)
    return out


def make_xgb(seed):
    return xgb.XGBClassifier(n_estimators=400, max_depth=8, learning_rate=0.1, subsample=0.8,
                             colsample_bytree=0.8, tree_method="hist", n_jobs=8, random_state=seed)


class AE(nn.Module):
    def __init__(self, d, z=12):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(d, 96), nn.ReLU(), nn.Linear(96, 48), nn.ReLU(), nn.Linear(48, z))
        self.dec = nn.Sequential(nn.Linear(z, 48), nn.ReLU(), nn.Linear(48, 96), nn.ReLU(), nn.Linear(96, d))

    def forward(self, x):
        z = self.enc(x)
        return self.dec(z), z


def train_ae(X, seed, epochs=20):
    torch.manual_seed(seed)
    ae = AE(X.shape[1])
    opt = torch.optim.Adam(ae.parameters(), lr=1e-3)
    Xa = torch.from_numpy(X)
    for _ in range(epochs):
        perm = torch.randperm(len(Xa))
        for i in range(0, len(Xa), 512):
            xb = Xa[perm[i:i + 512]]
            rec, _ = ae(xb + 0.1 * torch.randn_like(xb))
            loss = ((rec - xb) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    return ae.eval()


@torch.no_grad()
def hybrid(ae, X, bs=100_000):
    """[raw features | latent code | per-feature log errors | log total error]"""
    out = np.empty((len(X), X.shape[1] * 2 + 12 + 1), dtype="float32")
    for i in range(0, len(X), bs):
        Xt = torch.from_numpy(X[i:i + bs])
        rec, z = ae(Xt)
        pf = (rec - Xt) ** 2
        out[i:i + bs] = np.hstack([X[i:i + bs], z.numpy(), np.log1p(pf.numpy()),
                                   np.log1p(pf.mean(1, keepdim=True).numpy())])
    return out


def train_mlp(X, y, seed, epochs=8):
    torch.manual_seed(seed)
    m = nn.Sequential(nn.Linear(X.shape[1], 128), nn.ReLU(), nn.Dropout(0.2),
                      nn.Linear(128, 64), nn.ReLU(), nn.Dropout(0.2), nn.Linear(64, 1))
    pos_w = torch.tensor([(y == 0).sum() / max((y == 1).sum(), 1)], dtype=torch.float32)
    lossf = nn.BCEWithLogitsLoss(pos_weight=pos_w)
    opt = torch.optim.Adam(m.parameters(), lr=1e-3, weight_decay=1e-5)
    Xt, yt = torch.from_numpy(X), torch.from_numpy(y.astype("float32"))
    for _ in range(epochs):
        m.train()
        perm = torch.randperm(len(Xt))
        for i in range(0, len(Xt), 1024):
            b = perm[i:i + 1024]
            loss = lossf(m(Xt[b]).squeeze(1), yt[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
    m.eval()

    @torch.no_grad()
    def predict(Z, bs=200_000):
        return np.concatenate([torch.sigmoid(m(torch.from_numpy(Z[i:i + bs])).squeeze(1)).numpy()
                               for i in range(0, len(Z), bs)])
    return predict


def zero_day(H_tr, H_te, ae_score):
    out = {}
    for known in ["Generic", "Exploits", "DoS", "Fuzzers"]:
        keep = np.isin(cat_train, ["Normal", known])
        unseen = (y_test == 1) & (cat_test != known)
        preds = {
            "xgb": lambda: make_xgb(0).fit(X_train[keep], y_train[keep]).predict_proba(X_test)[:, 1],
            "xgb+ae": lambda: make_xgb(0).fit(H_tr[keep], y_train[keep]).predict_proba(H_te)[:, 1],
            "mlp": lambda: train_mlp(X_train[keep], y_train[keep], 0)(X_test),
            "ae_only": lambda: ae_score,
        }
        row = {}
        for name, fn in preds.items():
            p = fn()
            for fpr in (0.01, 0.05):
                thr = np.quantile(p[y_test == 0], 1 - fpr)
                row[f"{name}@{int(fpr * 100)}pct_fa"] = round(float((p[unseen] > thr).mean()), 4)
        out[f"only_{known}_known"] = row
        log(f"zero-day only {known} known: {row}")
        gc.collect()
    return out


# ---------------------------------------------------------------- main comparison, 3 seeds
results["binary"] = {k: [] for k in ["xgb", "xgb+ae", "mlp", "ae_only"]}
for seed in SEEDS:
    ae = train_ae(X_ae, seed)
    log(f"seed {seed}: autoencoder trained")
    m = make_xgb(seed).fit(X_train, y_train)
    results["binary"]["xgb"].append(budget_scores(m.predict_proba(X_test)[:, 1], y_test))
    del m
    H_te = hybrid(ae, X_test)
    ae_score = H_te[:, -1].copy()
    results["binary"]["ae_only"].append(budget_scores(ae_score, y_test))
    H_tr = hybrid(ae, X_train)
    m = make_xgb(seed).fit(H_tr, y_train)
    results["binary"]["xgb+ae"].append(budget_scores(m.predict_proba(H_te)[:, 1], y_test))
    del m
    mlp = train_mlp(X_train, y_train, seed)
    results["binary"]["mlp"].append(budget_scores(mlp(X_test), y_test))
    for k in results["binary"]:
        log(f"seed {seed} {k:8s}: {results['binary'][k][-1]}")
    if seed == SEEDS[0]:
        results["zero_day"] = zero_day(H_tr, H_te, ae_score)
    del H_tr, H_te
    gc.collect()

summary = {}
for k, runs in results["binary"].items():
    summary[k] = {m: f"{np.mean([r[m] for r in runs]):.4f} ± {np.std([r[m] for r in runs]):.4f}" for m in runs[0]}
results["binary_summary_mean_std"] = summary
log("binary summary (mean ± std over 3 seeds):")
for k, v in summary.items():
    log(f"  {k:8s} {v}")

results["runtime_seconds"] = round(time.time() - T0, 1)
OUT.write_text(json.dumps(results, indent=2))
log(f"done, wrote {OUT}")
