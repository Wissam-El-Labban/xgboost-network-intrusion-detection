"""Feasibility pilot: autoencoder + XGBoost / Random Forest on UNSW-NB15.

Answers three questions quickly (CPU, a few minutes):
  1. Do the baselines reach sensible scores on the official test set?
  2. Do autoencoder features (latent code + reconstruction error) help?
  3. Zero-day: with one attack family removed from training, does the
     hybrid catch more of it than the raw-feature model?

Note: the Hugging Face / Kaggle (dhoogla) mirror has train and test swapped,
so the official 175,341-row training set is data/raw/test.parquet.
"""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, recall_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

SEED = 42
ROOT = Path(__file__).resolve().parent.parent
OUT = Path(__file__).resolve().parent / "results.json"
CATS = ["proto", "service", "state"]
ZERO_DAY_FAMILIES = ["Shellcode", "Backdoor", "Worms", "Analysis", "Reconnaissance"]

np.random.seed(SEED)
torch.manual_seed(SEED)
torch.set_num_threads(8)
results = {}


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------- data
train = pd.read_parquet(ROOT / "data/raw/test.parquet")   # official training set
test = pd.read_parquet(ROOT / "data/raw/train.parquet")   # official testing set
for d in (train, test):
    for c in CATS + ["attack_cat"]:
        d[c] = d[c].astype(str)

n_before = len(train)
train = train.drop_duplicates().reset_index(drop=True)
results["data"] = {
    "train_rows_raw": n_before, "train_rows_dedup": len(train), "test_rows": len(test),
    "n_features": train.shape[1] - 2,
    "train_class_counts": train["attack_cat"].value_counts().to_dict(),
}
log(f"train {n_before} -> {len(train)} after dedup, test {len(test)}")

num_cols = [c for c in train.columns if c not in CATS + ["attack_cat", "label"]]
top_proto = train["proto"].value_counts().index[:10]


def encode(df):
    d = df.copy()
    d["proto"] = d["proto"].where(d["proto"].isin(top_proto), "other")
    X_num = np.log1p(d[num_cols].clip(lower=0).astype("float64"))
    X_cat = pd.get_dummies(d[CATS], dtype="float64")
    return pd.concat([X_num, X_cat], axis=1)


X_train_df = encode(train)
X_test_df = encode(test).reindex(columns=X_train_df.columns, fill_value=0.0)
scaler = StandardScaler().fit(X_train_df)
X_train = scaler.transform(X_train_df).astype("float32")
X_test = scaler.transform(X_test_df).astype("float32")
y_train, y_test = train["label"].to_numpy(), test["label"].to_numpy()
cat_train, cat_test = train["attack_cat"].to_numpy(), test["attack_cat"].to_numpy()
log(f"encoded feature matrix: {X_train.shape[1]} columns")

# Split normal training rows: half fit the autoencoder, half go to the classifier,
# so the classifier never sees artificially low reconstruction errors.
rng = np.random.default_rng(SEED)
normal_idx = np.where(y_train == 0)[0]
ae_idx = rng.choice(normal_idx, size=len(normal_idx) // 2, replace=False)
clf_mask = np.ones(len(train), dtype=bool)
clf_mask[ae_idx] = False


# ---------------------------------------------------------------- autoencoder
class AE(nn.Module):
    def __init__(self, d, z=8):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(d, 64), nn.ReLU(), nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, z))
        self.dec = nn.Sequential(nn.Linear(z, 32), nn.ReLU(), nn.Linear(32, 64), nn.ReLU(), nn.Linear(64, d))

    def forward(self, x):
        z = self.enc(x)
        return self.dec(z), z


def train_ae(X, epochs=25):
    model = AE(X.shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    Xt = torch.from_numpy(X)
    for ep in range(epochs):
        perm = torch.randperm(len(Xt))
        total = 0.0
        for i in range(0, len(Xt), 512):
            xb = Xt[perm[i:i + 512]]
            rec, _ = model(xb)
            loss = ((rec - xb) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(xb)
        if ep % 5 == 4:
            log(f"  AE epoch {ep + 1}: mse {total / len(Xt):.4f}")
    return model.eval()


@torch.no_grad()
def ae_features(model, X):
    Xt = torch.from_numpy(X)
    rec, z = model(Xt)
    err = ((rec - Xt) ** 2).mean(dim=1, keepdim=True)
    return np.hstack([z.numpy(), np.log1p(err.numpy())]).astype("float32")


log(f"training autoencoder on {len(ae_idx)} normal rows")
t0 = time.time()
ae = train_ae(X_train[ae_idx])
results["ae_train_seconds"] = round(time.time() - t0, 1)
F_train, F_test = ae_features(ae, X_train), ae_features(ae, X_test)
H_train, H_test = np.hstack([X_train, F_train]), np.hstack([X_test, F_test])

# Autoencoder alone as an anomaly detector: threshold = 95th pct of normal error
err_normal_clf = F_train[clf_mask & (y_train == 0), -1]
thr = np.quantile(err_normal_clf, 0.95)
ae_pred = (F_test[:, -1] > thr).astype(int)
results["ae_only_binary"] = {
    "roc_auc": round(roc_auc_score(y_test, F_test[:, -1]), 4),
    "macro_f1@p95": round(f1_score(y_test, ae_pred, average="macro"), 4),
    "attack_recall@p95": round(recall_score(y_test, ae_pred), 4),
    "normal_false_alarm_rate@p95": round(ae_pred[y_test == 0].mean(), 4),
}
log(f"AE-only: {results['ae_only_binary']}")


# ---------------------------------------------------------------- classifiers
def make_xgb(n_classes=2, weights=None):
    kw = dict(n_estimators=300, max_depth=8, learning_rate=0.1, subsample=0.8,
              colsample_bytree=0.8, tree_method="hist", n_jobs=8, random_state=SEED)
    if n_classes > 2:
        kw.update(objective="multi:softprob", num_class=n_classes)
    return xgb.XGBClassifier(**kw)


def make_rf():
    return RandomForestClassifier(n_estimators=100, max_depth=20, min_samples_leaf=2,
                                  n_jobs=8, random_state=SEED, class_weight="balanced_subsample")


def binary_scores(model, X, y):
    p = model.predict_proba(X)[:, 1]
    pred = (p >= 0.5).astype(int)
    return {"accuracy": round(accuracy_score(y, pred), 4),
            "macro_f1": round(f1_score(y, pred, average="macro"), 4),
            "roc_auc": round(roc_auc_score(y, p), 4),
            "attack_recall": round(recall_score(y, pred), 4),
            "false_alarm_rate": round(pred[y == 0].mean(), 4)}


Xr_tr, Xh_tr, yb_tr = X_train[clf_mask], H_train[clf_mask], y_train[clf_mask]
log(f"classifier training rows: {clf_mask.sum()}")

results["binary"] = {}
for name, make, Xtr, Xte in [
    ("logreg_raw", lambda: LogisticRegression(max_iter=2000, class_weight="balanced"), Xr_tr, X_test),
    ("rf_raw", make_rf, Xr_tr, X_test),
    ("rf_hybrid", make_rf, Xh_tr, H_test),
    ("xgb_raw", make_xgb, Xr_tr, X_test),
    ("xgb_hybrid", make_xgb, Xh_tr, H_test),
]:
    t0 = time.time()
    m = make().fit(Xtr, yb_tr)
    s = binary_scores(m, Xte, y_test)
    s["fit_seconds"] = round(time.time() - t0, 1)
    results["binary"][name] = s
    log(f"binary {name}: {s}")

# ---------------------------------------------------------------- multiclass
classes = sorted(np.unique(cat_train))
cls_index = {c: i for i, c in enumerate(classes)}
ym_tr = np.array([cls_index[c] for c in cat_train[clf_mask]])
ym_te = np.array([cls_index[c] for c in cat_test])
counts = np.bincount(ym_tr)
sample_w = (len(ym_tr) / (len(classes) * counts))[ym_tr]
sample_w = np.sqrt(sample_w)  # softened class weighting

results["multiclass"] = {}
for name, Xtr, Xte in [("xgb_raw", Xr_tr, X_test), ("xgb_hybrid", Xh_tr, H_test)]:
    t0 = time.time()
    m = make_xgb(len(classes)).fit(Xtr, ym_tr, sample_weight=sample_w)
    pred = m.predict(Xte)
    rec = recall_score(ym_te, pred, average=None, labels=range(len(classes)))
    results["multiclass"][name] = {
        "accuracy": round(accuracy_score(ym_te, pred), 4),
        "macro_f1": round(f1_score(ym_te, pred, average="macro"), 4),
        "per_class_recall": {c: round(r, 3) for c, r in zip(classes, rec)},
        "fit_seconds": round(time.time() - t0, 1),
    }
    log(f"multiclass {name}: macro_f1 {results['multiclass'][name]['macro_f1']}")

# ---------------------------------------------------------------- zero-day
# Remove one family from classifier training; test = fraction of that family
# in the official test set that is flagged as an attack.
results["zero_day"] = {}
for fam in ZERO_DAY_FAMILIES:
    keep = clf_mask & (cat_train != fam)
    fam_test = cat_test == fam
    row = {"test_rows": int(fam_test.sum())}
    for name, Xtr, Xte in [("xgb_raw", X_train, X_test), ("xgb_hybrid", H_train, H_test)]:
        m = make_xgb().fit(Xtr[keep], y_train[keep])
        row[f"{name}_recall"] = round(float((m.predict_proba(Xte[fam_test])[:, 1] >= 0.5).mean()), 4)
    row["ae_only_recall@p95"] = round(float(ae_pred[fam_test].mean()), 4)
    results["zero_day"][fam] = row
    log(f"zero-day {fam}: {row}")

# ---------------------------------------------------------------- fixed false-alarm budget
# Threshold-free comparison: attack recall when only 1% / 5% of normal test traffic
# may be flagged. Separates "ranks attacks well" from "threshold is miscalibrated".
def recall_at_fpr(scores, y, fpr):
    thr = np.quantile(scores[y == 0], 1 - fpr)
    return round(float((scores[y == 1] > thr).mean()), 4)


results["recall_at_fixed_false_alarm"] = {}
m_raw = make_xgb().fit(Xr_tr, yb_tr)
m_hyb = make_xgb().fit(Xh_tr, yb_tr)
for name, s in [("xgb_raw", m_raw.predict_proba(X_test)[:, 1]),
                ("xgb_hybrid", m_hyb.predict_proba(H_test)[:, 1]),
                ("ae_only", F_test[:, -1])]:
    results["recall_at_fixed_false_alarm"][name] = {
        f"fpr_{int(f * 100)}pct": recall_at_fpr(s, y_test, f) for f in (0.01, 0.05)}
log(f"recall @ fixed FPR: {results['recall_at_fixed_false_alarm']}")

# ---------------------------------------------------------------- harder zero-day
# Train on Normal + a single attack family; measure detection of every other family.
results["zero_day_one_family_known"] = {}
for known in ["Generic", "Exploits", "DoS"]:
    keep = clf_mask & np.isin(cat_train, ["Normal", known])
    row = {}
    for name, Xtr, Xte in [("xgb_raw", X_train, X_test), ("xgb_hybrid", H_train, H_test)]:
        m = make_xgb().fit(Xtr[keep], y_train[keep])
        pred = m.predict_proba(Xte)[:, 1] >= 0.5
        unseen = (y_test == 1) & (cat_test != known)
        row[f"{name}_unseen_recall"] = round(float(pred[unseen].mean()), 4)
        row[f"{name}_false_alarm"] = round(float(pred[y_test == 0].mean()), 4)
    unseen = (y_test == 1) & (cat_test != known)
    row["ae_only_unseen_recall@p95"] = round(float(ae_pred[unseen].mean()), 4)
    results["zero_day_one_family_known"][known] = row
    log(f"only {known} known: {row}")

OUT.write_text(json.dumps(results, indent=2, default=float))
log(f"wrote {OUT}")
