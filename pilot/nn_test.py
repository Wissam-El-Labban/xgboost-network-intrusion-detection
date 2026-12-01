"""Quick CPU neural-network test (target: a few minutes).

  A. MLP classifier on its own vs. XGBoost (binary, official test set).
  B. Improved autoencoder (denoising, longer training) whose PER-FEATURE
     reconstruction errors are fed to XGBoost, vs. plain XGBoost.
  C. Hard zero-day: train on Normal + one attack family, detect the rest.

Same data handling as pilot.py (dedup, log1p+scale, mirror's swapped files).
"""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import xgboost as xgb
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

SEED = 42
ROOT = Path(__file__).resolve().parent.parent
OUT = Path(__file__).resolve().parent / "nn_results.json"
CATS = ["proto", "service", "state"]
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.set_num_threads(8)
T0 = time.time()


def log(msg):
    print(f"[{time.time() - T0:6.1f}s] {msg}", flush=True)


# ---------------------------------------------------------------- data (as pilot.py)
train = pd.read_parquet(ROOT / "data/raw/test.parquet").drop_duplicates().reset_index(drop=True)
test = pd.read_parquet(ROOT / "data/raw/train.parquet")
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

rng = np.random.default_rng(SEED)
normal_idx = np.where(y_train == 0)[0]
ae_idx = rng.choice(normal_idx, size=len(normal_idx) // 2, replace=False)
clf_mask = np.ones(len(train), dtype=bool)
clf_mask[ae_idx] = False
results = {}


def scores(p, y):
    pred = p >= 0.5
    fa_thr = np.quantile(p[y == 0], 0.95)
    return {"macro_f1": round(f1_score(y, pred, average="macro"), 4),
            "roc_auc": round(roc_auc_score(y, p), 4),
            "false_alarm@0.5": round(float(pred[y == 0].mean()), 4),
            "recall@5pct_false_alarm": round(float((p[y == 1] > fa_thr).mean()), 4)}


# ---------------------------------------------------------------- A. MLP classifier
def train_mlp(X, y, epochs=15):
    d = X.shape[1]
    model = nn.Sequential(nn.Linear(d, 128), nn.ReLU(), nn.Dropout(0.2),
                          nn.Linear(128, 64), nn.ReLU(), nn.Dropout(0.2), nn.Linear(64, 1))
    pos_w = torch.tensor([(y == 0).sum() / max((y == 1).sum(), 1)], dtype=torch.float32)
    lossf = nn.BCEWithLogitsLoss(pos_weight=pos_w)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
    Xt, yt = torch.from_numpy(X), torch.from_numpy(y.astype("float32"))
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(len(Xt))
        for i in range(0, len(Xt), 512):
            b = perm[i:i + 512]
            loss = lossf(model(Xt[b]).squeeze(1), yt[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
    model.eval()
    return lambda Z: torch.sigmoid(model(torch.from_numpy(Z)).squeeze(1)).detach().numpy()


def make_xgb():
    return xgb.XGBClassifier(n_estimators=300, max_depth=8, learning_rate=0.1, subsample=0.8,
                             colsample_bytree=0.8, tree_method="hist", n_jobs=8, random_state=SEED)


Xc, yc = X_train[clf_mask], y_train[clf_mask]
mlp = train_mlp(Xc, yc)
results["A_mlp_binary"] = scores(mlp(X_test), y_test)
log(f"A. MLP alone:        {results['A_mlp_binary']}")
xgb_raw = make_xgb().fit(Xc, yc)
results["A_xgb_binary"] = scores(xgb_raw.predict_proba(X_test)[:, 1], y_test)
log(f"A. XGBoost alone:    {results['A_xgb_binary']}")


# ---------------------------------------------------------------- B. improved autoencoder
class AE(nn.Module):
    def __init__(self, d, z=12):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(d, 96), nn.ReLU(), nn.Linear(96, 48), nn.ReLU(), nn.Linear(48, z))
        self.dec = nn.Sequential(nn.Linear(z, 48), nn.ReLU(), nn.Linear(48, 96), nn.ReLU(), nn.Linear(96, d))

    def forward(self, x):
        z = self.enc(x)
        return self.dec(z), z


ae = AE(X_train.shape[1])
opt = torch.optim.Adam(ae.parameters(), lr=1e-3)
Xa = torch.from_numpy(X_train[ae_idx])
for ep in range(60):
    perm = torch.randperm(len(Xa))
    for i in range(0, len(Xa), 256):
        xb = Xa[perm[i:i + 256]]
        rec, _ = ae(xb + 0.1 * torch.randn_like(xb))  # denoising
        loss = ((rec - xb) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
log(f"B. autoencoder trained (60 epochs), final mse {loss.item():.4f}")
ae.eval()


@torch.no_grad()
def ae_feats(X):
    Xt = torch.from_numpy(X)
    rec, z = ae(Xt)
    per_feat = (rec - Xt) ** 2
    total = per_feat.mean(1, keepdim=True)
    return np.hstack([z.numpy(), np.log1p(per_feat.numpy()), np.log1p(total.numpy())]).astype("float32")


F_train, F_test = ae_feats(X_train), ae_feats(X_test)
H_train, H_test = np.hstack([X_train, F_train]), np.hstack([X_test, F_test])
xgb_hyb = make_xgb().fit(H_train[clf_mask], yc)
results["B_xgb_hybrid_binary"] = scores(xgb_hyb.predict_proba(H_test)[:, 1], y_test)
log(f"B. XGB + improved AE: {results['B_xgb_hybrid_binary']}")
results["B_ae_only_binary"] = scores(F_test[:, -1] / F_test[:, -1].max(), y_test)
log(f"B. AE alone:         {results['B_ae_only_binary']}")

# ---------------------------------------------------------------- C. hard zero-day
results["C_zero_day"] = {}
for known in ["Generic", "Exploits", "DoS"]:
    keep = clf_mask & np.isin(cat_train, ["Normal", known])
    unseen = (y_test == 1) & (cat_test != known)
    row = {}
    for name, fit_pred in [
        ("xgb", lambda: make_xgb().fit(X_train[keep], y_train[keep]).predict_proba(X_test)[:, 1]),
        ("xgb+ae", lambda: make_xgb().fit(H_train[keep], y_train[keep]).predict_proba(H_test)[:, 1]),
        ("mlp", lambda: train_mlp(X_train[keep], y_train[keep])(X_test)),
    ]:
        p = fit_pred()
        thr = np.quantile(p[y_test == 0], 0.95)  # same 5% false-alarm budget for every model
        row[name] = round(float((p[unseen] > thr).mean()), 4)
    s = F_test[:, -1]
    row["ae_only"] = round(float((s[unseen] > np.quantile(s[y_test == 0], 0.95)).mean()), 4)
    results["C_zero_day"][f"only_{known}_known"] = row
    log(f"C. only {known} known -> unseen-attack recall @5% false alarms: {row}")

results["runtime_seconds"] = round(time.time() - T0, 1)
OUT.write_text(json.dumps(results, indent=2))
log(f"done, wrote {OUT}")
