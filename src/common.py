"""Shared data loading, models and scoring for the final experiments.

Data handling follows the pilot scripts exactly:
  setup A  official split from the dhoogla mirror (files swapped back), dedup train,
           top-10 protocols, log1p, one-hot, StandardScaler fitted on train
           (as experiments/cascade_test.py)
  setup B  full dataset (Mouwiya/UNSW-NB15), time-based split by capture session:
           train on the January session (2015-01-22 11:49 to 01-23 00:25 UTC), test on the
           February session (2015-02-18 00:23 to 12:21 UTC); identifiers dropped, dedup, 35% of normals sampled,
           top-15 categories, log1p, scaled with train stats (as pilot/full_test.py)

Thresholds: every score is thresholded so that a fixed share (the false-alarm
budget) of normal flows is flagged. "val" thresholds come from held-out normal
training rows (what a deployed system can do); "oracle" thresholds come from the
normal test rows (the pilot's convention, kept for comparison with Phase 2).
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
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
CATS = ["proto", "service", "state"]
BUDGETS = [0.01, 0.05]
KNOWN_FAMILIES = ["Generic", "Exploits", "DoS", "Fuzzers"]
torch.set_num_threads(8)
T0 = time.time()


def log(msg):
    print(f"[{time.time() - T0:7.1f}s] {msg}", flush=True)


def save_json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, default=float))
    log(f"wrote {path}")


# ---------------------------------------------------------------- data
def row_keys(df):
    """Hash of each row's feature values (labels excluded), for finding duplicates across files."""
    feats = [c for c in df.columns if c not in ("attack_cat", "label")]
    return pd.util.hash_pandas_object(df[feats].astype(str), index=False)


def load_setup_a(clean=False):
    """Official split. Returns X_train, X_test, y_train, y_test, cat_train, cat_test, feature names.

    clean=True drops test rows whose feature values also appear in the training file
    (about 25% of the official test set), so no record is in both.
    """
    train = pd.read_parquet(ROOT / "data/raw/test.parquet").drop_duplicates().reset_index(drop=True)
    test = pd.read_parquet(ROOT / "data/raw/train.parquet")
    assert len(test) == 82_332, "mirror layout changed: expected the official 82,332-row test set"
    removed = None
    if clean:
        overlap = row_keys(test).isin(set(row_keys(train))).to_numpy()
        removed = {"rows": int(overlap.sum()), "by_class": test.loc[overlap, "attack_cat"].astype(str)
                   .value_counts().to_dict()}
        test = test[~overlap].reset_index(drop=True)
        log(f"A_clean: removed {removed['rows']:,} test rows also in training: {removed['by_class']}")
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
    out = dict(
        X_train=scaler.transform(Xtr_df).astype("float32"),
        X_test=scaler.transform(Xte_df).astype("float32"),
        y_train=train["label"].to_numpy().astype("int8"), y_test=test["label"].to_numpy().astype("int8"),
        cat_train=train["attack_cat"].to_numpy(), cat_test=test["attack_cat"].to_numpy(),
        features=list(Xtr_df.columns), removed_test_overlap=removed,
    )
    log(f"setup A{'_clean' if clean else ''}: train {out['X_train'].shape}, test {out['X_test'].shape}")
    return out


TTL_FEATURES = {"sttl", "dttl", "ct_state_ttl"}

# Features a simple pcap flow extractor can reproduce (lab/extract_flows.py), with units
# checked against the data: dur s, bytes = IP-layer bytes, *load bits/s, *meansz bytes/packet,
# *intpkt ms, tcprtt = synack + ackdat s. Excluded: TTL (lab artifact), Sjit/Djit (scale does
# not match any convention we could verify), TCP window/seq numbers, L7 and ct_* window counts.
PORTABLE = ["dur", "sbytes", "dbytes", "Spkts", "Dpkts", "Sload", "Dload", "smeansz", "dmeansz",
            "Sintpkt", "Dintpkt", "tcprtt", "synack", "ackdat", "is_sm_ips_ports"]


def load_setup_b(normal_frac=0.35, drop_ttl=False, features=None):
    """Time-based split on the full dataset; fits in ~2-3 GB of RAM.

    drop_ttl removes the time-to-live features, a known shortcut in UNSW-NB15
    (their values reflect the lab setup: e.g. sttl 254 / 62 is almost always an attack).
    features: optional list of numeric features to keep (proto/service/state are always kept).
    The result also carries the encoding (mu, sd, category vocabularies) so new data can be
    put in the same space.
    """
    skip = {"srcip", "sport", "dstip", "dsport", "Ltime"} | (TTL_FEATURES if drop_ttl else set())
    files = sorted((ROOT / "data/full").glob("train-*.parquet"))
    assert files, "data/full/*.parquet missing: run scripts/download_data.py"
    need = [c for c in pq.ParquetFile(files[0]).schema_arrow.names if c not in skip and not c.startswith("__")]
    if features is not None:
        need = [c for c in need if c in set(features) | set(CATS) | {"attack_cat", "label", "Stime"}]
    parts = []
    for f in files:
        d = pq.read_table(f, columns=need, read_dictionary=[c for c in CATS + ["attack_cat", "ct_ftp_cmd"]
                                                            if c in need]).to_pandas()
        d["attack_cat"] = (d["attack_cat"].astype(str).str.strip()
                           .replace({"Backdoors": "Backdoor", "None": "Normal", "nan": "Normal", "": "Normal"}))
        if "ct_ftp_cmd" in d:
            d["ct_ftp_cmd"] = pd.to_numeric(d["ct_ftp_cmd"].astype(str).str.strip(), errors="coerce")
        for c in CATS:
            d[c] = d[c].astype(str).str.strip()
        d["is_train"] = pd.to_datetime(d.pop("Stime"), unit="s").dt.month.eq(1)  # January session = train
        for c in d.columns:
            if c not in CATS + ["attack_cat", "label", "is_train"]:
                d[c] = d[c].astype("float32").fillna(0)
        d["label"] = d["label"].astype("int8")
        for c in CATS + ["attack_cat"]:
            d[c] = d[c].astype("category")
        d = d.drop_duplicates()
        normal = d.index[d["label"] == 0]
        drop = normal.difference(pd.Index(np.random.default_rng(7).choice(
            normal, size=int(len(normal) * normal_frac), replace=False)))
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

    tr = df["is_train"].to_numpy()
    y = df["label"].to_numpy()
    cat = df["attack_cat"].astype(str).to_numpy()
    num_cols = [c for c in df.columns if c not in CATS + ["attack_cat", "label", "is_train"]]
    features = list(num_cols)
    blocks = [np.log1p(df[num_cols].clip(lower=0).to_numpy(dtype="float32"))]
    vocab = {}
    for c in CATS:
        top = pd.Series(df.loc[tr, c]).value_counts().index[:15]
        s = df[c].astype(str).where(df[c].isin(top), "other")
        dummies = pd.get_dummies(s, dtype="float32")
        vocab[c] = [str(v) for v in dummies.columns]
        features += [f"{c}_{v}" for v in dummies.columns]
        blocks.append(dummies.to_numpy())
    del df
    gc.collect()
    X = np.hstack(blocks)
    del blocks
    gc.collect()
    mu = X[tr].mean(0)
    sd = X[tr].std(0) + 1e-6
    X -= mu
    X /= sd
    out = dict(X_train=X[tr], X_test=X[~tr], y_train=y[tr], y_test=y[~tr],
               cat_train=cat[tr], cat_test=cat[~tr], features=features,
               encoding=dict(num_cols=num_cols, vocab=vocab, mu=mu, sd=sd))
    del X
    gc.collect()
    log(f"setup B: train {out['X_train'].shape}, test {out['X_test'].shape}")
    return out


def load(setup):
    """A = official split, A_clean = A minus test rows also in training,
    B = time-based split, B_nottl = B without the TTL features,
    B_portable = B on only the PORTABLE features (pcap-reproducible, see lab/)."""
    if setup.startswith("A"):
        return load_setup_a(clean=(setup == "A_clean"))
    if setup == "B_portable":
        return load_setup_b(drop_ttl=True, features=PORTABLE)
    return load_setup_b(drop_ttl=(setup == "B_nottl"))


def encode_b(df, enc):
    """Encode a raw flow DataFrame (PORTABLE columns + proto/service/state) exactly as
    load_setup_b encoded its training data: log1p, top-15 one-hot with 'other', then (x-mu)/sd."""
    blocks = [np.log1p(df[enc["num_cols"]].clip(lower=0).to_numpy(dtype="float32"))]
    for c in CATS:
        vals = df[c].astype(str).str.strip()
        known = [v for v in enc["vocab"][c] if v != "other"]
        s = vals.where(vals.isin(known), "other")
        blocks.append(np.stack([(s == v).to_numpy(dtype="float32") for v in enc["vocab"][c]], axis=1))
    X = np.hstack(blocks)
    return ((X - enc["mu"]) / enc["sd"]).astype("float32")


def split_rows(y, seed=42, det_rows=None, val_frac=0.15):
    """Three disjoint subsets of the training rows.

    det: normal rows only, train the autoencoder / Isolation Forest
         (half the normals in setup A, `det_rows` normals in setup B)
    val: val_frac of the remaining rows (normals and attacks), only for thresholds
    clf: everything else, trains the supervised models
    """
    rng = np.random.default_rng(seed)
    normal = np.where(y == 0)[0]
    n_det = len(normal) // 2 if det_rows is None else min(det_rows, len(normal) // 2)
    det = np.zeros(len(y), bool)
    det[rng.choice(normal, size=n_det, replace=False)] = True
    rest = np.where(~det)[0]
    val = np.zeros(len(y), bool)
    val[rng.choice(rest, size=int(len(rest) * val_frac), replace=False)] = True
    clf = ~det & ~val
    return det, val, clf


# ---------------------------------------------------------------- models
def make_xgb(seed, n_estimators=300, **kw):
    return xgb.XGBClassifier(n_estimators=n_estimators, max_depth=8, learning_rate=0.1, subsample=0.8,
                             colsample_bytree=0.8, tree_method="hist", n_jobs=8, random_state=seed, **kw)


class AE(nn.Module):
    """Denoising autoencoder d -> 96 -> 48 -> 12 -> 48 -> 96 -> d."""

    def __init__(self, d, z=12):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(d, 96), nn.ReLU(), nn.Linear(96, 48), nn.ReLU(), nn.Linear(48, z))
        self.dec = nn.Sequential(nn.Linear(z, 48), nn.ReLU(), nn.Linear(48, 96), nn.ReLU(), nn.Linear(96, d))

    def forward(self, x):
        z = self.enc(x)
        return self.dec(z), z


def train_ae(X, seed, epochs, batch):
    torch.manual_seed(seed)
    ae = AE(X.shape[1])
    opt = torch.optim.Adam(ae.parameters(), lr=1e-3)
    Xa = torch.from_numpy(X)
    for _ in range(epochs):
        perm = torch.randperm(len(Xa))
        for i in range(0, len(Xa), batch):
            xb = Xa[perm[i:i + batch]]
            rec, _ = ae(xb + 0.1 * torch.randn_like(xb))
            loss = ((rec - xb) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    return ae.eval()


@torch.no_grad()
def ae_outputs(ae, X, bs=100_000):
    """(anomaly score, AE feature block [z | per-feature log errors | log total error])."""
    d = X.shape[1]
    score = np.empty(len(X), dtype="float32")
    feats = np.empty((len(X), 12 + d + 1), dtype="float32")
    for i in range(0, len(X), bs):
        Xt = torch.from_numpy(X[i:i + bs])
        rec, z = ae(Xt)
        pf = (rec - Xt) ** 2
        tot = pf.mean(1)
        score[i:i + bs] = tot.numpy()
        feats[i:i + bs] = np.hstack([z.numpy(), np.log1p(pf.numpy()), np.log1p(tot.numpy())[:, None]])
    return score, feats


def ae_feature_names(features):
    return [f"ae_z{i}" for i in range(12)] + [f"ae_err_{f}" for f in features] + ["ae_err_total"]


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


# ---------------------------------------------------------------- scoring
def threshold(normal_scores, budget):
    """Score above which `budget` of these normal flows lie."""
    return float(np.quantile(normal_scores, 1 - budget))


def evaluate(alarm_val_fn, alarm_test_fn, positives, test_normal):
    """Recall on `positives` and actual false-alarm rate on normal test flows, for both conventions.

    alarm_*_fn(budget) -> boolean alarms on the test set using val / oracle thresholds.
    """
    out = {}
    for b in BUDGETS:
        tag = f"{int(b * 100)}pct"
        for conv, fn in (("val", alarm_val_fn), ("oracle", alarm_test_fn)):
            a = fn(b)
            out[f"{conv}_recall@{tag}"] = round(float(a[positives].mean()), 4)
            out[f"{conv}_fa@{tag}"] = round(float(a[test_normal].mean()), 4)
    return out


def single_alarms(s_val_normal, s_test, test_normal):
    """Alarm functions for a single score (val and oracle thresholds)."""
    return (lambda b: s_test > threshold(s_val_normal, b),
            lambda b: s_test > threshold(s_test[test_normal], b))


def or_thresholds(a_ref, b_ref, budget, share):
    """Thresholds (ta, tb) for 'alarm if a > ta or b > tb' on reference normal scores.

    Model a gets `share` of the budget and b gets the rest; both per-model budgets
    are scaled by one factor, found by bisection, so that the combined false-alarm
    rate on the reference normals equals `budget`.
    """
    lo, hi = 0.0, 1.0 / max(share, 1 - share)
    for _ in range(40):
        c = (lo + hi) / 2
        ta = np.quantile(a_ref, 1 - min(c * share * budget, 1.0))
        tb = np.quantile(b_ref, 1 - min(c * (1 - share) * budget, 1.0))
        fa = np.mean((a_ref > ta) | (b_ref > tb))
        lo, hi = (c, hi) if fa < budget else (lo, c)
    c = lo
    return (float(np.quantile(a_ref, 1 - c * share * budget)),
            float(np.quantile(b_ref, 1 - c * (1 - share) * budget)))


def or_alarms(a_val, b_val, a_test, b_test, test_normal, share):
    """Alarm functions for the OR rule, plus the per-alarm source (1 = a only, 2 = b only, 3 = both)."""
    def make(a_ref, b_ref):
        def fn(budget, return_source=False):
            ta, tb = or_thresholds(a_ref, b_ref, budget, share)
            hit_a, hit_b = a_test > ta, b_test > tb
            return (hit_a | hit_b, hit_a.astype("int8") + 2 * hit_b.astype("int8")) if return_source else hit_a | hit_b
        return fn
    return make(a_val, b_val), make(a_test[test_normal], b_test[test_normal])


def auc_scores(s, y):
    return {"roc_auc": round(float(roc_auc_score(y, s)), 4), "pr_auc": round(float(average_precision_score(y, s)), 4)}


def summarize(rows):
    """List of {model: {metric: value}} per seed -> {model: {metric: {mean, std}}}."""
    out = {}
    for model in rows[0]:
        out[model] = {}
        for metric in rows[0][model]:
            vals = [r[model][metric] for r in rows]
            out[model][metric] = {"mean": round(float(np.mean(vals)), 4), "std": round(float(np.std(vals)), 4)}
    return out
