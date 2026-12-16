"""Train the collision-risk model on the ESA Kelvins Collision Avoidance dataset."""
import io
import json
import os
import urllib.request
import zipfile

import joblib
import numpy as np
import pandas as pd
from xgboost import XGBClassifier

HIGH = -6.0  # log10(collision probability) at or above this = high risk
URL = ("https://zenodo.org/records/4463683/files/"
       "Collision%20Avoidance%20Challenge%20-%20Dataset.zip?download=1")


def find_train_csv(zf):
    """Find train_data.csv, also inside zip files nested in the zip."""
    for n in zf.namelist():
        low = n.lower()
        if low.endswith("train_data.csv"):
            return zf, n
        if low.endswith(".zip"):
            found = find_train_csv(zipfile.ZipFile(io.BytesIO(zf.read(n))))
            if found:
                return found
    return None


def get_data():
    """Download train_data.csv from Zenodo if it is not already here (~221 MB)."""
    if os.path.exists("train_data.csv"):
        return
    print("Downloading dataset from Zenodo, please wait...")
    urllib.request.urlretrieve(URL, "data.zip")
    found = find_train_csv(zipfile.ZipFile("data.zip"))
    if not found:
        raise RuntimeError("train_data.csv not found inside data.zip")
    open("train_data.csv", "wb").write(found[0].read(found[1]))


def build_features(df):
    """One row per event from messages received >= 2 days before closest approach."""
    df = df.sort_values(["event_id", "time_to_tca"], ascending=[True, False])
    g = df[df.time_to_tca >= 2].groupby("event_id")
    X = g.tail(1).set_index("event_id").select_dtypes("number")
    X["n_messages"] = g.size()
    X["risk_change"] = X["risk"] - g.head(1).set_index("event_id")["risk"]
    X["risk_max"] = g["risk"].max()
    X = X.replace([np.inf, -np.inf], np.nan).astype("float64")
    return X.mask(X.abs() > 1e30)  # real data has inf and absurdly large values


def build_events(df):
    """Training table: features plus the final risk (only complete events)."""
    X = build_features(df)
    df = df.sort_values(["event_id", "time_to_tca"], ascending=[True, False])
    final = df.groupby("event_id").tail(1).set_index("event_id")
    ok = final.index[(final.time_to_tca < 1) & np.isfinite(final["risk"])]
    ids = X.index.intersection(ok)
    return X.loc[ids], final.loc[ids, "risk"]


def stratified_split(y, test_size=0.2, seed=42):
    rng = np.random.default_rng(seed)
    test = []
    for flag in (True, False):
        ids = y.index[(y >= HIGH) == flag].to_numpy().copy()
        rng.shuffle(ids)
        test += list(ids[: int(len(ids) * test_size)])
    test = pd.Index(test)
    return y.index.difference(test), test


def avg_precision(t, score):
    """Area under the precision-recall curve (threshold-free)."""
    order = np.argsort(-score, kind="stable")
    t = t[order]
    tp = np.cumsum(t)
    prec = tp / np.arange(1, len(t) + 1)
    return float((prec * t).sum() / max(t.sum(), 1))


def evaluate(y, flag, score):
    t, p = (y >= HIGH).to_numpy(), np.asarray(flag, dtype=bool)
    tp, fp = int((t & p).sum()), int((~t & p).sum())
    fn, tn = int((t & ~p).sum()), int((~t & ~p).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f2 = 5 * prec * rec / (4 * prec + rec) if prec + rec else 0.0
    return dict(precision=prec, recall=rec, f2=f2, ap=avg_precision(t, np.asarray(score)),
                tp=tp, fp=fp, fn=fn, tn=tn)


def best_threshold(y, proba):
    """Probability threshold that maximises F2 on validation data."""
    best, thr = -1, 0.5
    for t in np.linspace(0.02, 0.95, 94):
        f2 = evaluate(y, proba >= t, proba)["f2"]
        if f2 > best:
            best, thr = f2, float(t)
    return thr


def make_folds(y, k=5, seed=42):
    """Stratified fold id (0..k-1) for every event."""
    rng = np.random.default_rng(seed)
    fold = pd.Series(0, index=y.index)
    for flag in (True, False):
        ids = y.index[(y >= HIGH) == flag].to_numpy().copy()
        rng.shuffle(ids)
        for f, part in enumerate(np.array_split(ids, k)):
            fold[part] = f
    return fold


def new_model(pos, n):
    return XGBClassifier(n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.8,
                         colsample_bytree=0.8, scale_pos_weight=(n - pos) / max(pos, 1),
                         eval_metric="aucpr", random_state=42)


def fit_cv(X, y, fold, cols, K):
    """Cross-validated probabilities/flags for a model that uses the given columns."""
    proba = pd.Series(0.0, index=y.index)
    flag = pd.Series(False, index=y.index)
    thrs, parts = [], []
    for k in range(K):
        te = fold.index[fold == k]
        tr_all = fold.index[fold != k]
        tr, va = stratified_split(y[tr_all], 0.2, seed=7 + k)  # validation slice for the threshold
        m = new_model(int((y[tr] >= HIGH).sum()), len(tr))
        m.fit(X.loc[tr, cols], (y[tr] >= HIGH).astype(int))
        thr = best_threshold(y[va], pd.Series(m.predict_proba(X.loc[va, cols])[:, 1], index=va))
        proba[te] = m.predict_proba(X.loc[te, cols])[:, 1]
        flag[te] = proba[te] >= thr
        thrs.append(thr)
        parts.append((te, thr))
    return proba, flag, float(np.median(thrs)), parts


if __name__ == "__main__":
    K = 5
    get_data()
    df = pd.read_csv("train_data.csv")
    X, y = build_events(df)
    fold = make_folds(y, K)
    base = X["risk"]
    label = (y >= HIGH).astype(int)

    final = new_model(int(label.sum()), len(y))  # full model: explanations and batch scoring
    final.fit(X, label)
    imp = pd.Series(final.feature_importances_, index=X.columns)
    feats = list(imp.sort_values(ascending=False).head(8).index)  # inputs for the compact form model

    proba, flag, thr, parts = fit_cv(X, y, fold, list(X.columns), K)
    proba_c, flag_c, thr_c, _ = fit_cv(X, y, fold, feats, K)
    rows = []
    for k, (te, _) in enumerate(parts):
        b, x = evaluate(y[te], base[te] >= HIGH, base[te]), evaluate(y[te], flag[te], proba[te])
        rows.append(dict(fold=k + 1, high_risk=int((y[te] >= HIGH).sum()), base_f2=b["f2"],
                         xgb_f2=x["f2"], base_ap=b["ap"], xgb_ap=x["ap"]))
    results = {"baseline": evaluate(y, base >= HIGH, base),
               "xgboost": evaluate(y, flag, proba),
               "compact": evaluate(y, flag_c, proba_c)}
    print(f"events={len(X)} high-risk={(y >= HIGH).sum()} median threshold={thr:.2f}")
    for k, v in results.items():
        print(f"{k:9s} precision={v['precision']:.2f} recall={v['recall']:.2f} "
              f"F2={v['f2']:.2f} avg_precision={v['ap']:.2f}")
    per_fold = pd.DataFrame(rows)
    print(per_fold.round(2).to_string(index=False))

    compact = new_model(int(label.sum()), len(y))
    compact.fit(X[feats], label)
    hist = df[df.event_id.isin(y.index) & (df.time_to_tca >= 2)]
    ids = list(y.index[y >= HIGH][:5]) + list(y.index[y < HIGH][:20])
    example = df[df.event_id.isin(ids) & (df.time_to_tca >= 2)]
    example.to_csv("example_upload.csv", index=False)
    joblib.dump({
        "model": final, "columns": list(X.columns), "X": X, "y": y, "proba": proba,
        "flag": flag, "baseline": base, "per_fold": per_fold, "metrics": results, "thr": thr,
        "history": hist[["event_id", "time_to_tca", "risk"]],
        "importance": imp,
        "compact": compact, "feats": feats, "thr_c": thr_c,
        "defaults": X[feats].median(),
        "bounds": X[feats].quantile([0.01, 0.99]),
        "example": example,
        "meta": {"events": len(X), "high": int(label.sum()), "folds": K},
    }, "model.joblib", compress=3)
    json.dump(results, open("metrics.json", "w"), indent=2)
    print("Saved model.joblib and metrics.json")
