#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix

CSV_PATH = "occ_dataset/occl_edge_dataset.csv"

TEST_RATIO = 0.2
LR_C = 1.0
LR_MAX_ITER = 2000


def load_labeled_df(csv_path: str) -> pd.DataFrame:
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"CSV not found: {csv_path}")
    df = pd.read_csv(csv_path)
    df = df[df["label"].isin([0, 1, "0", "1"])].copy()
    df["label"] = df["label"].astype(int)
    return df


def get_feature_cols(df: pd.DataFrame):
    drop_cols = ["sample_id", "label"]
    cols = [c for c in df.columns if c not in drop_cols]
    numeric_cols = []
    for c in cols:
        try:
            df[c].astype(np.float32)
            numeric_cols.append(c)
        except Exception:
            pass
    return numeric_cols


def precision_recall_f1(tp, fp, fn):
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec  = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1   = (2*prec*rec)/(prec+rec) if (prec+rec) > 0 else 0.0
    return prec, rec, f1


def main():
    df = load_labeled_df(CSV_PATH)
    df = df.sort_values("sample_id").reset_index(drop=True)

    feature_cols = get_feature_cols(df)
    X = df[feature_cols].values.astype(np.float32)
    y = df["label"].values.astype(np.int64)

    n = len(df)
    split = int(n * (1.0 - TEST_RATIO))
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("lr", LogisticRegression(
            C=LR_C,
            max_iter=LR_MAX_ITER,
            class_weight="balanced",
            solver="lbfgs",
        ))
    ])

    print(f"[INFO] Block split train={len(y_train)}, test={len(y_test)}")
    print(f"[INFO] Train pos ratio={y_train.mean():.3f}, Test pos ratio={y_test.mean():.3f}")
    print("[INFO] Training LR...")
    pipe.fit(X_train, y_train)

    proba = pipe.predict_proba(X_test)[:, 1]

    print("\n[INFO] threshold sweep (pos=1=occlusion)")
    print("thr   prec1  rec1   f1_1   FP  FN  TP  TN")

    best_thr = None
    best_f1 = -1.0

    for thr in np.arange(0.05, 0.951, 0.05):
        pred = (proba >= thr).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()
        prec1, rec1, f1_1 = precision_recall_f1(tp, fp, fn)

        print(f"{thr:0.2f}  {prec1:0.3f}  {rec1:0.3f}  {f1_1:0.3f}  {fp:3d} {fn:3d} {tp:3d} {tn:3d}")

        if f1_1 > best_f1:
            best_f1 = f1_1
            best_thr = float(thr)

    print(f"\n[DONE] Best F1 for class1 = {best_f1:.3f} at threshold={best_thr:.2f}")
    print("Tip) FN(놓침)을 더 줄이고 싶으면 threshold를 더 낮추고, FP(오경보)를 줄이고 싶으면 더 올려.")


if __name__ == "__main__":
    main()
