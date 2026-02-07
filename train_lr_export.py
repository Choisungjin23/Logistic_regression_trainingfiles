#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score


CSV_PATH = "occ_dataset/occl_edge_dataset.csv"
EXPORT_JSON_PATH = "learningdone/occl_lr_model.json"

# split settings
RANDOM_TEST_SIZE = 0.2
RANDOM_SEED = 0

# LR settings (robust defaults)
LR_C = 1.0
LR_MAX_ITER = 2000


def load_labeled_df(csv_path: str) -> pd.DataFrame:
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"CSV not found: {csv_path}")

    df = pd.read_csv(csv_path)
    # label 0/1 only (drop DEL, -1, empty)
    df = df[df["label"].isin([0, 1, "0", "1"])].copy()
    df["label"] = df["label"].astype(int)
    return df


def get_feature_cols(df: pd.DataFrame):
    drop_cols = ["sample_id", "label"]
    cols = [c for c in df.columns if c not in drop_cols]
    # keep numeric only (safety)
    numeric_cols = []
    for c in cols:
        try:
            df[c].astype(np.float32)
            numeric_cols.append(c)
        except Exception:
            pass
    return numeric_cols


def sigmoid(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, -60, 60)
    return 1.0 / (1.0 + np.exp(-x))


def eval_with_threshold(y_true, y_proba, thr: float, title: str):
    y_pred = (y_proba >= thr).astype(int)
    print(f"\n=== {title} (thr={thr:.3f}) ===")
    print(classification_report(y_true, y_pred, digits=3))
    print("Confusion matrix:")
    print(confusion_matrix(y_true, y_pred))
    try:
        auc = roc_auc_score(y_true, y_proba)
        print(f"ROC-AUC = {auc:.3f}")
    except Exception as e:
        print("[WARN] ROC-AUC failed:", e)


def main():
    df = load_labeled_df(CSV_PATH)
    print(f"[INFO] Loaded labeled rows: {len(df)}")

    feature_cols = get_feature_cols(df)
    print("[INFO] Feature columns:")
    for c in feature_cols:
        print("  ", c)

    X = df[feature_cols].values.astype(np.float32)
    y = df["label"].values.astype(np.int64)

    # ----- Model: Standardize + LogisticRegression -----
    # class_weight balanced is usually good when positives are rare
    pipe = Pipeline([
        ("scaler", StandardScaler(with_mean=True, with_std=True)),
        ("lr", LogisticRegression(
            C=LR_C,
            max_iter=LR_MAX_ITER,
            class_weight="balanced",
            solver="lbfgs",
        ))
    ])

    # ==========================================================
    # (A) RANDOM SPLIT EVAL (80/20)
    # ==========================================================
    from sklearn.model_selection import train_test_split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=RANDOM_TEST_SIZE,
        random_state=RANDOM_SEED,
        stratify=y
    )

    print(f"\n[INFO] Random split: train={len(y_train)}, test={len(y_test)}")
    print(f"[INFO] Train pos ratio={y_train.mean():.3f}, Test pos ratio={y_test.mean():.3f}")

    print("[INFO] Training LR (random split)...")
    pipe.fit(X_train, y_train)

    # proba on random test
    y_proba_test = pipe.predict_proba(X_test)[:, 1]
    # 기본 threshold=0.5 평가 (참고용)
    eval_with_threshold(y_test, y_proba_test, 0.5, "Random split test")

    # ==========================================================
    # (B) BLOCK SPLIT EVAL (sample_id/order 기반)
    # ==========================================================
    df_sorted = df.sort_values("sample_id").reset_index(drop=True)
    Xb = df_sorted[feature_cols].values.astype(np.float32)
    yb = df_sorted["label"].values.astype(np.int64)

    n = len(df_sorted)
    split = int(n * (1.0 - RANDOM_TEST_SIZE))
    Xb_train, Xb_test = Xb[:split], Xb[split:]
    yb_train, yb_test = yb[:split], yb[split:]

    print(f"\n[INFO] Block split: train=0..{split-1}, test={split}..{n-1}")
    print(f"[INFO] Train pos ratio={yb_train.mean():.3f}, Test pos ratio={yb_test.mean():.3f}")

    print("[INFO] Training LR (block split)...")
    pipe.fit(Xb_train, yb_train)

    yb_proba_test = pipe.predict_proba(Xb_test)[:, 1]
    eval_with_threshold(yb_test, yb_proba_test, 0.5, "Block split test")

    # ==========================================================
    # (C) EXPORT (C++에서 쓰도록)
    #  - scaler mean/std
    #  - lr coef/intercept
    #  - feature order
    # ==========================================================
    scaler: StandardScaler = pipe.named_steps["scaler"]
    lr: LogisticRegression = pipe.named_steps["lr"]

    export = {
        "feature_cols": feature_cols,
        "scaler_mean": scaler.mean_.tolist(),
        "scaler_std": scaler.scale_.tolist(),
        # sklearn logistic regression uses decision = w·x + b
        "coef": lr.coef_.reshape(-1).tolist(),
        "intercept": float(lr.intercept_.reshape(-1)[0]),
        # default threshold suggestion (you’ll override using sweep results)
        "default_threshold": 0.5
    }

    os.makedirs(os.path.dirname(EXPORT_JSON_PATH), exist_ok=True)
    with open(EXPORT_JSON_PATH, "w") as f:
        json.dump(export, f, indent=2)

    print(f"\n[DONE] Exported LR model to: {EXPORT_JSON_PATH}")
    print("[INFO] Next: run sweep_threshold_lr.py to choose your best threshold (e.g., FN vs FP goal).")




 # ==========================================================
    # (D) VISUALIZATION 1: LR coefficient bar chart
    # ==========================================================
    lr = pipe.named_steps["lr"]
    coef = lr.coef_.reshape(-1)

    idx = np.argsort(np.abs(coef))[::-1]
    coef_sorted = coef[idx]
    feat_sorted = [feature_cols[i] for i in idx]

    plt.figure(figsize=(9, 4))
    colors = ["red" if c > 0 else "blue" for c in coef_sorted]
    plt.bar(range(len(coef_sorted)), coef_sorted, color=colors)
    plt.xticks(range(len(coef_sorted)), feat_sorted, rotation=45, ha="right")
    plt.axhline(0, color="black", linewidth=0.8)
    plt.title("Logistic Regression Coefficients")
    plt.tight_layout()
    plt.show()

    # ==========================================================
    # (E) VISUALIZATION 2: Probability histogram
    # ==========================================================
    plt.figure(figsize=(7, 4))
    plt.hist(yb_proba_test[yb_test == 0], bins=30, alpha=0.6, label="label=0")
    plt.hist(yb_proba_test[yb_test == 1], bins=30, alpha=0.6, label="label=1")
    plt.axvline(0.35, color="red", linestyle="--", label="threshold=0.35")
    plt.legend()
    plt.tight_layout()
    plt.show()

    # ==========================================================
    # (F) ROC curve  ← 🔥 여기 중요
    # ==========================================================
    from sklearn.metrics import roc_curve

    fpr, tpr, _ = roc_curve(yb_test, yb_proba_test)

    plt.figure(figsize=(5, 5))
    plt.plot(fpr, tpr, label="LR ROC")
    plt.plot([0, 1], [0, 1], "k--")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve (Block split)")
    plt.legend()
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    main()
