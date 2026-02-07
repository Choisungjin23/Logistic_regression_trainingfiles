#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import json
import numpy as np
import pandas as pd

MODEL_JSON = "learningdone/occl_lr_model.json"
CSV_IN = "occ_dataset/occl_edge_dataset.csv"
CSV_OUT = "occ_dataset/predicted_occlusion_lr.csv"

THRESHOLD = 0.35  # 네가 sweep에서 고른 값으로 바꾸기


def sigmoid(x):
    x = np.clip(x, -60, 60)
    return 1.0 / (1.0 + np.exp(-x))


def main():
    if not os.path.exists(MODEL_JSON):
        raise FileNotFoundError(f"Model json not found: {MODEL_JSON}")

    with open(MODEL_JSON, "r") as f:
        m = json.load(f)

    feat_cols = m["feature_cols"]
    mean = np.array(m["scaler_mean"], dtype=np.float32)
    std  = np.array(m["scaler_std"], dtype=np.float32)
    w    = np.array(m["coef"], dtype=np.float32)
    b    = float(m["intercept"])

    df = pd.read_csv(CSV_IN)
    # feature missing check
    for c in feat_cols:
        if c not in df.columns:
            raise KeyError(f"Missing feature column in CSV: {c}")

    X = df[feat_cols].values.astype(np.float32)
    Xz = (X - mean) / (std + 1e-12)

    logits = Xz.dot(w) + b
    proba = sigmoid(logits)
    pred = (proba >= THRESHOLD).astype(int)

    out = df.copy()
    out["ml_proba"] = proba
    out["ml_pred"] = pred
    out.to_csv(CSV_OUT, index=False)

    print(f"[DONE] Saved predictions to: {CSV_OUT}")


if __name__ == "__main__":
    main()
