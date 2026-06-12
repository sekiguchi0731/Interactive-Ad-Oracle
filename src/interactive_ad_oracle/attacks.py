from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from .config import ExperimentConfig
from .disclosure import Disclosure
from .metrics import classification_metrics, sigmoid


def split_masks(users: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    split = users["split"].to_numpy()
    return split == "train", split == "calibration", split == "eval"


def bayesian_scores(config: ExperimentConfig, disclosure: Disclosure, users: pd.DataFrame, prefix: int) -> tuple[np.ndarray, np.ndarray]:
    labels = users[config.target_label].to_numpy(dtype=int)
    _, calibration_mask, eval_mask = split_masks(users)
    y_cal = labels[calibration_mask]
    y_eval = labels[eval_mask]
    visible = disclosure.visible[:, :prefix]
    prior = np.clip(float(np.mean(y_cal)), 1e-6, 1.0 - 1e-6)
    if disclosure.name == "aggregate" or visible.shape[1] == 0:
        return y_eval, np.full(len(y_eval), prior, dtype=float)
    z_cal = visible[calibration_mask].astype(float)
    n1 = max(int(np.sum(y_cal == 1)), 1)
    n0 = max(int(np.sum(y_cal == 0)), 1)
    smooth = config.smoothing
    p1 = (z_cal[y_cal == 1].sum(axis=0) + smooth) / (n1 + 2.0 * smooth)
    p0 = (z_cal[y_cal == 0].sum(axis=0) + smooth) / (n0 + 2.0 * smooth)
    p1 = np.clip(p1, 1e-5, 1.0 - 1e-5)
    p0 = np.clip(p0, 1e-5, 1.0 - 1e-5)
    z_eval = visible[eval_mask].astype(float)
    log_prior = np.log(prior / (1.0 - prior))
    pos = np.log(p1 / p0)
    neg = np.log((1.0 - p1) / (1.0 - p0))
    log_odds = log_prior + z_eval @ pos + (1.0 - z_eval) @ neg
    return y_eval, sigmoid(log_odds)


def supervised_scores(config: ExperimentConfig, disclosure: Disclosure, users: pd.DataFrame, prefix: int) -> tuple[np.ndarray, np.ndarray]:
    labels = users[config.target_label].to_numpy(dtype=int)
    train_mask, _, eval_mask = split_masks(users)
    y_train = labels[train_mask]
    y_eval = labels[eval_mask]
    prior = np.clip(float(np.mean(y_train)), 1e-6, 1.0 - 1e-6)
    if disclosure.name == "aggregate" or prefix == 0 or len(np.unique(y_train)) < 2:
        return y_eval, np.full(len(y_eval), prior, dtype=float)
    x_train = disclosure.visible[train_mask, :prefix].astype(float)
    x_eval = disclosure.visible[eval_mask, :prefix].astype(float)
    if float(x_train.sum()) == 0.0:
        return y_eval, np.full(len(y_eval), prior, dtype=float)
    model = LogisticRegression(max_iter=1000, solver="liblinear", class_weight="balanced")
    model.fit(x_train, y_train)
    scores = model.predict_proba(x_eval)[:, 1]
    return y_eval, scores


def evaluate_bayesian_prefixes(config: ExperimentConfig, disclosure: Disclosure, users: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for prefix in config.campaign_prefixes:
        y, scores = bayesian_scores(config, disclosure, users, prefix)
        metrics = classification_metrics(y, scores, config.confidence_threshold)
        metrics.update({"attack": "bayesian", "campaigns_queried": prefix, "disclosure": disclosure.name})
        rows.append(metrics)
    return pd.DataFrame(rows)


def evaluate_supervised_final(config: ExperimentConfig, disclosure: Disclosure, users: pd.DataFrame) -> dict[str, float]:
    y, scores = supervised_scores(config, disclosure, users, config.campaign_count)
    metrics = classification_metrics(y, scores, config.confidence_threshold)
    metrics.update({"attack": "supervised", "campaigns_queried": config.campaign_count, "disclosure": disclosure.name})
    return metrics
