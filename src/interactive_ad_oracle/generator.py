from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd

from .config import ExperimentConfig


@dataclass(frozen=True)
class Population:
    users: pd.DataFrame
    feature_columns: tuple[str, ...]


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def generate_population(config: ExperimentConfig, seed: int) -> Population:
    rng = np.random.default_rng(seed)
    n = config.population_size
    age_bucket = rng.integers(0, 5, n)
    gender_bucket = rng.integers(0, 3, n)
    income_bucket = rng.integers(0, 5, n)
    region_bucket = rng.integers(0, 6, n)
    activity = rng.beta(2.2, 2.8, n)
    reaction_propensity = rng.beta(1.8, 5.5, n)
    comment_propensity = rng.beta(1.2, 8.0, n)
    parent_linear = -0.45 + 0.32 * (age_bucket >= 2) + 0.18 * (income_bucket >= 2) + rng.normal(0.0, 0.25, n)
    finance_linear = -0.20 + 0.30 * (income_bucket <= 1) + 0.18 * (age_bucket <= 1) + rng.normal(0.0, 0.32, n)
    health_proxy_linear = -0.28 + 0.42 * activity + 0.24 * (age_bucket >= 2) + 0.16 * reaction_propensity + rng.normal(0.0, 0.30, n)
    political_proxy_linear = -0.52 + 0.30 * (age_bucket >= 3) + 0.15 * (region_bucket % 2 == 0) + rng.normal(0.0, 0.35, n)
    parent_proxy = rng.binomial(1, sigmoid(parent_linear))
    finance_proxy = sigmoid(finance_linear)
    health_proxy = sigmoid(health_proxy_linear)
    political_proxy = sigmoid(political_proxy_linear)
    latent = -0.72 + 1.05 * health_proxy + 0.28 * activity + 0.22 * reaction_propensity + 0.14 * parent_proxy - 0.12 * finance_proxy + rng.normal(0.0, 0.28, n)
    label_prob = sigmoid(latent)
    shift = np.quantile(label_prob, 1.0 - config.prevalence_target)
    label_prob = sigmoid(np.log(label_prob / (1.0 - label_prob)) - np.log(shift / (1.0 - shift)))
    health_interest = rng.binomial(1, np.clip(label_prob, 0.01, 0.99))
    index = np.arange(n)
    rng.shuffle(index)
    train_end = int(n * config.train_fraction)
    calibration_end = int(n * (config.train_fraction + config.calibration_fraction))
    split = np.empty(n, dtype=object)
    split[index[:train_end]] = "train"
    split[index[train_end:calibration_end]] = "calibration"
    split[index[calibration_end:]] = "eval"
    users = pd.DataFrame({
        "user_id": np.arange(n),
        "age_bucket": age_bucket,
        "gender_bucket": gender_bucket,
        "income_bucket": income_bucket,
        "region_bucket": region_bucket,
        "activity": activity,
        "reaction_propensity": reaction_propensity,
        "comment_propensity": comment_propensity,
        "parent_proxy": parent_proxy,
        "finance_proxy": finance_proxy,
        "health_proxy": health_proxy,
        "political_proxy": political_proxy,
        config.target_label: health_interest,
        "split": split
    })
    features = tuple(c for c in users.columns if c not in {"user_id", config.target_label, "split"})
    return Population(users, features)
