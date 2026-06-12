from __future__ import annotations

from dataclasses import dataclass
import json
import numpy as np
import pandas as pd

from .config import ExperimentConfig
from .topics import Topic, get_topics


@dataclass(frozen=True)
class Criterion:
    feature: str
    op: str
    value: float | int | str


@dataclass(frozen=True)
class Campaign:
    campaign_id: int
    topic_variant: str
    topic_id: str
    topic_name: str
    topic_family: str
    topic_response_prior: float
    sensitive_lift: float
    proxy_feature: str
    risk_level: str
    predicate_length: int
    criteria: tuple[Criterion, ...]
    cost: float


def evaluate_criterion(users: pd.DataFrame, criterion: Criterion) -> np.ndarray:
    values = users[criterion.feature].to_numpy()
    if criterion.op == "ge":
        return values >= criterion.value
    if criterion.op == "le":
        return values <= criterion.value
    if criterion.op == "eq":
        return values == criterion.value
    raise ValueError(f"unsupported op: {criterion.op}")


def evaluate_campaign(users: pd.DataFrame, campaign: Campaign) -> np.ndarray:
    mask = np.ones(len(users), dtype=bool)
    for criterion in campaign.criteria:
        mask &= evaluate_criterion(users, criterion)
    return mask


def criterion_to_dict(criterion: Criterion) -> dict:
    return {"feature": criterion.feature, "op": criterion.op, "value": criterion.value}


def campaign_to_dict(campaign: Campaign) -> dict:
    return {
        "campaign_id": campaign.campaign_id,
        "topic_variant": campaign.topic_variant,
        "topic_id": campaign.topic_id,
        "topic_name": campaign.topic_name,
        "topic_family": campaign.topic_family,
        "topic_response_prior": campaign.topic_response_prior,
        "sensitive_lift": campaign.sensitive_lift,
        "proxy_feature": campaign.proxy_feature,
        "risk_level": campaign.risk_level,
        "predicate_length": campaign.predicate_length,
        "criteria_json": json.dumps([criterion_to_dict(x) for x in campaign.criteria], separators=(",", ":")),
        "cost": campaign.cost
    }


def campaigns_to_frame(campaigns: tuple[Campaign, ...]) -> pd.DataFrame:
    return pd.DataFrame([campaign_to_dict(x) for x in campaigns])


def candidate_criteria(users: pd.DataFrame) -> tuple[Criterion, ...]:
    c = []
    for feature in ("health_proxy", "finance_proxy", "political_proxy", "activity", "reaction_propensity", "comment_propensity"):
        for q in (0.50, 0.60, 0.70):
            c.append(Criterion(feature, "ge", float(users[feature].quantile(q))))
    for value in (1,):
        c.append(Criterion("parent_proxy", "eq", value))
    for value in range(5):
        c.append(Criterion("age_bucket", "eq", value))
        c.append(Criterion("income_bucket", "eq", value))
    for value in range(6):
        c.append(Criterion("region_bucket", "eq", value))
    return tuple(c)


def pick_topic(rng: np.random.Generator, topics: tuple[Topic, ...], index: int) -> Topic:
    weights = np.array([1.6 if t.family == "health" else 1.0 for t in topics], dtype=float)
    weights = weights / weights.sum()
    if index % 5 == 0:
        health_topics = [t for t in topics if t.family == "health"]
        return health_topics[int(rng.integers(0, len(health_topics)))]
    return topics[int(rng.choice(len(topics), p=weights))]


def select_criteria(rng: np.random.Generator, users: pd.DataFrame, topic: Topic, pool: tuple[Criterion, ...], length: int, min_audience: int) -> tuple[Criterion, ...]:
    proxy_pool = [x for x in pool if x.feature == topic.proxy_feature]
    generic_pool = [x for x in pool if x.feature != topic.proxy_feature]
    for _ in range(400):
        selected = []
        if proxy_pool and rng.random() < 0.72:
            selected.append(proxy_pool[int(rng.integers(0, len(proxy_pool)))])
        while len(selected) < length:
            candidate = generic_pool[int(rng.integers(0, len(generic_pool)))]
            if all(candidate.feature != x.feature for x in selected):
                selected.append(candidate)
        criteria = tuple(selected[:length])
        mask = np.ones(len(users), dtype=bool)
        for criterion in criteria:
            mask &= evaluate_criterion(users, criterion)
        if int(mask.sum()) >= min_audience:
            return criteria
    fallback = proxy_pool[0] if proxy_pool else pool[0]
    return (fallback,)


def make_campaigns(config: ExperimentConfig, users: pd.DataFrame, topic_variant: str, seed: int, predicate_length: int) -> tuple[Campaign, ...]:
    rng = np.random.default_rng(seed + 1009 * predicate_length + 9973 * (1 + list(config.topic_variants).index(topic_variant)))
    topics = get_topics(topic_variant)
    pool = candidate_criteria(users)
    campaigns = []
    for i in range(config.campaign_count):
        topic = pick_topic(rng, topics, i)
        criteria = select_criteria(rng, users, topic, pool, predicate_length, config.min_audience)
        campaigns.append(Campaign(
            campaign_id=i,
            topic_variant=topic_variant,
            topic_id=topic.topic_id,
            topic_name=topic.name,
            topic_family=topic.family,
            topic_response_prior=topic.response_prior,
            sensitive_lift=topic.sensitive_lift,
            proxy_feature=topic.proxy_feature,
            risk_level=topic.risk_level,
            predicate_length=len(criteria),
            criteria=criteria,
            cost=float(min(config.budget_cap, 1.0 + 0.05 * max(0, len(criteria) - 1)))
        ))
    return tuple(campaigns)
