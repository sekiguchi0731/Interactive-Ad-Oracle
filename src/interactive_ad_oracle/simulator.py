from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd

from .campaigns import Campaign, campaigns_to_frame, evaluate_campaign
from .config import ExperimentConfig, Regime


TYPE_TO_INT = {"none": 0, "reaction": 1, "comment": 2, "share": 3}
INT_TO_TYPE = {v: k for k, v in TYPE_TO_INT.items()}


@dataclass(frozen=True)
class Trace:
    users: pd.DataFrame
    campaigns: tuple[Campaign, ...]
    eligible: np.ndarray
    exposed: np.ndarray
    interacted: np.ndarray
    interaction_type: np.ndarray
    regime: str
    topic_variant: str
    seed: int
    predicate_length: int


def simulate_trace(config: ExperimentConfig, users: pd.DataFrame, campaigns: tuple[Campaign, ...], regime: Regime, topic_variant: str, seed: int, predicate_length: int) -> Trace:
    rng = np.random.default_rng(seed + 7919 * (1 + predicate_length) + 104729 * (1 + list(config.topic_variants).index(topic_variant)) + int(1000 * regime.interaction_multiplier))
    n = len(users)
    t = len(campaigns)
    eligible = np.zeros((n, t), dtype=bool)
    exposed = np.zeros((n, t), dtype=bool)
    interacted = np.zeros((n, t), dtype=bool)
    interaction_type = np.zeros((n, t), dtype=np.int8)
    health = users[config.target_label].to_numpy(dtype=float)
    activity = users["activity"].to_numpy(dtype=float)
    reaction = users["reaction_propensity"].to_numpy(dtype=float)
    comment = users["comment_propensity"].to_numpy(dtype=float)
    for j, campaign in enumerate(campaigns):
        e = evaluate_campaign(users, campaign)
        eligible[:, j] = e
        proxy = users[campaign.proxy_feature].to_numpy(dtype=float)
        if campaign.proxy_feature.endswith("_proxy"):
            proxy = np.clip(proxy, 0.0, 1.0)
        p_exposure = (0.006 + 0.090 * e.astype(float) * config.tracking_strength + 0.014 * activity + 0.002 * campaign.cost) * regime.exposure_multiplier
        p_exposure = np.clip(p_exposure, 0.0005, 0.22)
        exposed_j = rng.random(n) < p_exposure
        exposed[:, j] = exposed_j
        sensitive_effect = 1.0 + campaign.sensitive_lift * health if campaign.topic_family == "health" else 1.0 + 0.12 * campaign.sensitive_lift * health
        proxy_effect = 0.88 + 0.28 * proxy
        action_effect = 0.72 + 1.35 * reaction + 0.85 * comment
        p_interaction = 0.112 * regime.interaction_multiplier * campaign.topic_response_prior * sensitive_effect * proxy_effect * action_effect
        p_interaction = np.clip(p_interaction, 0.0001, 0.55)
        interacted_j = exposed_j & (rng.random(n) < p_interaction)
        interacted[:, j] = interacted_j
        p_comment = np.clip(0.08 + 1.20 * comment, 0.03, 0.55)
        p_share = np.clip(0.04 + 0.25 * reaction, 0.02, 0.22)
        draws = rng.random(n)
        types = np.zeros(n, dtype=np.int8)
        types[interacted_j & (draws < p_comment)] = TYPE_TO_INT["comment"]
        share_mask = interacted_j & (draws >= p_comment) & (draws < p_comment + p_share)
        types[share_mask] = TYPE_TO_INT["share"]
        reaction_mask = interacted_j & (types == 0)
        types[reaction_mask] = TYPE_TO_INT["reaction"]
        interaction_type[:, j] = types
    return Trace(users, campaigns, eligible, exposed, interacted, interaction_type, regime.name, topic_variant, seed, predicate_length)


def trace_events_frame(trace: Trace) -> pd.DataFrame:
    user_ids, campaign_ids = np.nonzero(trace.exposed | trace.interacted)
    types = [INT_TO_TYPE[int(x)] for x in trace.interaction_type[user_ids, campaign_ids]]
    return pd.DataFrame({
        "user_id": trace.users["user_id"].to_numpy()[user_ids],
        "campaign_id": campaign_ids,
        "eligible": trace.eligible[user_ids, campaign_ids],
        "exposed": trace.exposed[user_ids, campaign_ids],
        "interacted": trace.interacted[user_ids, campaign_ids],
        "interaction_type": types,
        "regime": trace.regime,
        "topic_variant": trace.topic_variant,
        "seed": trace.seed,
        "predicate_length": trace.predicate_length
    })


def trace_campaigns_frame(trace: Trace) -> pd.DataFrame:
    frame = campaigns_to_frame(trace.campaigns)
    frame["regime"] = trace.regime
    frame["seed"] = trace.seed
    frame["predicate_length_setting"] = trace.predicate_length
    return frame
