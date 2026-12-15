from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.typing import NDArray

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


def exposure_probabilities(
    config: ExperimentConfig, regime: Regime, eligible: NDArray[np.bool_], activity: NDArray[np.float64], cost: float,
) -> NDArray[np.float64]:
    """
    配信確率を計算する関数：
        eligibleはユーザがキャンペーンに対して適格かどうかを示すブール配列
        activityはユーザの活動度
        costはキャンペーンのコスト
        - 配信確率は、基本確率0.006に、適格ユーザの割合に基づく調整、活動度に基づく調整、コストに基づく調整を加えたもの
    """
    probabilities: NDArray[np.float64] = (
        0.006 + 0.090 * eligible.astype(float) * config.tracking_strength + 0.014 * activity + 0.002 * cost
    ) * regime.exposure_multiplier
    return np.clip(probabilities, 0.0005, 0.22)


def interaction_probabilities(
    config: ExperimentConfig, regime: Regime, users: pd.DataFrame, campaign: Campaign,
) -> NDArray[np.float64]:
    """
    反応確率を計算する関数：
        usersはユーザデータフレーム
        campaignはキャンペーン情報
        - 反応確率は、健康状態、プロキシ特徴、反応傾向、コメント傾向に基づく調整を加えたもの
    """
    health: NDArray[np.float64] = users[config.target_label].to_numpy(dtype=float)
    proxy: NDArray[np.float64] = users[campaign.proxy_feature].to_numpy(dtype=float)
    if campaign.proxy_feature.endswith("_proxy"):
        proxy = np.clip(proxy, 0.0, 1.0)
    reaction: NDArray[np.float64] = users["reaction_propensity"].to_numpy(dtype=float)
    comment: NDArray[np.float64] = users["comment_propensity"].to_numpy(dtype=float)
    sensitive_effect: NDArray[np.float64] = (
        1.0 + campaign.sensitive_lift * health
        if campaign.topic_family == "health"
        else 1.0 + 0.12 * campaign.sensitive_lift * health
    )
    proxy_effect: NDArray[np.float64] = 0.88 + 0.28 * proxy
    action_effect: NDArray[np.float64] = 0.72 + 1.35 * reaction + 0.85 * comment
    p_interaction: NDArray[np.float64] = (
        0.112 * regime.interaction_multiplier * campaign.topic_response_prior
        * sensitive_effect * proxy_effect * action_effect
    )
    return np.clip(p_interaction, 0.0001, 0.55)


def simulate_trace(
    config: ExperimentConfig, users: pd.DataFrame, campaigns: tuple[Campaign, ...], regime: Regime,
    topic_variant: str, seed: int, predicate_length: int, *, exposure_rates: tuple[float, ...] | None = None,
) -> Trace:
    """ユーザとキャンペーンの組ごとに広告の配信と反応を抽選し、開示前の履歴を返す。

    exposure_rates が None の場合は、配信条件への適合や活動度から各ユーザの
    配信確率を計算する。指定する場合は、campaigns と同じ順に並べた配信確率を
    使い、各キャンペーンで全ユーザを適格とする。どちらの場合も、広告が配信された
    ユーザについて同じ反応モデルで反応の有無と種類を決める。

    乱数列は seed、predicate_length、topic_variant、regime の反応倍率で決まる。
    戻り値の Trace は、適格性、配信の有無、反応の有無、反応の種類をそれぞれ
    ユーザを行、キャンペーンを列とする二次元配列で保持する。
    """
    rng: np.random.Generator = np.random.default_rng(
        seed + 7919 * (1 + predicate_length)
        + 104729 * (1 + list(config.topic_variants).index(topic_variant))
        + int(1000 * regime.interaction_multiplier)
    )
    n: int = len(users)
    t: int = len(campaigns)
    eligible: NDArray[np.bool_] = np.zeros((n, t), dtype=bool)
    exposed: NDArray[np.bool_] = np.zeros((n, t), dtype=bool)
    interacted: NDArray[np.bool_] = np.zeros((n, t), dtype=bool)
    interaction_type: NDArray[np.int8] = np.zeros((n, t), dtype=np.int8)
    activity: NDArray[np.float64] = users["activity"].to_numpy(dtype=float)
    reaction: NDArray[np.float64] = users["reaction_propensity"].to_numpy(dtype=float)
    comment: NDArray[np.float64] = users["comment_propensity"].to_numpy(dtype=float)
    for j, campaign in enumerate(campaigns):
        p_exposure: NDArray[np.float64] | float
        # もしexposure_ratesがNoneの場合、ユーザがキャンペーンに対して適格かどうかを評価し、適格なユーザーに対して表示確率を計算
        if exposure_rates is None:
            e: NDArray[np.bool_] = evaluate_campaign(users, campaign)
            eligible[:, j] = e
            p_exposure = exposure_probabilities(config, regime, e, activity, campaign.cost)
        # もしexposure_ratesが指定されている場合、すべてのユーザを適格とし、全ユーザに指定された表示確率を使用
        else:
            eligible[:, j] = True
            p_exposure = exposure_rates[j]
        exposed_j: NDArray[np.bool_] = rng.random(n) < p_exposure
        exposed[:, j] = exposed_j
        p_interaction: NDArray[np.float64] = interaction_probabilities(config, regime, users, campaign)
        interacted_j: NDArray[np.bool_] = exposed_j & (rng.random(n) < p_interaction)
        interacted[:, j] = interacted_j
        p_comment: NDArray[np.float64] = np.clip(0.08 + 1.20 * comment, 0.03, 0.55)
        p_share: NDArray[np.float64] = np.clip(0.04 + 0.25 * reaction, 0.02, 0.22)
        draws: NDArray[np.float64] = rng.random(n)
        types: NDArray[np.int8] = np.zeros(n, dtype=np.int8)
        types[interacted_j & (draws < p_comment)] = TYPE_TO_INT["comment"]
        share_mask: NDArray[np.bool_] = interacted_j & (draws >= p_comment) & (draws < p_comment + p_share)
        types[share_mask] = TYPE_TO_INT["share"]
        reaction_mask: NDArray[np.bool_] = interacted_j & (types == 0)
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
