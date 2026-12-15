"""Compare ranking performance with model-based leakage for each campaign."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path
from typing import TypeAlias, cast

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from interactive_ad_oracle.attacks import bayesian_scores, split_masks
from interactive_ad_oracle.campaigns import (
    Campaign,
    campaigns_to_frame,
    evaluate_campaign,
    make_campaigns,
)
from interactive_ad_oracle.config import (
    DisclosureConfig,
    ExperimentConfig,
    Regime,
    load_config,
)
from interactive_ad_oracle.disclosure import Disclosure, apply_disclosure
from interactive_ad_oracle.generator import generate_population
from interactive_ad_oracle.metrics import safe_auc
from interactive_ad_oracle.simulator import (
    TYPE_TO_INT,
    Trace,
    exposure_probabilities,
    interaction_probabilities,
    simulate_trace,
)

RHOS: tuple[float, ...] = (1.0, 0.5, 0.25, 0.1, 0.05, 0.01)
CATALOG_SEED: int = 2026
TOY_SEED: int = 2027
REFERENCE_SEED: int = 2028
TOY_USERS: int = 1_000_000
EVENT_INDEX: int = 0  # Retain the original single-event empirical comparison in li.csv.

ResultRow: TypeAlias = dict[str, int | float | str]


def evaluate_pair(
    config: ExperimentConfig, trace: Trace, baseline: Trace, *, toy: bool = False,
) -> list[ResultRow]:
    """
    個人化配信 K と非個人化配信 K_0 の実験結果に対して、
    保持確率 rho を変化させながら、以下の評価を行う。

    - 属性推論スコアを算出し、AUCを計算する。
        - Toy：理論上のBayes最適な順位付けを使用する。
        - Benchmark：Liの既存のベイズ推論を使用する。
    - 超過漏洩の計算に必要な、秘密属性ごとの反応記録の開示件数を取得する。

    なお、超過漏洩自体の計算は summarize() で行う。
    """
    eval_mask: NDArray[np.bool_]
    _, _, eval_mask = split_masks(trace.users)
    labels: NDArray[np.int64] = trace.users[config.target_label].to_numpy()[eval_mask]
    s1: NDArray[np.bool_] = labels == 1
    s0: NDArray[np.bool_] = labels == 0
    event: Campaign = trace.campaigns[EVENT_INDEX]
    rows: list[ResultRow] = []
    for rho in RHOS:
        # 元のconfigのうち、disclosureのrandom_identity_probabilityをrhoに置き換えたconfigを作成
        disclosure_config: DisclosureConfig = replace(config.disclosure, random_identity_probability=rho)
        sweep_config: ExperimentConfig = replace(config, disclosure=disclosure_config)
        row: ResultRow = {
            "rho": rho,
            "event_campaign_id": event.campaign_id,
            "event_ad": event.topic_name,
            "n_s1": int(s1.sum()),
            "n_s0": int(s0.sum()),
        }
        for policy, policy_trace in (("k", trace), ("k0", baseline)):
            disclosure: Disclosure = apply_disclosure(sweep_config, policy_trace, "random")
            disclosed_event: NDArray[np.bool_] = disclosure.visible[eval_mask, EVENT_INDEX]
            scores: NDArray[np.bool_] | NDArray[np.float64]
            if toy:
                # S=N のユーザのみが広告Aに反応する。
                # Kでは、N=1 のユーザの方が広告Aを表示されやすい（90%）ため、
                # 反応記録が開示されたユーザは S=1 である可能性が高い。
                # そのため、開示されたユーザにスコア1、それ以外に0を与える。
                # 一方、K_0ではNによらず配信確率が等しいため、
                # 開示の有無からSを推論できず、全ユーザに同じスコアを与える。
                scores = disclosed_event if policy == "k" else np.zeros(len(labels))
            else:
                # Liの既存のベイズ推論によって属性推論スコアを計算する。（policyはKとK_0）
                _, scores = bayesian_scores(
                    sweep_config, disclosure, policy_trace.users, len(policy_trace.campaigns),
                )
            row[f"auc_{policy}"] = safe_auc(labels, scores)
            row[f"count_{policy}_s1"] = int(disclosed_event[s1].sum())
            row[f"count_{policy}_s0"] = int(disclosed_event[s0].sum())
        rows.append(row)
    return rows


def summarize(rows: list[ResultRow]) -> pd.DataFrame:
    # まとめ処理。各rhoごとに、各キャンペーンの結果を集計する。
    result: pd.DataFrame = pd.DataFrame(rows).groupby("rho", sort=False, as_index=False).agg({
        "event_campaign_id": "first",
        "event_ad": "first",
        "n_s1": "sum",
        "n_s0": "sum",
        "auc_k": "mean",
        "auc_k0": "mean",
        "count_k_s1": "sum",
        "count_k_s0": "sum",
        "count_k0_s1": "sum",
        "count_k0_s0": "sum",
    })
    for policy in ("k", "k0"):
        # Sによらない開示件数の合計
        result[f"count_{policy}"] = result[f"count_{policy}_s1"] + result[f"count_{policy}_s0"]
        # 全ユーザにおける開示事象Eの発生確率P(E)
        result[f"p_{policy}"] = result[f"count_{policy}"] / (result["n_s1"] + result["n_s0"])
        # 秘密属性ごとの開示事象Eの条件付き確率 P(E|S=s)
        for label in ("s1", "s0"):
            result[f"p_{policy}_{label}"] = result[f"count_{policy}_{label}"] / result[f"n_{label}"]
        # 対数尤度比 log(P(E|S=1) / P(E|S=0)) を計算
        # 0除算や不正な演算による警告を抑制（inf、nanは許容する）
        with np.errstate(divide="ignore", invalid="ignore"):
            result[f"llr_{policy}"] = np.log(result[f"p_{policy}_s1"] / result[f"p_{policy}_s0"])
    # 超過漏洩 delta = log(P(E|S=1)/P(E|S=0)) - log(P(E_0|S=1)/P(E_0|S=0))
    result["delta"] = result["llr_k"] - result["llr_k0"]
    return result


def run_benchmark(config: ExperimentConfig, output_dir: Path | None = None) -> pd.DataFrame:
    """
    Li の合成データ設定で、実行する関数
        - 基本は、runner.py に存在する run_synthetic() 関数と同じ処理を行う
        - ただし、K での処理に加え、exposure_rates を固定して、各キャンペーンの表示確率を事前に計算し、シミュレーションの中で使用する K_0 の処理も追加
    """
    regime: Regime = next(regime for regime in config.regimes if regime.name == "main")
    variant: str = "v1"
    predicate_length: int = 1
    catalog_users: pd.DataFrame = generate_population(config, CATALOG_SEED).users
    campaigns: tuple[Campaign, ...] = make_campaigns(config, catalog_users, variant, CATALOG_SEED, predicate_length)
    # Calibrate fixed delivery rates on a separate synthetic population.
    reference: pd.DataFrame = generate_population(config, REFERENCE_SEED).users
    activity: NDArray[np.float64] = reference["activity"].to_numpy(dtype=float)
    # 各キャンペーンの表示確率の平均値を事前に計算し、K_0に利用
    exposure_rates: tuple[float, ...] = tuple(
        float(exposure_probabilities(config, regime, evaluate_campaign(reference, ad), activity, ad.cost).mean())
        for ad in campaigns
    )
    rows: list[ResultRow] = []
    eval_users: list[pd.DataFrame] = []
    for seed in config.simulator_seeds:
        users: pd.DataFrame = generate_population(config, seed).users
        eval_mask: NDArray[np.bool_]
        _, _, eval_mask = split_masks(users)
        eval_users.append(users.loc[eval_mask])
        trace: Trace = simulate_trace(config, users, campaigns, regime, variant, seed, predicate_length)
        baseline: Trace = simulate_trace(
            config, users, campaigns, regime, variant, seed, predicate_length, exposure_rates=exposure_rates,
        )
        rows.extend(evaluate_pair(config, trace, baseline))
    result: pd.DataFrame = summarize(rows)

    # Integrate out delivery, response and disclosure for this fixed evaluation population.
    users = pd.concat(eval_users, ignore_index=True)
    activity = users["activity"].to_numpy(dtype=float)
    models: list[pd.DataFrame] = []
    for ad, base_rate in zip(campaigns, exposure_rates, strict=True):
        # ユーザごとの属性に基づく個人化配信確率（K）
        delivery: NDArray[np.float64] = exposure_probabilities(
            config, regime, evaluate_campaign(users, ad), activity, ad.cost,
        )
        response: NDArray[np.float64] = interaction_probabilities(config, regime, users, ad)
        model: pd.DataFrame = pd.DataFrame({"campaign_id": ad.campaign_id, "rho": RHOS})
        # base_rate は exposure_rates(K_0)
        for policy, reach in (("k", delivery), ("k0", base_rate)):
            interaction: pd.Series = pd.Series(reach * response)
            rates: pd.Series = cast(pd.Series, interaction.groupby(users[config.target_label]).mean())
            model[f"p_{policy}_s1_model"] = model["rho"] * rates[1]
            model[f"p_{policy}_s0_model"] = model["rho"] * rates[0]
            model[f"llr_{policy}_model"] = np.log(
                model[f"p_{policy}_s1_model"] / model[f"p_{policy}_s0_model"]
            )
            model[f"p_{policy}_model"] = model["rho"] * interaction.mean()
        model["delta_model"] = model["llr_k_model"] - model["llr_k0_model"]
        model["abs_delta_model"] = model["delta_model"].abs()
        models.append(model)

    by_ad: pd.DataFrame = pd.concat(models, ignore_index=True)
    if output_dir is not None:
        details: pd.DataFrame = campaigns_to_frame(campaigns).merge(by_ad, on="campaign_id", validate="one_to_many")
        details.to_csv(output_dir / "li_campaigns.csv", index=False)
        stats: pd.DataFrame = cast(
            pd.DataFrame,
            by_ad.groupby("rho", sort=False)["abs_delta_model"].describe(
                percentiles=[0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99],
            ),
        )
        summary: pd.DataFrame = result[["rho", "auc_k", "auc_k0"]].join(stats, on="rho")
        summary.to_csv(output_dir / "li_abs_delta_summary.csv", index=False)

    # Preserve the original li.csv columns for the single-event comparison.
    single: pd.DataFrame = by_ad.drop(columns=["p_k_model", "p_k0_model", "abs_delta_model"])
    single = single.rename(columns={"campaign_id": "event_campaign_id"})
    return result.merge(single, on=["event_campaign_id", "rho"], validate="one_to_one")


def run_toy(seed: int = TOY_SEED) -> pd.DataFrame:
    """
    超過漏洩が大きくなるように設計された単純な合成データ設定で、実行する関数
    """
    rng: np.random.Generator = np.random.default_rng(seed)
    secret: NDArray[np.int64] = rng.integers(0, 2, TOY_USERS)
    need: NDArray[np.int64] = rng.integers(0, 2, TOY_USERS)
    users: pd.DataFrame = pd.DataFrame({"secret": secret, "split": "eval"})
    config: ExperimentConfig = ExperimentConfig(target_label="secret", campaign_count=1)
    ad_a: Campaign = Campaign(
        campaign_id=0, topic_variant="toy", topic_id="A", topic_name="A",
        topic_family="toy", topic_response_prior=0.0, sensitive_lift=0.0,
        proxy_feature="", risk_level="", predicate_length=1, criteria=(), cost=0.0,
    )
    # B is delivered on the complement. It cannot generate a visible observation.
    delivery_draw: NDArray[np.float64] = rng.random(TOY_USERS)
    # toy 設定では、S=Nのユーザのみが広告Aに反応する
    responds_to_a: NDArray[np.bool_] = secret == need

    def trace_for_a(exposed_to_a: NDArray[np.bool_]) -> Trace:
        """広告Aの配信結果を受け取り、S=Nを反応条件としてTraceを生成する関数"""
        # 乱数が閾値より小さい場合広告が表示され、それを二次元配列（=Liの実装に合わせるため）にしている
        exposed: NDArray[np.bool_] = exposed_to_a[:, None]
        # 広告が表示され、かつS=Nのユーザが反応
        interacted: NDArray[np.bool_] = exposed & responds_to_a[:, None]
        types: NDArray[np.int8] = interacted.astype(np.int8) * TYPE_TO_INT["reaction"]
        return Trace(users, (ad_a,), np.ones_like(exposed), exposed, interacted, types, "toy", "toy", seed, 1)

    # need=1のユーザは90%の確率(=乱数の閾値0.9)で広告Aが表示され、need=0（閾値0.1）のユーザは10%の確率
    trace: Trace = trace_for_a(delivery_draw < np.where(need == 1, 0.9, 0.1))
    # K_0; 全てのユーザが50%で表示
    baseline: Trace = trace_for_a(delivery_draw < 0.5)
    result: pd.DataFrame = summarize(evaluate_pair(config, trace, baseline, toy=True))
    rho: pd.Series = cast(pd.Series, result["rho"])
    # Shared draws nest the two event sets within each S group. The paired
    # delta-method variance of each log ratio is 1/count_small - 1/count_large.
    counts: pd.DataFrame = result.filter(like="count_").replace(0, np.nan)
    result["delta_se"] = np.sqrt(
        (1 / counts["count_k0_s1"] - 1 / counts["count_k_s1"])
        + (1 / counts["count_k_s0"] - 1 / counts["count_k0_s0"])
    )
    # Toyモデルの設定から導出した理論値を追加し、実験値と比較する。
    # SとNは独立で、それぞれ0と1が50%ずつ存在する。
    # 広告Aが表示され、かつS=Nの場合のみ反応し、確率rhoで記録が開示される。
    return result.assign(
        # AUC = (1 + TPR - FPR) / 2（今回は二値スコア）
        # KではTPR=0.45*rho、FPR=0.05*rho
        auc_k_theory=0.5 + 0.2 * rho,
        # K_0では開示の有無からSを推論できないため、AUCは0.5
        auc_k0_theory=0.5,
        # Kにおける開示確率：Nの発生確率 × 配信確率 × 開示確率
        p_k_s1_theory=0.45 * rho,  # 0.5 × 0.9 × rho
        p_k_s0_theory=0.05 * rho,  # 0.5 × 0.1 × rho
        # K_0ではNによらず配信確率が0.5
        p_k0_s1_theory=0.25 * rho,  # 0.5 × 0.5 × rho
        p_k0_s0_theory=0.25 * rho,  # 0.5 × 0.5 × rho
        # Kの対数尤度比：log((0.45*rho)/(0.05*rho)) = log(9)
        llr_k_theory=np.log(9.0),
        # K_0の対数尤度比：log((0.25*rho)/(0.25*rho)) = log(1) = 0
        llr_k0_theory=0.0,
        # 超過漏洩：log(9) - log(1) = log(9)
        # rho > 0 であればrhoは約分されるため、超過漏洩は一定
        delta_theory=np.log(9.0),
    )


def main() -> None:
    parser: argparse.ArgumentParser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/excess_leakage"))
    args: argparse.Namespace = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    config: ExperimentConfig = load_config("configs/final.json")
    run_benchmark(config, args.output_dir).to_csv(args.output_dir / "li.csv", index=False, na_rep="nan")
    run_toy().to_csv(args.output_dir / "toy.csv", index=False, na_rep="nan")


if __name__ == "__main__":
    main()
