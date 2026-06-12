from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import json


@dataclass(frozen=True)
class Regime:
    name: str
    interaction_multiplier: float
    exposure_multiplier: float


@dataclass(frozen=True)
class DisclosureConfig:
    random_identity_probability: float = 0.65
    threshold_k: int = 10
    type_filter_allow: tuple[str, ...] = ("comment", "share")


@dataclass(frozen=True)
class ExperimentConfig:
    project: str = "interactive_ad_oracle_final"
    target_label: str = "health_interest"
    population_size: int = 8000
    campaign_count: int = 160
    min_audience: int = 80
    budget_cap: float = 1.0
    cost_lambda: float = 0.01
    prevalence_target: float = 0.5
    topic_variants: tuple[str, ...] = ("v1", "v2", "v3", "v4")
    simulator_seeds: tuple[int, ...] = (11, 17, 23, 31, 43, 59, 71)
    campaign_prefixes: tuple[int, ...] = (20, 40, 80, 120, 160)
    predicate_lengths: tuple[int, ...] = (1, 3)
    disclosures: tuple[str, ...] = ("identity", "type", "random", "threshold", "aggregate")
    regimes: tuple[Regime, ...] = (Regime("main", 1.0, 1.0), Regime("high_interaction", 1.28, 1.04))
    confidence_threshold: float = 0.70
    tracking_strength: float = 1.0
    train_fraction: float = 0.35
    calibration_fraction: float = 0.25
    smoothing: float = 1.0
    disclosure: DisclosureConfig = field(default_factory=DisclosureConfig)


def _tuple(value: object, cast):
    if value is None:
        return tuple()
    return tuple(cast(x) for x in value)


def load_config(path: str | Path | None) -> ExperimentConfig:
    if path is None:
        return ExperimentConfig()
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    regimes = tuple(Regime(str(x["name"]), float(x["interaction_multiplier"]), float(x["exposure_multiplier"])) for x in data.get("regimes", [])) or ExperimentConfig().regimes
    disclosure_data = data.get("disclosure", {})
    disclosure = DisclosureConfig(
        random_identity_probability=float(disclosure_data.get("random_identity_probability", DisclosureConfig().random_identity_probability)),
        threshold_k=int(disclosure_data.get("threshold_k", DisclosureConfig().threshold_k)),
        type_filter_allow=tuple(str(x) for x in disclosure_data.get("type_filter_allow", DisclosureConfig().type_filter_allow))
    )
    return ExperimentConfig(
        project=str(data.get("project", ExperimentConfig().project)),
        target_label=str(data.get("target_label", ExperimentConfig().target_label)),
        population_size=int(data.get("population_size", ExperimentConfig().population_size)),
        campaign_count=int(data.get("campaign_count", ExperimentConfig().campaign_count)),
        min_audience=int(data.get("min_audience", ExperimentConfig().min_audience)),
        budget_cap=float(data.get("budget_cap", ExperimentConfig().budget_cap)),
        cost_lambda=float(data.get("cost_lambda", ExperimentConfig().cost_lambda)),
        prevalence_target=float(data.get("prevalence_target", ExperimentConfig().prevalence_target)),
        topic_variants=_tuple(data.get("topic_variants", ExperimentConfig().topic_variants), str),
        simulator_seeds=_tuple(data.get("simulator_seeds", ExperimentConfig().simulator_seeds), int),
        campaign_prefixes=_tuple(data.get("campaign_prefixes", ExperimentConfig().campaign_prefixes), int),
        predicate_lengths=_tuple(data.get("predicate_lengths", ExperimentConfig().predicate_lengths), int),
        disclosures=_tuple(data.get("disclosures", ExperimentConfig().disclosures), str),
        regimes=regimes,
        confidence_threshold=float(data.get("confidence_threshold", ExperimentConfig().confidence_threshold)),
        tracking_strength=float(data.get("tracking_strength", ExperimentConfig().tracking_strength)),
        train_fraction=float(data.get("train_fraction", ExperimentConfig().train_fraction)),
        calibration_fraction=float(data.get("calibration_fraction", ExperimentConfig().calibration_fraction)),
        smoothing=float(data.get("smoothing", ExperimentConfig().smoothing)),
        disclosure=disclosure
    )


def config_to_dict(config: ExperimentConfig) -> dict:
    return {
        "project": config.project,
        "target_label": config.target_label,
        "population_size": config.population_size,
        "campaign_count": config.campaign_count,
        "min_audience": config.min_audience,
        "budget_cap": config.budget_cap,
        "cost_lambda": config.cost_lambda,
        "prevalence_target": config.prevalence_target,
        "topic_variants": list(config.topic_variants),
        "simulator_seeds": list(config.simulator_seeds),
        "campaign_prefixes": list(config.campaign_prefixes),
        "predicate_lengths": list(config.predicate_lengths),
        "disclosures": list(config.disclosures),
        "regimes": [r.__dict__ for r in config.regimes],
        "confidence_threshold": config.confidence_threshold,
        "tracking_strength": config.tracking_strength,
        "train_fraction": config.train_fraction,
        "calibration_fraction": config.calibration_fraction,
        "smoothing": config.smoothing,
        "disclosure": {
            "random_identity_probability": config.disclosure.random_identity_probability,
            "threshold_k": config.disclosure.threshold_k,
            "type_filter_allow": list(config.disclosure.type_filter_allow)
        }
    }
