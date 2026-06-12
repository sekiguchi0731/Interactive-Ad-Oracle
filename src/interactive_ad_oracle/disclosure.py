from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from .config import ExperimentConfig
from .simulator import Trace, TYPE_TO_INT


@dataclass(frozen=True)
class Disclosure:
    name: str
    visible: np.ndarray
    aggregate: np.ndarray


def apply_disclosure(config: ExperimentConfig, trace: Trace, name: str) -> Disclosure:
    interacted = trace.interacted
    if name == "identity":
        visible = interacted.copy()
    elif name == "type":
        allowed = np.array([TYPE_TO_INT[x] for x in config.disclosure.type_filter_allow], dtype=np.int8)
        visible = interacted & np.isin(trace.interaction_type, allowed)
    elif name == "random":
        rng = np.random.default_rng(trace.seed + 2713 + 4099 * trace.predicate_length + 17 * len(trace.topic_variant))
        visible = interacted & (rng.random(interacted.shape) < config.disclosure.random_identity_probability)
    elif name == "threshold":
        totals = interacted.sum(axis=0)
        visible = interacted & (totals[None, :] >= config.disclosure.threshold_k)
    elif name == "aggregate":
        visible = np.zeros_like(interacted, dtype=bool)
    else:
        raise ValueError(f"unknown disclosure: {name}")
    return Disclosure(name, visible, interacted.sum(axis=0).astype(int))
