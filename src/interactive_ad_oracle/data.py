from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

from .config import ExperimentConfig
from .simulator import Trace, TYPE_TO_INT


def validate_columns(frame: pd.DataFrame, required: tuple[str, ...], name: str) -> None:
    missing = [x for x in required if x not in frame.columns]
    if missing:
        raise ValueError(f"{name} missing columns: {missing}")


def load_users(path: str | Path, target_label: str) -> pd.DataFrame:
    users = pd.read_csv(path)
    validate_columns(users, ("user_id", target_label, "split"), "users.csv")
    return users.sort_values("user_id").reset_index(drop=True)


def load_external_traces(config: ExperimentConfig, data_dir: str | Path) -> list[Trace]:
    root = Path(data_dir)
    users = load_users(root / "users.csv", config.target_label)
    events_path = root / "events.csv"
    if not events_path.exists():
        return []
    events = pd.read_csv(events_path)
    validate_columns(events, ("user_id", "campaign_id", "interacted", "interaction_type"), "events.csv")
    for column, value in (("regime", "uploaded"), ("topic_variant", "uploaded"), ("seed", 0), ("predicate_length", 1)):
        if column not in events.columns:
            events[column] = value
    user_index = {int(u): i for i, u in enumerate(users["user_id"].tolist())}
    traces = []
    group_columns = ["regime", "topic_variant", "seed", "predicate_length"]
    for key, group in events.groupby(group_columns, dropna=False):
        regime, topic_variant, seed, predicate_length = key
        campaign_count = int(max(config.campaign_count, int(group["campaign_id"].max()) + 1))
        interacted = np.zeros((len(users), campaign_count), dtype=bool)
        interaction_type = np.zeros((len(users), campaign_count), dtype=np.int8)
        for row in group.itertuples(index=False):
            uid = int(getattr(row, "user_id"))
            cid = int(getattr(row, "campaign_id"))
            if uid in user_index and bool(getattr(row, "interacted")):
                idx = user_index[uid]
                interacted[idx, cid] = True
                interaction_type[idx, cid] = TYPE_TO_INT.get(str(getattr(row, "interaction_type")), TYPE_TO_INT["reaction"])
        zeros = np.zeros_like(interacted, dtype=bool)
        traces.append(Trace(users, tuple(), zeros, zeros, interacted, interaction_type, str(regime), str(topic_variant), int(seed), int(predicate_length)))
    return traces
