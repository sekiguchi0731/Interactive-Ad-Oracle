from __future__ import annotations

import argparse
import json
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

from .config import ExperimentConfig, load_config


def aggregate(frame: pd.DataFrame, group_cols: list[str], value_cols: list[str]) -> pd.DataFrame:
    grouped = frame.groupby(group_cols, dropna=False)[value_cols]
    mean = grouped.mean().reset_index()
    std = grouped.std(ddof=1).reset_index()
    count = grouped.count().reset_index()
    out = mean.copy()
    for value in value_cols:
        out[f"{value}_std"] = std[value]
        out[f"{value}_n"] = count[value]
    return out


def table_vi(metrics: pd.DataFrame, config: ExperimentConfig) -> pd.DataFrame:
    base = metrics[(metrics["predicate_length"] == 1) & (metrics["campaigns_queried"] == config.campaign_count) & (metrics["disclosure"] == "identity")]
    bayes = aggregate(base[base["attack"] == "bayesian"], ["regime"], ["auc", "average_precision", "visible_obs_per_user", "threshold_crossing_rate"])
    sup = aggregate(base[base["attack"] == "supervised"], ["regime"], ["auc"])
    out = bayes.merge(sup[["regime", "auc", "auc_std", "auc_n"]], on="regime", suffixes=("_bayesian", "_supervised"))
    out = out.rename(columns={
        "auc_bayesian": "bayesian_auc_mean",
        "auc_std_bayesian": "bayesian_auc_std",
        "auc_supervised": "supervised_auc_mean",
        "auc_std_supervised": "supervised_auc_std",
        "average_precision": "bayesian_auprc_mean",
        "average_precision_std": "bayesian_auprc_std",
        "visible_obs_per_user": "visible_obs_per_user_mean",
        "visible_obs_per_user_std": "visible_obs_per_user_std",
        "threshold_crossing_rate": "confidence_ge_0_70_mean",
        "threshold_crossing_rate_std": "confidence_ge_0_70_std"
    })
    return out[["regime", "bayesian_auc_mean", "bayesian_auc_std", "supervised_auc_mean", "supervised_auc_std", "bayesian_auprc_mean", "bayesian_auprc_std", "visible_obs_per_user_mean", "visible_obs_per_user_std", "confidence_ge_0_70_mean", "confidence_ge_0_70_std"]]


def table_vii(metrics: pd.DataFrame, config: ExperimentConfig) -> pd.DataFrame:
    base = metrics[(metrics["predicate_length"] == 1) & (metrics["campaigns_queried"] == config.campaign_count) & (metrics["attack"] == "bayesian")]
    agg = aggregate(base, ["regime", "disclosure"], ["auc"])
    rows = []
    for regime, group in agg.groupby("regime", dropna=False):
        row = {"regime": regime}
        for item in group.itertuples(index=False):
            disclosure = getattr(item, "disclosure")
            row[f"{disclosure}_auc_mean"] = getattr(item, "auc")
            row[f"{disclosure}_auc_std"] = getattr(item, "auc_std")
        if "identity_auc_mean" in row and "aggregate_auc_mean" in row:
            row["identity_to_aggregate_drop_mean"] = row["identity_auc_mean"] - row["aggregate_auc_mean"]
        rows.append(row)
    return pd.DataFrame(rows)


def table_viii(metrics: pd.DataFrame, config: ExperimentConfig) -> pd.DataFrame:
    base = metrics[(metrics["campaigns_queried"] == config.campaign_count) & (metrics["attack"] == "bayesian") & (metrics["disclosure"] == "identity")]
    agg = aggregate(base, ["regime", "predicate_length"], ["auc", "threshold_crossing_rate"])
    rows = []
    for regime, group in agg.groupby("regime", dropna=False):
        row = {"regime": regime}
        for item in group.itertuples(index=False):
            length = int(getattr(item, "predicate_length"))
            row[f"length_{length}_auc_mean"] = getattr(item, "auc")
            row[f"length_{length}_auc_std"] = getattr(item, "auc_std")
            row[f"length_{length}_confidence_ge_0_70_mean"] = getattr(item, "threshold_crossing_rate")
            row[f"length_{length}_confidence_ge_0_70_std"] = getattr(item, "threshold_crossing_rate_std")
        rows.append(row)
    return pd.DataFrame(rows)


def campaign_count_summary(metrics: pd.DataFrame, config: ExperimentConfig) -> pd.DataFrame:
    base = metrics[(metrics["predicate_length"] == 1) & (metrics["disclosure"] == "identity") & (metrics["attack"] == "bayesian")]
    return aggregate(base, ["regime", "campaigns_queried"], ["auc", "threshold_crossing_rate", "visible_obs_per_user"])


def topic_robustness_summary(metrics: pd.DataFrame, config: ExperimentConfig) -> pd.DataFrame:
    base = metrics[(metrics["predicate_length"] == 1) & (metrics["campaigns_queried"] == config.campaign_count) & (metrics["disclosure"] == "identity") & (metrics["attack"] == "bayesian")]
    return aggregate(base, ["regime", "topic_variant"], ["auc", "average_precision", "visible_obs_per_user"])


def write_markdown_table(frame: pd.DataFrame, path: Path) -> None:
    path.write_text(frame.to_markdown(index=False), encoding="utf-8")


def write_figures(metrics: pd.DataFrame, output_dir: Path, config: ExperimentConfig) -> list[str]:
    figure_dir = output_dir / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    campaign = campaign_count_summary(metrics, config)
    for regime in sorted(campaign["regime"].unique()):
        group = campaign[campaign["regime"] == regime].sort_values("campaigns_queried")
        fig = plt.figure()
        plt.errorbar(group["campaigns_queried"], group["auc"], yerr=group["auc_std"], marker="o")
        plt.xlabel("Campaigns queried")
        plt.ylabel("Bayesian AUC")
        plt.title(str(regime))
        path = figure_dir / f"campaign_count_auc_{regime}.png"
        fig.savefig(path, bbox_inches="tight", dpi=180)
        plt.close(fig)
        paths.append(str(path.relative_to(output_dir)))
    disclosure = metrics[(metrics["predicate_length"] == 1) & (metrics["campaigns_queried"] == config.campaign_count) & (metrics["attack"] == "bayesian")]
    disc_summary = aggregate(disclosure, ["regime", "disclosure"], ["auc"])
    for regime in sorted(disc_summary["regime"].unique()):
        group = disc_summary[disc_summary["regime"] == regime]
        fig = plt.figure()
        plt.bar(group["disclosure"], group["auc"], yerr=group["auc_std"])
        plt.xlabel("Disclosure")
        plt.ylabel("Bayesian AUC")
        plt.title(str(regime))
        path = figure_dir / f"disclosure_auc_{regime}.png"
        fig.savefig(path, bbox_inches="tight", dpi=180)
        plt.close(fig)
        paths.append(str(path.relative_to(output_dir)))
    return paths


def write_summary_bundle(metrics: pd.DataFrame, output_dir: str | Path, config: ExperimentConfig) -> list[str]:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    summaries = {
        "table_vi.csv": table_vi(metrics, config),
        "table_vii.csv": table_vii(metrics, config),
        "table_viii.csv": table_viii(metrics, config),
        "campaign_count.csv": campaign_count_summary(metrics, config),
        "topic_robustness.csv": topic_robustness_summary(metrics, config)
    }
    paths = []
    for filename, frame in summaries.items():
        frame.to_csv(output / filename, index=False)
        write_markdown_table(frame, output / filename.replace(".csv", ".md"))
        paths.append(filename)
        paths.append(filename.replace(".csv", ".md"))
    paths.extend(write_figures(metrics, output, config))
    return paths


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="iao-summarize")
    parser.add_argument("--metrics", default="outputs/final/raw_metrics.csv")
    parser.add_argument("--config", default="configs/final.json")
    parser.add_argument("--output-dir", default="outputs/final")
    args = parser.parse_args(argv)
    config = load_config(args.config)
    metrics = pd.read_csv(args.metrics)
    paths = write_summary_bundle(metrics, args.output_dir, config)
    print(json.dumps({"summary_files": paths}, indent=2))


if __name__ == "__main__":
    main()
