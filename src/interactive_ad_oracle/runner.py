from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
import pandas as pd

from .attacks import evaluate_bayesian_prefixes, evaluate_supervised_final
from .campaigns import make_campaigns
from .config import ExperimentConfig, config_to_dict, load_config
from .data import load_external_traces
from .disclosure import apply_disclosure
from .generator import generate_population
from .report import write_summary_bundle
from .simulator import simulate_trace, trace_campaigns_frame, trace_events_frame


def evaluate_trace(config: ExperimentConfig, trace, disclosures: tuple[str, ...], supervised_identity: bool) -> pd.DataFrame:
    frames = []
    eval_mask = trace.users["split"].to_numpy() == "eval"
    for disclosure_name in disclosures:
        disclosure = apply_disclosure(config, trace, disclosure_name)
        bayes = evaluate_bayesian_prefixes(config, disclosure, trace.users)
        bayes["visible_obs_per_user"] = [float(disclosure.visible[eval_mask, :int(k)].sum(axis=1).mean()) for k in bayes["campaigns_queried"]]
        frames.append(bayes)
        if supervised_identity and disclosure_name == "identity":
            supervised = evaluate_supervised_final(config, disclosure, trace.users)
            supervised["visible_obs_per_user"] = float(disclosure.visible[eval_mask, :config.campaign_count].sum(axis=1).mean())
            frames.append(pd.DataFrame([supervised]))
    out = pd.concat(frames, ignore_index=True)
    out["regime"] = trace.regime
    out["topic_variant"] = trace.topic_variant
    out["seed"] = trace.seed
    out["predicate_length"] = trace.predicate_length
    out["target_label"] = config.target_label
    return out


def run_synthetic(config: ExperimentConfig, output_dir: Path, export_traces: bool) -> pd.DataFrame:
    frames = []
    trace_dir = output_dir / "traces"
    if export_traces:
        trace_dir.mkdir(parents=True, exist_ok=True)
    for regime in config.regimes:
        for topic_variant in config.topic_variants:
            for seed in config.simulator_seeds:
                population = generate_population(config, seed)
                for predicate_length in config.predicate_lengths:
                    campaigns = make_campaigns(config, population.users, topic_variant, seed, predicate_length)
                    trace = simulate_trace(config, population.users, campaigns, regime, topic_variant, seed, predicate_length)
                    disclosures = config.disclosures if predicate_length == 1 else ("identity",)
                    metrics = evaluate_trace(config, trace, disclosures, predicate_length == 1)
                    frames.append(metrics)
                    if export_traces:
                        stem = f"{regime.name}_{topic_variant}_{seed}_l{predicate_length}"
                        population.users.to_csv(trace_dir / f"users_{stem}.csv", index=False)
                        trace_campaigns_frame(trace).to_csv(trace_dir / f"campaigns_{stem}.csv", index=False)
                        trace_events_frame(trace).to_csv(trace_dir / f"events_{stem}.csv", index=False)
    return pd.concat(frames, ignore_index=True)


def run_external(config: ExperimentConfig, data_dir: Path) -> pd.DataFrame:
    frames = []
    traces = load_external_traces(config, data_dir)
    if not traces:
        raise ValueError(f"no external traces found in {data_dir}")
    for trace in traces:
        disclosures = config.disclosures if trace.predicate_length == 1 else ("identity",)
        frames.append(evaluate_trace(config, trace, disclosures, trace.predicate_length == 1))
    return pd.concat(frames, ignore_index=True)


def run_final(config: ExperimentConfig, output_dir: str | Path, data_dir: str | Path | None = None, export_traces: bool = False) -> dict:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    started = time.time()
    if data_dir is None:
        metrics = run_synthetic(config, output, export_traces)
        source = "synthetic"
    else:
        metrics = run_external(config, Path(data_dir))
        source = "external"
    metrics.to_csv(output / "raw_metrics.csv", index=False)
    summary_paths = write_summary_bundle(metrics, output, config)
    manifest = {
        "project": config.project,
        "source": source,
        "started_unix": started,
        "finished_unix": time.time(),
        "elapsed_seconds": time.time() - started,
        "raw_metrics": "raw_metrics.csv",
        "summary_files": summary_paths,
        "config": config_to_dict(config)
    }
    (output / "run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (output / "config.lock.json").write_text(json.dumps(config_to_dict(config), indent=2), encoding="utf-8")
    return manifest


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="iao-run-final")
    parser.add_argument("--config", default="configs/final.json")
    parser.add_argument("--output-dir", default="outputs/final")
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--export-traces", action="store_true")
    args = parser.parse_args(argv)
    config = load_config(args.config)
    manifest = run_final(config, args.output_dir, args.data_dir, args.export_traces)
    print(json.dumps({"output_dir": args.output_dir, "elapsed_seconds": manifest["elapsed_seconds"], "source": manifest["source"]}, indent=2))


if __name__ == "__main__":
    main()
