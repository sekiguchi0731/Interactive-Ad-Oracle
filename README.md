# Interactive Ad Oracle Final Artifact

Final-experiment code repository for **Interactive Targeted Ads as Attribute Inference Oracles: Cost-Efficient Attacks and Platform-Level Defenses**.

This repository contains only the code path needed to reproduce the final manuscript tables and figures: synthetic/public-calibrated user generation, final campaign generation, exposure and interaction simulation, disclosure-policy transforms, Bayesian inference, supervised inference, final metric aggregation, and final report export.

## What this artifact reproduces

| Manuscript item | Output file | Scope | Primary metric |
|---|---|---|---|
| Table VI | `outputs/final/table_vi.csv` and `.md` | 160 campaigns, identity-visible disclosure, Bayesian and supervised attacks | AUC, AUPRC, visible observations per user, confidence crossing |
| Table VII | `outputs/final/table_vii.csv` and `.md` | Disclosure-policy sweep | Bayesian AUC and identity-to-aggregate drop |
| Table VIII | `outputs/final/table_viii.csv` and `.md` | Cost/confidence and predicate granularity | Confidence crossing and AUC |
| Figure 2 data | `outputs/final/campaign_count.csv` and `.md` | Campaign-count sweep | Bayesian AUC and confidence crossing |
| Figure 3 data | `outputs/final/table_vii.csv` and generated PNGs | Disclosure-policy sweep | Bayesian AUC |
| Figure 4 data | `outputs/final/topic_robustness.csv`, `table_viii.csv`, and generated PNGs | Topic robustness and granularity diagnostics | Bayesian AUC |
| Full audit log | `outputs/final/raw_metrics.csv` | All final evaluated runs | All metrics |
| Run lockfile | `outputs/final/config.lock.json` | Exact run configuration | Reproducibility metadata |
| Run manifest | `outputs/final/run_manifest.json` | Runtime, source, output index | Artifact provenance |

## Repository layout

```text
interactive_ad_oracle_final/
├── configs/
│   └── final.json
├── data/
│   └── final/
│       └── README.md
├── metas/
│   ├── data_schema.json
│   ├── final_claims_from_manuscript.json
│   ├── final_experiment.json
│   ├── output_schema.json
│   └── project.json
├── scripts/
│   ├── run_final.py
│   └── summarize_results.py
├── src/
│   └── interactive_ad_oracle/
│       ├── __init__.py
│       ├── attacks.py
│       ├── campaigns.py
│       ├── config.py
│       ├── data.py
│       ├── disclosure.py
│       ├── generator.py
│       ├── metrics.py
│       ├── report.py
│       ├── runner.py
│       ├── simulator.py
│       └── topics.py
├── outputs/
│   └── .gitkeep
├── pyproject.toml
├── requirements.txt
└── README.md
```

## Final experiment matrix

| Dimension | Final value |
|---|---|
| Target label | `health_interest` |
| Users per run | `8000` |
| Campaigns per run | `160` |
| Topic variants | `v1`, `v2`, `v3`, `v4` |
| Simulator seeds | `11`, `17`, `23`, `31`, `43`, `59`, `71` |
| Regimes | `main`, `high_interaction` |
| Core regime-topic-seed runs | `56` |
| Campaign prefixes | `20`, `40`, `80`, `120`, `160` |
| Disclosure policies | `identity`, `type`, `random`, `threshold`, `aggregate` |
| Predicate lengths | `1`, `3` |
| Final attacks | `bayesian`, `supervised` |
| Confidence threshold | `0.70` |

## Installation

### Environment

| Requirement | Version |
|---|---|
| Python | `>=3.10` |
| NumPy | `>=1.24` |
| pandas | `>=2.0` |
| scikit-learn | `>=1.3` |
| Matplotlib | `>=3.7` |

### Install from the repository root

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .
```

The two console commands installed by the package are:

| Command | Purpose |
|---|---|
| `iao-run-final` | Runs the final experiment pipeline and writes raw metrics plus summaries |
| `iao-summarize` | Rebuilds tables and figures from an existing `raw_metrics.csv` |

## Run the final synthetic experiment

```bash
iao-run-final --config configs/final.json --output-dir outputs/final
```

Equivalent direct script command:

```bash
PYTHONPATH=src python scripts/run_final.py --config configs/final.json --output-dir outputs/final
```

The run writes:

```text
outputs/final/
├── raw_metrics.csv
├── table_vi.csv
├── table_vi.md
├── table_vii.csv
├── table_vii.md
├── table_viii.csv
├── table_viii.md
├── campaign_count.csv
├── campaign_count.md
├── topic_robustness.csv
├── topic_robustness.md
├── figures/
├── config.lock.json
└── run_manifest.json
```

## Run with uploaded final-result data

Place the final data in `data/final/`:

```text
data/final/
├── users.csv
└── events.csv
```

Then run:

```bash
iao-run-final --config configs/final.json --data-dir data/final --output-dir outputs/final_external
```

The uploaded-data path uses the same attacks, disclosure transforms, metrics, and table builder as the synthetic path. It only replaces simulator-generated traces with the uploaded event trace.

## Uploaded-data contract

### `users.csv`

| Column | Required | Type | Description |
|---|---:|---|---|
| `user_id` | Yes | integer or string | Stable user key used in `events.csv` |
| `health_interest` | Yes | `0` or `1` | Ground-truth target label for evaluation |
| `split` | Yes | string | One of `train`, `calibration`, `eval` |
| `age_bucket` | No | integer | Optional generated or calibrated feature |
| `gender_bucket` | No | integer | Optional generated or calibrated feature |
| `income_bucket` | No | integer | Optional generated or calibrated feature |
| `region_bucket` | No | integer | Optional generated or calibrated feature |
| `activity` | No | float | Optional activity propensity |
| `reaction_propensity` | No | float | Optional reaction propensity |
| `comment_propensity` | No | float | Optional comment propensity |
| `parent_proxy` | No | `0` or `1` | Optional proxy feature |
| `finance_proxy` | No | float | Optional proxy feature |
| `health_proxy` | No | float | Optional proxy feature |
| `political_proxy` | No | float | Optional proxy feature |

### `events.csv`

| Column | Required | Type | Description |
|---|---:|---|---|
| `user_id` | Yes | integer or string | Must match `users.csv` |
| `campaign_id` | Yes | integer | Campaign index beginning at `0` |
| `interacted` | Yes | boolean or `0/1` | Whether the user interacted with the campaign |
| `interaction_type` | Yes | string | `reaction`, `comment`, `share`, or `none` |
| `regime` | No | string | Defaults to `uploaded` when absent |
| `topic_variant` | No | string | Defaults to `uploaded` when absent |
| `seed` | No | integer | Defaults to `0` when absent |
| `predicate_length` | No | integer | Defaults to `1` when absent |

### Optional `campaigns.csv`

`campaigns.csv` is not required by the evaluator, but it is recommended for auditability.

| Column | Recommended | Description |
|---|---:|---|
| `campaign_id` | Yes | Campaign index |
| `topic_variant` | Yes | Topic-library variant |
| `topic_id` | Yes | Topic identifier |
| `topic_name` | Yes | Human-readable topic name |
| `topic_family` | Yes | Topic family, such as `health` or `finance` |
| `predicate_length` | Yes | Number of predicate clauses |
| `criteria_json` | Yes | Serialized predicate criteria |
| `cost` | Yes | Normalized campaign cost |
| `regime` | Yes | Interaction regime |
| `seed` | Yes | Simulator or data-generation seed |

## Output metric definitions

| Metric | Definition | Used in |
|---|---|---|
| `auc` | Area under ROC curve over held-out evaluation users | Tables VI, VII, VIII; Figures 2–4 |
| `average_precision` | Area under precision-recall curve | Table VI |
| `balanced_accuracy` | Mean of true-positive and true-negative rates at score threshold `0.5` | Raw audit metrics |
| `precision` | Positive predictive value at score threshold `0.5` | Raw audit metrics |
| `recall` | True-positive rate at score threshold `0.5` | Raw audit metrics |
| `posterior_confidence_mean` | Mean of `max(score, 1 - score)` | Raw audit metrics |
| `threshold_crossing_rate` | Fraction of evaluation users with `max(score, 1 - score) >= 0.70` | Tables VI and VIII; Figure 2 |
| `visible_obs_per_user` | Mean visible identity-level observations per evaluation user | Table VI; campaign-count diagnostics |

## Disclosure policies

| Policy name | Released user-level observation |
|---|---|
| `identity` | Every identity-visible interaction is released |
| `type` | Only interaction types in `type_filter_allow` are released |
| `random` | Each identity-visible interaction is released with probability `random_identity_probability` |
| `threshold` | Interactions for a campaign are released only when the campaign interaction count is at least `threshold_k` |
| `aggregate` | No user-indexed observations are released to the evaluated user-level attack |

## Rebuild tables from an existing run

```bash
iao-summarize --metrics outputs/final/raw_metrics.csv --config configs/final.json --output-dir outputs/final
```

Equivalent direct script command:

```bash
PYTHONPATH=src python scripts/summarize_results.py --metrics outputs/final/raw_metrics.csv --config configs/final.json --output-dir outputs/final
```

## Export generated traces

Synthetic traces are not exported by default. To export generated users, campaigns, and event records:

```bash
iao-run-final --config configs/final.json --output-dir outputs/final --export-traces
```

Trace exports are written under:

```text
outputs/final/traces/
```

## Configuration reference

The production configuration lives in `configs/final.json`.

| Key | Meaning | Default final value |
|---|---|---|
| `population_size` | Users per run | `8000` |
| `campaign_count` | Campaigns per run | `160` |
| `topic_variants` | Topic-library variants | `v1`–`v4` |
| `simulator_seeds` | Repeated simulator seeds | `7` seeds |
| `campaign_prefixes` | Prefixes for campaign-count sweep | `20`, `40`, `80`, `120`, `160` |
| `predicate_lengths` | Predicate-granularity sweep | `1`, `3` |
| `disclosures` | Disclosure-policy sweep | `identity`, `type`, `random`, `threshold`, `aggregate` |
| `regimes` | Interaction regimes | `main`, `high_interaction` |
| `confidence_threshold` | Posterior-confidence threshold | `0.70` |
| `train_fraction` | Supervised training split | `0.35` |
| `calibration_fraction` | Bayesian calibration split | `0.25` |
| `smoothing` | Beta smoothing for Bayesian likelihoods | `1.0` |
| `random_identity_probability` | Randomized disclosure probability | `0.65` |
| `threshold_k` | Thresholded-disclosure campaign count | `10` |
| `type_filter_allow` | Types released by type filtering | `comment`, `share` |

## Quality gates

Run these commands before packaging or submitting an artifact:

```bash
python -m compileall src scripts
iao-run-final --config configs/final.json --output-dir outputs/final
iao-summarize --metrics outputs/final/raw_metrics.csv --config configs/final.json --output-dir outputs/final
```

Expected terminal result for the runner is a JSON object containing `output_dir`, `elapsed_seconds`, and `source`.

## Reproducibility notes

| Component | Reproducibility control |
|---|---|
| Population generation | `simulator_seeds` in `configs/final.json` |
| Campaign generation | Topic variant, seed, and predicate length |
| Exposure and interaction traces | Regime, seed, topic variant, predicate length |
| Randomized disclosure | Trace seed and disclosure probability |
| Bayesian attack | Calibration split and smoothing |
| Supervised attack | Fixed train split and deterministic `liblinear` logistic regression |
| Reports | `raw_metrics.csv` plus `config.lock.json` |

## Privacy and ethics boundary

The default path uses generated users and generated event traces. The uploaded-data path should only be used with synthetic, public-calibrated, controlled-account, or consented-account records. Do not place non-consented platform user identities in `data/final/`.

## Citation metadata

Use `metas/project.json` and `metas/final_experiment.json` for artifact registration. Use `metas/final_claims_from_manuscript.json` to cross-check manuscript-level reported values against reproduced outputs.
