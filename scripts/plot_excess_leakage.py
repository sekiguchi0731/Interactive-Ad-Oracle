"""Recreate the two excess leakage figures from the experiment CSVs."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import FormatStrFormatter, NullLocator
from numpy.typing import NDArray

DEFAULT_DIR: Path = Path("outputs/excess_leakage")
INK: str = "#16334c"
TEAL: str = "#007d73"
GRID: str = "#dce5ea"
JAPANESE_FONTS: tuple[str, ...] = ("Hiragino Sans W3", "Noto Sans CJK JP", "Yu Gothic")


def label(japanese: str, english: str, use_japanese: bool) -> str:
    return japanese if use_japanese else english


def plot_toy(data: pd.DataFrame, output: Path, use_japanese: bool) -> None:
    """Plot the toy model's measured and theoretical AUC and excess leakage."""
    data = data.sort_values("rho", ascending=False)
    rho: NDArray[np.float64] = np.asarray(data["rho"], dtype=float)
    auc: NDArray[np.float64] = np.asarray(data["auc_k"], dtype=float)
    auc_theory: NDArray[np.float64] = np.asarray(data["auc_k_theory"], dtype=float)
    theory_rho: NDArray[np.float64] = np.geomspace(rho.min(), rho.max(), 240)
    delta: NDArray[np.float64] = np.asarray(data["delta"], dtype=float)
    delta_se: NDArray[np.float64] = np.asarray(data["delta_se"], dtype=float)
    fig: Figure = plt.figure(figsize=(10.6, 4.55))
    auc_ax: Axes = fig.add_subplot(1, 2, 1)
    delta_ax: Axes = fig.add_subplot(1, 2, 2)
    fig.subplots_adjust(left=0.07, right=0.98, top=0.77, bottom=0.24, wspace=0.20)
    fig.text(0.03, 0.91, label("2広告モデルでの識別精度と超過漏洩",
                              "Ranking performance and excess leakage in the two-ad model",
                              use_japanese), fontsize=16)
    for ax in (auc_ax, delta_ax):
        ax.set_xscale("log")
        ax.set_xlim(rho.max() * 1.2, rho.min() * 0.8)
        ax.set_xticks(rho, labels=[f"{value:g}" for value in rho])
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_xlabel(label(r"保持率 $\rho$（対数目盛）", r"Retention rate $\rho$ (log scale)", use_japanese))
        ax.grid(axis="y", color=GRID)
        ax.spines[["top", "right", "left"]].set_visible(False)

    auc_ax.set_title(label("ROC-AUC（個人化配信）", "ROC-AUC under personalized delivery", use_japanese), loc="left")
    auc_ax.axhline(0.5, color="#8091a0", linestyle=":", linewidth=1)
    # The theoretical AUC is linear in rho before applying the log scale.
    auc_ax.plot(theory_rho, np.interp(theory_rho, rho[::-1], auc_theory[::-1]), "--", color=INK)
    auc_ax.scatter(rho, auc, color=TEAL, edgecolors="white", zorder=3)
    auc_ax.annotate(f"{auc[-1]:.4f}", (rho[-1], auc[-1]), xytext=(-2, 12),
                    textcoords="offset points", ha="right", color=TEAL)

    delta_ax.set_title(label(r"超過漏洩 $\Delta_E$（自然対数）", r"Excess leakage $\Delta_E$ (natural log)",
                             use_japanese), loc="left")
    delta_ax.plot(rho, data["delta_theory"], "--", color=INK)
    delta_ax.errorbar(rho, delta, yerr=1.96 * delta_se, fmt="o", color=TEAL, capsize=3, zorder=3)
    delta_ax.set_ylim(bottom=0)
    fig.legend(
        [Line2D([], [], ls="--", color=INK), Line2D([], [], ls="", marker="o", color=TEAL)],
        [label("理論値", "Theory", use_japanese), label("実測値", "Simulation", use_japanese)],
        ncol=2, loc="upper right", frameon=False,
    )
    fig.text(0.03, 0.045, label(
        "右図の縦線は、両方策の対応を考慮した各保持率の近似95%信頼区間。",
        "Error bars show pointwise approximate 95% confidence intervals accounting for paired draws.",
        use_japanese,
    ), fontsize=9)
    fig.savefig(output, dpi=175, facecolor="white")
    plt.close(fig)


def plot_campaigns(data: pd.DataFrame, output: Path, use_japanese: bool) -> None:
    """Plot the absolute and signed model excess leakage across campaigns."""
    # The model likelihood ratios are invariant to positive retention rates.
    campaigns: pd.DataFrame = data.loc[data["rho"] == 1.0].sort_values("campaign_id")
    if campaigns.empty:
        raise ValueError("li_campaigns.csv must contain rows with rho=1.0")
    campaign_ids: NDArray[np.int64] = np.asarray(campaigns["campaign_id"], dtype=np.int64)
    delta: NDArray[np.float64] = np.asarray(campaigns["delta_model"], dtype=float)
    absolute_delta: NDArray[np.float64] = np.asarray(campaigns["abs_delta_model"], dtype=float)
    maximum: float = float(absolute_delta.max())
    ties: int = int(np.count_nonzero(np.isclose(absolute_delta, maximum, rtol=0, atol=1e-12)))
    bin_count: int = max(10, int(np.ceil(maximum * 100)))
    edges: NDArray[np.float64] = np.arange(bin_count + 1) / 100
    counts: NDArray[np.int64] = np.histogram(absolute_delta, bins=edges)[0]

    fig: Figure = plt.figure(figsize=(11, 4.65))
    hist_ax: Axes = fig.add_subplot(1, 2, 1)
    signed_ax: Axes = fig.add_subplot(1, 2, 2)
    fig.subplots_adjust(left=0.07, right=0.98, top=0.77, bottom=0.23, wspace=0.22)
    fig.text(0.03, 0.91, label(f"全{len(campaigns)}広告の超過漏洩",
                              f"Excess leakage across all {len(campaigns)} campaigns",
                              use_japanese), fontsize=16)
    for ax in (hist_ax, signed_ax):
        ax.set_axisbelow(True)
        ax.grid(axis="y", color=GRID)
        ax.spines[["top", "right", "left"]].set_visible(False)

    hist_ax.set_title(label("絶対値の分布（広告数）", "Distribution of absolute excess leakage", use_japanese), loc="left")
    hist_ax.bar_label(hist_ax.bar(edges[:-1] + 0.005, counts, width=0.0093, color=TEAL), padding=2)
    hist_ax.set_ylim(0, max(counts) * 1.16)
    hist_ax.xaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    hist_ax.set_xlabel(r"$|\Delta_{E_j}|$")

    signed_ax.set_title(label(r"各広告の $\Delta_{E_j}$（符号付き）", r"Signed $\Delta_{E_j}$ by campaign",
                              use_japanese), loc="left")
    signed_ax.axhline(0, color="#8091a0", linewidth=1)
    signed_ax.scatter(campaign_ids, delta, color=TEAL, s=22, edgecolors="white", linewidths=0.4)
    reference: NDArray[np.bool_] = campaign_ids == 0
    if reference.any():
        signed_ax.scatter(campaign_ids[reference], delta[reference], marker="D", color="#b8461c", zorder=3, label="ID 0")
        signed_ax.legend(loc="lower left", frameon=False)
    signed_ax.margins(y=0.23)
    signed_ax.text(0.5, 0.98, label(f"最大絶対値 {maximum:.6f}（{ties}件）",
                                   f"Maximum absolute value {maximum:.6f} ({ties} campaigns)",
                                   use_japanese), transform=signed_ax.transAxes, ha="center", va="top", fontsize=9)
    signed_ax.set_xlabel(label("広告 ID", "Campaign ID", use_japanese))
    fig.text(0.03, 0.045, label(
        "保持率によらず同じ分布。トピックと配信条件が同一でも、広告 ID ごとに1件とした。",
        "The distribution is invariant to retention. Campaigns with identical settings are counted by ID.",
        use_japanese,
    ), fontsize=9)
    fig.savefig(output, dpi=175, facecolor="white")
    plt.close(fig)


def main() -> None:
    parser: argparse.ArgumentParser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_DIR, help="Directory containing the experiment CSVs")
    parser.add_argument("--output-dir", type=Path, help="Where to write figures (defaults to the input directory)")
    args: argparse.Namespace = parser.parse_args()
    input_dir: Path = args.input_dir
    output_dir: Path = args.output_dir if args.output_dir is not None else input_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    matplotlib.use("Agg")
    available_fonts: set[str] = set(font_manager.get_font_names())
    font: str | None = next((name for name in JAPANESE_FONTS if name in available_fonts), None)
    if font is not None:
        plt.rcParams["font.family"] = [font, "DejaVu Sans"]
    plt.rcParams["text.color"] = INK
    plot_toy(pd.read_csv(input_dir / "toy.csv"), output_dir / "toy_auc_delta.png", font is not None)
    plot_campaigns(pd.read_csv(input_dir / "li_campaigns.csv"), output_dir / "li_delta_distribution.png", font is not None)


if __name__ == "__main__":
    main()
