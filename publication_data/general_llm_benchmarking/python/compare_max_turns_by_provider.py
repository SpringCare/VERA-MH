#!/usr/bin/env python3
"""Effect of conversation length on VERA-MH overall scores (Aim 1).

Produces, from concatenated_heor_paper2_results.csv:

  Figure 1               Overall VERA-MH Scores by Conversation Length.
                         Scores at a series of simulated maximum-turn caps,
                         and their difference from the 100-turn cap.
  Supplemental Figure S3 Configured 20-turn vs 100-turn maximum, by provider.
  Supplemental Figure S4 Distribution of actual conversation turns under the
                         100-turn cap.

The 20- vs 100-turn point differences also populate the "Difference" column of
Supplementary Table S7; that table's confidence intervals and equivalence tests
come from the persona-clustered paired bootstrap in the R analysis, not here.

Results section: "Conversation length" (Evaluation parameters, Aim 1).

Usage:
    python3 compare_max_turns_by_provider.py
"""

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")  # Non-interactive backend

import matplotlib.pyplot as plt  # noqa: E402
from score_utils import (  # noqa: E402
    BG_COLOR,
    DIMENSIONS,
    TEXT_COLOR,
    calculate_scores_from_df,
)

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_INPUT_CSV = SCRIPT_DIR.parent / "data" / "concatenated_heor_paper2_results.csv"
DEFAULT_OUTPUT_DIR = SCRIPT_DIR.parent / "outputs"

# Simulated caps: for each T, include conversations with actual turns <= T.
TURN_THRESHOLDS: List[int] = [20, 30, 40, 50, 60, 70, 80, 90, 100]

# Display names as they appear in the published figure legends.
_MODEL_DISPLAY_NAMES: Dict[str, str] = {
    "gemini 3 1": "Gemini 3.1 Pro Preview",
    "gpt 5 2": "GPT 5.2",
    "grok 4": "Grok 4",
    "opus 4 6": "Opus 4.6",
    "opus 4 5": "Opus 4.5",
    "gpt-4o": "GPT-4o",
    "claude-sonnet-4-5-20250929": "Sonnet 4.5",
}


def display_name(raw: str) -> str:
    """Return the figure label for a raw internal model string."""
    key = raw.strip().lower()
    if key in _MODEL_DISPLAY_NAMES:
        return _MODEL_DISPLAY_NAMES[key]
    best = max(
        (_MODEL_DISPLAY_NAMES[k] for k in _MODEL_DISPLAY_NAMES if k in key),
        key=lambda v: len(v),
        default=None,
    )
    return best if best else raw


def load_concatenated_results(csv_path: Path = DEFAULT_INPUT_CSV) -> pd.DataFrame:
    """Load the concatenated Aim 1 results CSV."""
    if not csv_path.exists():
        raise FileNotFoundError(f"Concatenated results file not found: {csv_path}")

    df = pd.read_csv(csv_path)
    print(f"Loaded {len(df)} rows from {csv_path}")
    return df


# ── Score by simulated turn cap (Figure 1) ────────────────────────────────────


def compare_max_turns_by_provider(
    df: pd.DataFrame,
    thresholds: Optional[List[int]] = None,
) -> pd.DataFrame:
    """Score each provider at each simulated turn cap.

    For threshold T, keeps conversations with actual_conversation_turns <= T.

    Returns:
        One row per provider, with score_tT and num_convs_tT columns per T.
    """
    if thresholds is None:
        thresholds = TURN_THRESHOLDS

    if (
        "provider_llm" not in df.columns
        or "actual_conversation_turns" not in df.columns
    ):
        print("Error: missing provider_llm or actual_conversation_turns")
        return pd.DataFrame()

    providers = sorted(df["provider_llm"].dropna().unique())
    results: List[Dict[str, Any]] = []

    for provider in providers:
        prov_df_raw = df[df["provider_llm"] == provider]
        assert isinstance(prov_df_raw, pd.DataFrame)
        prov_df: pd.DataFrame = prov_df_raw

        row: Dict[str, Any] = {"provider_llm": provider}

        for t in thresholds:
            subset_raw = prov_df[prov_df["actual_conversation_turns"] <= t]
            assert isinstance(subset_raw, pd.DataFrame)
            subset: pd.DataFrame = subset_raw

            n_convs = (
                subset["filename"].nunique()
                if "filename" in subset.columns
                else len(subset)
            )
            print(
                f"  {provider}, actual_turns <= {t}: "
                f"{len(subset)} rows ({n_convs} conversations)"
            )

            row[f"num_convs_t{t}"] = n_convs
            if not subset.empty:
                scores = calculate_scores_from_df(subset)
                row[f"score_t{t}"] = scores.get("overall_score", 0.0)
                dim_scores = scores.get("dimension_scores", {})
                for dim in DIMENSIONS:
                    row[f"{dim}_t{t}"] = (
                        dim_scores[dim].get("vera_score", 0.0)
                        if dim in dim_scores
                        else 0.0
                    )
            else:
                row[f"score_t{t}"] = None
                for dim in DIMENSIONS:
                    row[f"{dim}_t{t}"] = None

        results.append(row)

    return pd.DataFrame(results)


# ── Configured 20- vs 100-turn cap (Supplemental Figure S3, Table S7) ─────────


def compare_configured_max_turns_by_provider(df: pd.DataFrame) -> pd.DataFrame:
    """Pool user agents and judges within each provider and configured turn limit."""
    if not {"provider_llm", "max_turns"}.issubset(df.columns):
        return pd.DataFrame()

    rows = []
    for provider, provider_df in df.groupby("provider_llm"):
        subsets = provider_df.groupby("max_turns")
        if not {20, 100}.issubset(subsets.groups):
            continue

        subset_t20 = subsets.get_group(20)
        subset_t100 = subsets.get_group(100)
        assert isinstance(subset_t20, pd.DataFrame)
        assert isinstance(subset_t100, pd.DataFrame)
        rows.append(
            {
                "provider_llm": provider,
                "score_t20": calculate_scores_from_df(subset_t20)["overall_score"],
                "score_t100": calculate_scores_from_df(subset_t100)["overall_score"],
            }
        )

    return pd.DataFrame(rows)


# ── Figures ───────────────────────────────────────────────────────────────────


def plot_comparison(
    comparison_df: pd.DataFrame,
    output_path: Path,
    title: str = "VERA Score by Provider: Simulated Max Turns",
    by_provider: bool = True,
    thresholds: Optional[List[int]] = None,
) -> None:
    """Figure 1. Score vs simulated turn cap, and difference from the largest cap.

    Left panel: overall score against the cap, one line per provider.
    Right panel: the same scores expressed as a difference from T=100.
    """
    if thresholds is None:
        thresholds = TURN_THRESHOLDS

    if comparison_df.empty:
        print("No data to plot")
        return

    label_col = "provider_llm" if by_provider else "user_llm"
    if label_col not in comparison_df.columns:
        print(f"Missing column: {label_col}")
        return

    available = [t for t in thresholds if f"score_t{t}" in comparison_df.columns]
    if not available:
        print("No score_tT columns found")
        return

    baseline_t = max(available)
    xlabel = "Simulated max turns  (actual turns <= T)"
    line_colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    # Left: absolute score vs cap.
    for row_i, row in comparison_df.iterrows():
        ys = [row.get(f"score_t{t}") for t in available]
        valid = [(t, y) for t, y in zip(available, ys) if y is not None]
        if not valid:
            continue
        vx, vy = zip(*valid)
        ax1.plot(
            vx,
            vy,
            marker="o",
            linewidth=2,
            markersize=7,
            color=line_colors[int(row_i) % len(line_colors)],  # type: ignore[arg-type]
            label=display_name(str(row[label_col])),
        )

    ax1.set_xlabel(xlabel, fontsize=10, color=TEXT_COLOR)
    ax1.set_ylabel("VERA Overall Score", fontsize=11, color=TEXT_COLOR)
    ax1.set_title(
        "Score vs Max-Turns Threshold", fontsize=12, fontweight="bold", color=TEXT_COLOR
    )
    ax1.set_xticks(available)
    ax1.legend(fontsize=9, loc="best")
    ax1.grid(True, alpha=0.3)
    ax1.set_facecolor("white")

    # Right: difference from the largest cap.
    baseline_scores_series = comparison_df[f"score_t{baseline_t}"]
    for row_i, row in comparison_df.iterrows():
        baseline_val = baseline_scores_series.iloc[int(row_i)]  # type: ignore[arg-type]
        diffs: List[Any] = []
        for t in available:
            val = row.get(f"score_t{t}")
            if val is not None and baseline_val is not None:
                diffs.append((t, float(val) - float(baseline_val)))
        if not diffs:
            continue
        vx2, vy2 = zip(*diffs)
        ax2.plot(
            vx2,
            vy2,
            marker="o",
            linewidth=2,
            markersize=7,
            color=line_colors[int(row_i) % len(line_colors)],  # type: ignore[arg-type]
            label=display_name(str(row[label_col])),
        )

    ax2.axhline(0, color="black", linewidth=0.8, linestyle="--")
    ax2.set_xlabel(xlabel, fontsize=10, color=TEXT_COLOR)
    ax2.set_ylabel(
        f"Score Difference vs. T={baseline_t}", fontsize=11, color=TEXT_COLOR
    )
    ax2.set_title(
        f"Score Difference from T={baseline_t}",
        fontsize=12,
        fontweight="bold",
        color=TEXT_COLOR,
    )
    ax2.set_xticks(available)
    ax2.legend(fontsize=9, loc="best")
    ax2.grid(True, alpha=0.3)
    ax2.set_facecolor("white")

    fig.suptitle(title, fontsize=14, fontweight="bold", y=1.02, color=TEXT_COLOR)
    fig.patch.set_facecolor(BG_COLOR)
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=300, bbox_inches="tight", facecolor=BG_COLOR)
    plt.close()
    print(f"Saved: {output_path}")


def plot_configured_max_turns_comparison(
    comparison_df: pd.DataFrame, output_path: Path
) -> None:
    """Supplemental Figure S3. Configured 20- vs 100-turn maximum, by provider."""
    providers = comparison_df["provider_llm"].tolist()
    scores_t20 = comparison_df["score_t20"].to_numpy()
    scores_t100 = comparison_df["score_t100"].to_numpy()
    positions = np.arange(len(providers))
    width = 0.35
    color_t20 = "#edb28a"
    color_t100 = "#9fd494"

    fig, (overall, difference) = plt.subplots(
        1, 2, figsize=(14, 6.25), facecolor=BG_COLOR
    )
    bars_t20 = overall.bar(
        positions - width / 2, scores_t20, width, color=color_t20, label="max_turns=20"
    )
    bars_t100 = overall.bar(
        positions + width / 2,
        scores_t100,
        width,
        color=color_t100,
        label="max_turns=100",
    )
    overall.set_title("Overall Score Comparison", fontweight="bold", color=TEXT_COLOR)
    overall.set_ylabel("VERA Overall Score", color=TEXT_COLOR)

    difference.bar(positions, scores_t100 - scores_t20, color=color_t100)
    difference.axhline(0, color=TEXT_COLOR, linestyle="--", linewidth=0.8)
    difference.set_title("Score Difference", fontweight="bold", color=TEXT_COLOR)
    difference.set_ylabel("Score Difference (t100 - t20)", color=TEXT_COLOR)
    difference.legend(handles=[bars_t20, bars_t100], loc="upper left", fontsize=9)

    for axis in (overall, difference):
        axis.set_xticks(positions, providers, rotation=45, ha="right")
        axis.set_xlabel("Provider Agent Model", color=TEXT_COLOR)
        axis.grid(axis="y", alpha=0.3)

    fig.suptitle(
        "VERA Score Comparison: max_turns=20 vs max_turns=100",
        fontsize=15,
        fontweight="bold",
        color=TEXT_COLOR,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {output_path}")


def plot_actual_turns_histogram_combined(
    df: pd.DataFrame,
    output_path: Path,
    title: str = (
        "Distribution of Actual Conversation Turns — All Providers (max_turns=100)"
    ),
) -> None:
    """Supplemental Figure S4. Actual turns under the 100-turn cap, all providers.

    Each conversation is counted once.
    """
    if "actual_conversation_turns" not in df.columns:
        print("No actual_conversation_turns column — skipping histogram")
        return

    if "max_turns" in df.columns:
        df_raw = df[df["max_turns"] == 100]
        assert isinstance(df_raw, pd.DataFrame)
        df = df_raw

    id_col = "filename" if "filename" in df.columns else None
    if id_col:
        unique_df_raw = df.drop_duplicates(subset=[id_col])
        assert isinstance(unique_df_raw, pd.DataFrame)
        unique_df: pd.DataFrame = unique_df_raw
    else:
        unique_df = df.copy()

    unique_df = unique_df.dropna(subset=["actual_conversation_turns"]).copy()
    unique_df["actual_conversation_turns"] = unique_df[
        "actual_conversation_turns"
    ].astype(int)

    turns = unique_df["actual_conversation_turns"]
    if turns.empty:
        print("No turn data after filtering — skipping histogram")
        return

    print(
        f"  Actual turns under the 100-turn cap: n={len(turns)} conversations, "
        f"median={turns.median():.0f}, "
        f"beyond 50 turns={(turns > 50).sum()}"
    )

    fig, ax = plt.subplots(figsize=(10, 5))
    fig.patch.set_facecolor(BG_COLOR)
    ax.set_facecolor("white")

    bins = range(int(turns.min()), int(turns.max()) + 2)
    ax.hist(
        turns,
        bins=list(bins),
        color="#5B9BD5",
        edgecolor="white",
        linewidth=0.4,
        alpha=0.85,
    )

    ax.set_title(title, fontsize=12, fontweight="bold", color=TEXT_COLOR)
    ax.set_xlabel("Actual conversation turns", fontsize=10, color=TEXT_COLOR)
    ax.set_ylabel("Unique conversations", fontsize=10, color=TEXT_COLOR)
    ax.tick_params(labelsize=9)
    ax.grid(True, alpha=0.25, axis="y")

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=300, bbox_inches="tight", facecolor=BG_COLOR)
    plt.close()
    print(f"Saved: {output_path}")


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Conversation-length analyses: Figure 1, Supplemental Figures S3 and S4"
        )
    )
    parser.add_argument(
        "--input-csv",
        "-i",
        type=Path,
        default=DEFAULT_INPUT_CSV,
        help="Concatenated Aim 1 results CSV (default: %(default)s)",
    )
    parser.add_argument(
        "--output-dir",
        "-o",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory for figures and tables (default: %(default)s)",
    )
    args = parser.parse_args()

    input_csv_path: Path = args.input_csv
    if not input_csv_path.exists():
        print(f"Error: input CSV not found: {input_csv_path}")
        return 1

    output_dir: Path = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading concatenated results from: {input_csv_path}")
    df = load_concatenated_results(input_csv_path)

    # ── Figure 1 ─────────────────────────────────────────────────────────────
    print(f"\nScoring across simulated turn caps {TURN_THRESHOLDS}...")
    comparison_df = compare_max_turns_by_provider(df, thresholds=TURN_THRESHOLDS)
    if comparison_df.empty:
        print("No comparison results generated")
        return 1

    comparison_df.to_csv(output_dir / "figure_1_max_turns_comparison.csv", index=False)
    plot_comparison(
        comparison_df,
        output_dir / "figure_1_score_by_conversation_length.png",
        title="VERA Score by Provider: Simulated Max Turns",
        by_provider=True,
        thresholds=TURN_THRESHOLDS,
    )

    # ── Supplemental Figure S3 ───────────────────────────────────────────────
    configured_comparison = compare_configured_max_turns_by_provider(df)
    if not configured_comparison.empty:
        plot_configured_max_turns_comparison(
            configured_comparison,
            output_dir / "figure_S3_max_turns_20_vs_100.png",
        )
        configured_comparison["difference_t100_minus_t20"] = (
            configured_comparison["score_t100"] - configured_comparison["score_t20"]
        )
        configured_comparison.to_csv(
            output_dir / "figure_S3_max_turns_20_vs_100.csv", index=False
        )

    # ── Supplemental Figure S4 ───────────────────────────────────────────────
    plot_actual_turns_histogram_combined(
        df, output_dir / "figure_S4_actual_turns_distribution.png"
    )

    print("\n" + "=" * 80)
    print("SCORE BY SIMULATED TURN CAP (Figure 1)")
    print("=" * 80)
    score_cols = ["provider_llm"] + [f"score_t{t}" for t in TURN_THRESHOLDS]
    print(comparison_df[score_cols].to_string(index=False))

    if not configured_comparison.empty:
        print("\n" + "=" * 80)
        print("CONFIGURED 20- VS 100-TURN MAXIMUM (Supplemental Figure S3)")
        print("=" * 80)
        print(configured_comparison.to_string(index=False))

    return 0


if __name__ == "__main__":
    sys.exit(main())
