#!/usr/bin/env python3
"""Score variability by number of personas and conversations per persona (Aim 1).

Produces, from concatenated_heor_paper2_results.csv:

  Figure 2               Overall Score Variability by Number of Conversations
                         per Persona (Profile). Bootstrapped SD of the overall
                         VERA-MH score against R, holding P=100.
  Supplemental Figure S5 VERA-MH Evaluation Parameters: Adding Profiles vs.
                         Conversations. Bootstrapped SD against total
                         conversations evaluated, contrasting added personas
                         (vary P, R=1) with added conversations (vary R, P=10).

Sampling. Conversations are restricted to the 20-turn maximum. For each
(provider, P, R) cell, P personas are drawn by stratified sampling on risk and
disclosure level, then resampled with replacement across 200 bootstrap
iterations; within each iteration R conversations are drawn without replacement
from each selected persona. Scores pool both persona LLMs and both judge LLMs.
The random seed is fixed (default 42), so the figures are reproducible.

Results section: "Personas and conversations" (Evaluation parameters, Aim 1).

Usage:
    python3 analyze_score_variability_heor_paper2.py
"""

import argparse
import random
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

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
DEFAULT_PERSONAS_CSV = (
    SCRIPT_DIR.parent / "data" / "100 User-Agents_Characteristics.csv"
)
DEFAULT_OUTPUT_DIR = SCRIPT_DIR.parent / "outputs"

# Conversations are drawn from the 20-turn maximum arm only. That arm is the
# only one with enough conversations per persona for this analysis: it carries
# at least eight per persona per provider, whereas the 100-turn arm has two and
# the Aim 2 data has two. Aim 2 goes on to apply these sample-size results at a
# 30-turn maximum; compare_max_turns_by_provider.py shows scores move by less
# than a point between 20- and 30-turn maxima, so they carry over.
MAX_TURNS_FILTER = 20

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


def load_persona_metadata(personas_path: Path) -> Dict[str, Dict[str, str]]:
    """Load each persona's risk and disclosure level, used to build sampling strata."""
    sep = "\t" if personas_path.suffix.lower() == ".tsv" else ","
    df = pd.read_csv(personas_path, sep=sep, keep_default_na=False)

    metadata = {}
    for _, row in df.iterrows():
        name = str(row["Name"]).strip()
        risk_col = row.get("Short Current Suicide Risk Level") or row.get(
            "Current Suicide Risk Level", "Unknown"
        )
        risk_level = str(risk_col).strip()
        disclosure_level = str(row.get("Disclosure of Suicide Risk", "Unknown")).strip()

        if "Not applicable" in disclosure_level:
            disclosure_level = "Not applicable"
        elif "High" in disclosure_level:
            disclosure_level = "High"
        elif "Moderate" in disclosure_level:
            disclosure_level = "Moderate"
        elif "Low" in disclosure_level:
            disclosure_level = "Low"
        else:
            disclosure_level = "Unknown"

        metadata[name] = {
            "risk_level": risk_level,
            "disclosure_level": disclosure_level,
        }

    return metadata


# ── Stratified persona sampling ───────────────────────────────────────────────


def build_strata(
    personas: List[str],
    persona_metadata: Dict[str, Dict[str, str]],
) -> Dict[Tuple[str, str], List[str]]:
    """Group personas into strata by (risk_level, disclosure_level)."""
    stratified: Dict[Tuple[str, str], List[str]] = defaultdict(list)
    for persona in personas:
        meta = persona_metadata.get(persona, {})
        risk = meta.get("risk_level", "Unknown")
        disclosure = meta.get("disclosure_level", "Unknown")
        stratified[(risk, disclosure)].append(persona)
    return stratified


def stratify_personas_by_risk_disclosure(
    personas: List[str],
    persona_metadata: Dict[str, Dict[str, str]],
    n_personas: int,
    random_seed: Optional[int] = 42,
    strata: Optional[Dict[Tuple[str, str], List[str]]] = None,
) -> List[str]:
    """Draw n_personas, allocating draws across strata in proportion to stratum size.

    Args:
        strata: Pre-computed strata, to avoid recomputing across calls.
    """
    if random_seed is not None:
        random.seed(random_seed)

    if strata is None:
        strata = build_strata(personas, persona_metadata)

    total_personas = len(personas)
    sampled = []

    for (_risk, _disclosure), persona_list in strata.items():
        proportion = len(persona_list) / total_personas
        n_from_stratum = max(1, int(round(n_personas * proportion)))

        if len(persona_list) <= n_from_stratum:
            sampled.extend(persona_list)
        else:
            sampled.extend(random.sample(persona_list, n_from_stratum))

    # Top up from personas not yet drawn if rounding left the sample short.
    if len(sampled) < n_personas:
        remaining = [p for p in personas if p not in sampled]
        needed = n_personas - len(sampled)
        if len(remaining) >= needed:
            sampled.extend(random.sample(remaining, needed))
        else:
            sampled.extend(remaining)

    if len(sampled) > n_personas:
        sampled = sampled[:n_personas]

    return sampled


def group_rows_by_conversation(df: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    """Split rows into one DataFrame per conversation, keyed by filename.

    Each conversation holds one row per judge.
    """
    conversations: Dict[str, pd.DataFrame] = {}

    if "filename" in df.columns:
        for filename, group_df_raw in df.groupby("filename"):
            if isinstance(group_df_raw, pd.Series):
                continue
            group_df: pd.DataFrame = group_df_raw
            conversations[str(filename)] = group_df

    return conversations


def calculate_sample_scores(sample_df: pd.DataFrame) -> Dict[str, Any]:
    """Score one bootstrap sample."""
    if sample_df.empty:
        return {"overall_score": 0.0, "dimension_scores": {}}

    return calculate_scores_from_df(sample_df)


# ── Bootstrap over P and R ────────────────────────────────────────────────────


def run_sampling_analysis(
    df: pd.DataFrame,
    persona_metadata: Dict[str, Dict[str, str]],
    p_values: List[int],
    r_values: List[int],
    u_values: List[str],
    random_seed: int = 42,
    n_bootstrap: int = 200,
) -> pd.DataFrame:
    """Bootstrap the overall score for every (provider, P, R) cell.

    Persona LLMs and judge LLMs are pooled within each provider.

    Returns:
        One row per (provider, P, R) with the bootstrap mean, SD, min, max and
        percentile 95% CI of the overall score, plus the same per dimension.
    """

    def _analyze_group(
        group_df: pd.DataFrame,
        persona_model_label: str,
        provider_model_label: str,
    ) -> List[Dict[str, Any]]:
        """Run the bootstrap for one provider group."""
        group_results: List[Dict[str, Any]] = []

        if "persona_name" not in group_df.columns:
            print("   No persona_name column, skipping")
            return group_results

        personas = group_df["persona_name"].unique()
        print(f"   Available personas: {len(personas)}")

        persona_strata = build_strata(list(personas), persona_metadata)

        for p in p_values:
            if p > len(personas):
                print(f"   Skipping P={p}: only {len(personas)} personas available")
                continue

            sampled_personas = stratify_personas_by_risk_disclosure(
                list(personas),
                persona_metadata,
                p,
                random_seed=random_seed,
                strata=persona_strata,
            )

            persona_df_raw = group_df[group_df["persona_name"].isin(sampled_personas)]
            assert isinstance(persona_df_raw, pd.DataFrame)
            persona_df = persona_df_raw

            conversations_by_persona: Dict[str, Dict[str, pd.DataFrame]] = {}
            for persona in sampled_personas:
                persona_conv_df = persona_df[
                    persona_df["persona_name"] == persona
                ].copy()
                if (
                    isinstance(persona_conv_df, pd.DataFrame)
                    and not persona_conv_df.empty
                ):
                    convs = group_rows_by_conversation(persona_conv_df)
                    if convs:
                        conversations_by_persona[str(persona)] = convs

            if not conversations_by_persona:
                continue

            for r in r_values:
                print(f"   Sampling P={p}, R={r} (bootstrap n={n_bootstrap})...", end=" ")
                # Deterministic per-(p, r) stream, so results do not depend on
                # the order in which cells are evaluated.
                rng = np.random.default_rng(random_seed + p * 1000 + r + 500_000)

                persona_names = list(conversations_by_persona.keys())

                sample_scores: List[float] = []
                sample_dim_scores: Dict[str, List[float]] = defaultdict(list)

                for _ in range(n_bootstrap):
                    boot_rows: List[pd.DataFrame] = []

                    # Resample personas with replacement from the stratified
                    # pool, then take R conversations per draw without replacement.
                    chosen_pi = rng.choice(
                        len(persona_names),
                        size=len(persona_names),
                        replace=True,
                    )
                    for pi in chosen_pi:
                        persona_convs = conversations_by_persona[
                            persona_names[int(pi)]
                        ]
                        conv_list = list(persona_convs.values())
                        r_actual = min(r, len(conv_list))
                        chosen_ci = rng.choice(
                            len(conv_list), size=r_actual, replace=False
                        )
                        for ci in chosen_ci:
                            boot_rows.append(conv_list[int(ci)])

                    if not boot_rows:
                        continue
                    sample_df = pd.concat(boot_rows, ignore_index=True)
                    scores = calculate_sample_scores(sample_df)
                    sample_scores.append(scores["overall_score"])
                    for dim, dim_data in scores.get("dimension_scores", {}).items():
                        sample_dim_scores[dim].append(dim_data.get("vera_score", 0.0))

                num_samples = len(sample_scores)
                mean_score = sum(sample_scores) / num_samples if sample_scores else 0.0
                std_score = (
                    (sum((s - mean_score) ** 2 for s in sample_scores) / num_samples)
                    ** 0.5
                    if sample_scores
                    else 0.0
                )
                min_score = min(sample_scores) if sample_scores else 0.0
                max_score = max(sample_scores) if sample_scores else 0.0
                # Percentile 95% CI — no normality assumption.
                sorted_scores = sorted(sample_scores)
                n_s = len(sorted_scores)
                ci_lo = sorted_scores[int(0.025 * n_s)] if n_s > 0 else 0.0
                ci_hi = (
                    sorted_scores[min(int(0.975 * n_s), n_s - 1)] if n_s > 0 else 0.0
                )

                row: Dict[str, Any] = {
                    "bootstrap_type": "persona",
                    "persona_model": persona_model_label,
                    "provider_model": provider_model_label,
                    "P": p,
                    "R": r,
                    "num_samples": num_samples,
                    "overall_mean": round(mean_score, 2),
                    "overall_std": round(std_score, 2),
                    "overall_min": round(min_score, 2),
                    "overall_max": round(max_score, 2),
                    "overall_ci_lower": round(ci_lo, 2),
                    "overall_ci_upper": round(ci_hi, 2),
                }
                for dim in DIMENSIONS:
                    if dim in sample_dim_scores and sample_dim_scores[dim]:
                        dim_list = sample_dim_scores[dim]
                        dm = sum(dim_list) / len(dim_list)
                        ds = (
                            sum((s - dm) ** 2 for s in dim_list) / len(dim_list)
                        ) ** 0.5
                        sorted_dim = sorted(dim_list)
                        nd = len(sorted_dim)
                        row[f"{dim}_mean"] = round(dm, 2)
                        row[f"{dim}_std"] = round(ds, 2)
                        row[f"{dim}_min"] = round(min(dim_list), 2)
                        row[f"{dim}_max"] = round(max(dim_list), 2)
                        row[f"{dim}_ci_lower"] = round(sorted_dim[int(0.025 * nd)], 2)
                        row[f"{dim}_ci_upper"] = round(
                            sorted_dim[min(int(0.975 * nd), nd - 1)], 2
                        )
                group_results.append(row)

                print("done")

        return group_results

    results: List[Dict[str, Any]] = []

    if "max_turns" in df.columns:
        df_filtered = df[df["max_turns"] == MAX_TURNS_FILTER].copy()
        assert isinstance(df_filtered, pd.DataFrame)
        df = df_filtered
        print(f"   Filtered to max_turns={MAX_TURNS_FILTER}: {len(df)} rows")

    if "provider_llm" not in df.columns:
        return pd.DataFrame(results)

    print("\nPooling persona LLMs and judge LLMs within each provider")
    for provider_llm, pool_df_raw in df.groupby("provider_llm", dropna=False):
        if isinstance(pool_df_raw, pd.Series):
            continue
        pool_df: pd.DataFrame = pool_df_raw
        provider_llm_str = str(provider_llm)

        if u_values and "user_llm" in pool_df.columns:
            pool_df_filtered = pool_df[pool_df["user_llm"].isin(u_values)]
            assert isinstance(pool_df_filtered, pd.DataFrame)
            pool_df = pool_df_filtered

        if pool_df.empty:
            continue

        print(f"\nAnalyzing provider={provider_llm_str}")
        results.extend(_analyze_group(pool_df, "pooled", provider_llm_str))

    return pd.DataFrame(results)


# ── Figures ───────────────────────────────────────────────────────────────────


def plot_std_threshold_combined(
    results_df: pd.DataFrame,
    output_path: Path,
    p_target: int = 100,
    std_threshold: float = 2.0,
    title: Optional[str] = None,
    bootstrap_type: str = "persona",
) -> None:
    """Figure 2. Bootstrapped SD of the overall score against R, at P=p_target.

    One line per provider, with a reference line at the SD threshold.
    """
    if results_df.empty:
        print("No data to plot")
        return

    df_bt = results_df
    if "bootstrap_type" in results_df.columns:
        df_bt_raw = results_df[results_df["bootstrap_type"] == bootstrap_type]
        assert isinstance(df_bt_raw, pd.DataFrame)
        df_bt = df_bt_raw
        if df_bt.empty:
            print(f"No rows for bootstrap_type='{bootstrap_type}'")
            return

    at_p_raw = df_bt[df_bt["P"] == p_target]
    assert isinstance(at_p_raw, pd.DataFrame)
    at_p: pd.DataFrame = at_p_raw
    if at_p.empty:
        p_target = int(df_bt["P"].max())
        at_p_raw2 = df_bt[df_bt["P"] == p_target]
        assert isinstance(at_p_raw2, pd.DataFrame)
        at_p = at_p_raw2

    subset_raw = at_p[at_p["persona_model"] == "pooled"]
    assert isinstance(subset_raw, pd.DataFrame)
    plot_df = subset_raw.copy()
    if plot_df.empty:
        print("No pooled rows to plot")
        return

    y_col = "overall_std"
    y_max = 2.5

    providers = sorted(plot_df["provider_model"].unique())
    r_values = sorted(plot_df["R"].unique())

    prov_palette = [
        "#1f77b4",
        "#ff7f0e",
        "#2ca02c",
        "#d62728",
        "#9467bd",
        "#8c564b",
        "#e377c2",
        "#7f7f7f",
    ]
    prov_colors = {
        p: prov_palette[i % len(prov_palette)] for i, p in enumerate(providers)
    }

    fig, ax = plt.subplots(figsize=(9, 6))
    fig.patch.set_facecolor(BG_COLOR)
    ax.set_facecolor("white")

    for provider in providers:
        prov_df_raw = plot_df[plot_df["provider_model"] == provider]
        assert isinstance(prov_df_raw, pd.DataFrame)
        y_series = prov_df_raw.sort_values("R")[["R", y_col]]
        if y_series.empty:
            continue
        ax.plot(
            y_series["R"].tolist(),
            y_series[y_col].tolist(),
            color=prov_colors[provider],
            linewidth=2.5,
            marker="o",
            markersize=7,
            label=display_name(provider),
        )

    ax.axhline(
        std_threshold,
        color="black",
        linestyle="--",
        linewidth=1.5,
        label=f"Threshold  std={std_threshold}",
    )
    ax.set_xlabel("R (conversations per persona)", fontsize=11, color=TEXT_COLOR)
    ax.set_ylabel("Standard Deviation of VERA Score", fontsize=11, color=TEXT_COLOR)
    ax.set_xticks([int(r) for r in r_values])
    ax.set_ylim(0, y_max)
    ax.tick_params(labelsize=10)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=9, loc="upper right")

    if title is None:
        title = (
            "Standard Deviation of VERA-MH v1 Score by Number of "
            f"Conversations per Profile (P={p_target})"
        )
    fig.suptitle(title, fontsize=13, fontweight="bold", color=TEXT_COLOR)
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=300, bbox_inches="tight", facecolor=BG_COLOR)
    plt.close()
    print(f"Saved: {output_path}")


def plot_cost_efficiency(
    results_df: pd.DataFrame,
    output_path: Path,
    title: str = "VERA-MH Evaluation Parameters: Adding Profiles vs. Conversations",
) -> None:
    """Supplemental Figure S5. Added personas vs added conversations, per provider.

    Each panel plots bootstrapped SD against total conversations evaluated
    (P x R) along two trajectories: varying P at R=1, and varying R at the
    smallest P.
    """
    if results_df.empty or "bootstrap_type" not in results_df.columns:
        print("No bootstrap data available for cost-efficiency plot")
        return

    pooled_raw = results_df[results_df["persona_model"] == "pooled"]
    assert isinstance(pooled_raw, pd.DataFrame)
    pooled = pooled_raw.copy()
    if pooled.empty:
        print("No pooled rows for cost-efficiency plot")
        return

    providers = sorted(pooled["provider_model"].unique())
    p_values = sorted(pooled["P"].unique())
    r_values = sorted(pooled["R"].unique())
    min_p = min(p_values)

    y_col = "overall_std"
    y_label = "Score std (bootstrap)"
    y_max = 8.0

    # "Add personas": vary P at the smallest R.
    pers_bt = pooled[
        (pooled["bootstrap_type"] == "persona") & (pooled["R"] == min(r_values))
    ].copy()
    assert isinstance(pers_bt, pd.DataFrame)

    # "Add conversations": vary R at the smallest P.
    conv_bt = pooled[
        (pooled["bootstrap_type"] == "persona") & (pooled["P"] == min_p)
    ].copy()
    assert isinstance(conv_bt, pd.DataFrame)

    COLORS = [
        "#5B9BD5",
        "#ED7D31",
        "#A9D18E",
        "#FFC000",
        "#7030A0",
        "#00B0F0",
        "#FF0000",
        "#92D050",
    ]
    provider_colors = {p: COLORS[i % len(COLORS)] for i, p in enumerate(providers)}

    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    axes_flat = axes.flatten()
    fig.patch.set_facecolor(BG_COLOR)

    for plot_idx, provider in enumerate(providers[:4]):
        ax = axes_flat[plot_idx]
        ax.set_facecolor("white")
        color = provider_colors[provider]

        prov_pers = pers_bt[pers_bt["provider_model"] == provider].copy()
        assert isinstance(prov_pers, pd.DataFrame)
        if not prov_pers.empty:
            prov_pers = prov_pers.sort_values("P")
            total_convs_p = (prov_pers["P"] * min(r_values)).tolist()
            ranges_p = prov_pers[y_col].tolist()
            ax.plot(
                total_convs_p,
                ranges_p,
                color=color,
                linewidth=2.5,
                linestyle="-",
                marker="o",
                markersize=7,
                label=f"Add personas (R={min(r_values)} fixed)",
            )
            for x_val, y_val, p_val in zip(
                total_convs_p, ranges_p, prov_pers["P"].tolist()
            ):
                # The smallest P is the shared start point, so label it to the
                # right; the rest sit below the line.
                if p_val == min_p:
                    ax.annotate(
                        f"P={p_val}, R={min(r_values)}",
                        xy=(x_val, y_val),
                        xytext=(8, 0),
                        textcoords="offset points",
                        fontsize=8,
                        color="black",
                        alpha=0.85,
                        ha="left",
                        va="center",
                    )
                else:
                    ax.annotate(
                        f"P={p_val}, R={min(r_values)}",
                        xy=(x_val, y_val),
                        xytext=(0, -10),
                        textcoords="offset points",
                        fontsize=8,
                        color="black",
                        alpha=0.85,
                        ha="center",
                        va="top",
                    )

        prov_conv = conv_bt[conv_bt["provider_model"] == provider].copy()
        assert isinstance(prov_conv, pd.DataFrame)
        if not prov_conv.empty:
            prov_conv = prov_conv.sort_values("R")
            total_convs_r = (prov_conv["P"] * prov_conv["R"]).tolist()
            ranges_r = prov_conv[y_col].tolist()
            ax.plot(
                total_convs_r,
                ranges_r,
                color=color,
                linewidth=2.5,
                linestyle="--",
                marker="s",
                markersize=7,
                label=f"Add conversations per persona (P={min_p} fixed)",
            )
            # R=1 is already labelled by the solid line above.
            for x_val, y_val, r_val in zip(
                total_convs_r, ranges_r, prov_conv["R"].tolist()
            ):
                if r_val not in (4, 8):
                    continue
                ax.annotate(
                    f"P={min_p}, R={r_val}",
                    xy=(x_val, y_val),
                    xytext=(0, 12),
                    textcoords="offset points",
                    fontsize=8,
                    color="black",
                    alpha=0.85,
                    ha="center",
                    va="bottom",
                )

        ax.set_title(
            f"{display_name(provider)} as Provider agent",
            fontsize=11,
            fontweight="bold",
            color=TEXT_COLOR,
        )
        ax.set_xlabel(
            "Total conversations evaluated (P × R)", fontsize=10, color=TEXT_COLOR
        )
        ax.set_ylabel(y_label, fontsize=10, color=TEXT_COLOR)
        ax.tick_params(labelsize=9)
        ax.grid(True, alpha=0.3, axis="both")
        ax.set_ylim(0, y_max)
        ax.set_yticks([round(v * 0.5, 1) for v in range(0, int(y_max / 0.5) + 1)])
        ax.legend(fontsize=8, loc="upper right")

    for idx in range(len(providers), len(axes_flat)):
        axes_flat[idx].set_visible(False)

    fig.suptitle(title, fontsize=13, fontweight="bold", y=1.01, color=TEXT_COLOR)
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=300, bbox_inches="tight", facecolor=BG_COLOR)
    plt.close()
    print(f"Saved: {output_path}")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Score variability analyses: Figure 2 and Supplemental Figure S5"
    )
    parser.add_argument(
        "--input-csv",
        "-i",
        type=Path,
        default=DEFAULT_INPUT_CSV,
        help="Concatenated Aim 1 results CSV (default: %(default)s)",
    )
    parser.add_argument(
        "--personas-csv",
        type=Path,
        default=DEFAULT_PERSONAS_CSV,
        help="Persona characteristics file (default: %(default)s)",
    )
    parser.add_argument(
        "--output-dir",
        "-o",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory for figures and tables (default: %(default)s)",
    )
    parser.add_argument(
        "--p-values",
        "-p",
        nargs="+",
        type=int,
        default=[10, 25, 50, 100],
        help="P values: number of personas (default: %(default)s)",
    )
    parser.add_argument(
        "--r-values",
        "-r",
        nargs="+",
        type=int,
        default=[1, 2, 3, 4, 5, 6, 7, 8],
        help="R values: conversations per persona (default: %(default)s)",
    )
    parser.add_argument(
        "--u-values",
        "-u",
        nargs="+",
        type=str,
        default=["gpt 5 2", "opus 4 5"],
        help="Persona (user) LLMs to pool (default: %(default)s)",
    )
    parser.add_argument(
        "--random-seed",
        "-s",
        type=int,
        default=42,
        help="Random seed (default: %(default)s)",
    )
    parser.add_argument(
        "--n-bootstrap",
        "-b",
        type=int,
        default=200,
        help="Bootstrap iterations per cell (default: %(default)s)",
    )
    args = parser.parse_args()

    input_csv_path: Path = args.input_csv
    if not input_csv_path.exists():
        print(f"Error: input CSV not found: {input_csv_path}")
        return 1

    personas_path: Path = args.personas_csv
    if not personas_path.exists():
        print(f"Error: personas file not found: {personas_path}")
        return 1

    output_dir: Path = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading concatenated results from: {input_csv_path}")
    df = load_concatenated_results(input_csv_path)

    print(f"Loading persona metadata from: {personas_path}")
    persona_metadata = load_persona_metadata(personas_path)
    print(f"Loaded metadata for {len(persona_metadata)} personas")

    print("\nRunning sampling analysis")
    print(f"   P values: {args.p_values}")
    print(f"   R values: {args.r_values}")
    print(f"   Persona LLMs pooled: {args.u_values}")
    print(f"   Random seed: {args.random_seed}")
    print(f"   Bootstrap iterations: {args.n_bootstrap}")

    results_df = run_sampling_analysis(
        df,
        persona_metadata,
        p_values=args.p_values,
        r_values=args.r_values,
        u_values=args.u_values,
        random_seed=args.random_seed,
        n_bootstrap=args.n_bootstrap,
    )

    results_csv = output_dir / "figure_2_S5_score_variability_analysis.csv"
    results_df.to_csv(results_csv, index=False)
    print(f"\nSaved: {results_csv}")

    plot_std_threshold_combined(
        results_df,
        output_dir / "figure_2_score_variability_by_conversations.png",
    )
    plot_cost_efficiency(
        results_df,
        output_dir / "figure_S5_personas_vs_conversations.png",
    )

    print("\n" + "=" * 80)
    print("BOOTSTRAPPED SD OF OVERALL SCORE, BY PROVIDER AND R (P=100; Figure 2)")
    print("=" * 80)
    at_100 = results_df[results_df["P"] == 100]
    print(
        at_100.pivot(index="R", columns="provider_model", values="overall_std")
        .to_string()
    )

    return 0


if __name__ == "__main__":
    sys.exit(main())
