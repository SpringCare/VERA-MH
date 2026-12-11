"""Shared naming conventions for VERA output artifacts."""

import re
from collections.abc import Mapping
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

CONVERSATIONS_DIR = "conversations"
EVALUATIONS_DIR = "evaluations"
LOGS_DIR = "logs"
RESULTS_CSV = "results.csv"
SCORES_DIR = "scores"
SCORES_JSON = "scores.json"
RISK_SCORES_JSON = "scores_by_risk.json"
SCORES_CHART = "scores_visualization.png"
RISK_SCORES_CHART = "scores_by_risk_visualization.png"
POOL_METADATA_JSON = "pool_metadata.json"

# Suffix after first `_` in transcript basenames:
#   {tag}_{persona}_{model}_run{N}.txt
#   {tag}_{persona}_{model}_run{N}_s{session_index}_{session_type}.txt
TRANSCRIPT_RUN_SUFFIX_RE = re.compile(
    r"_run(?P<run>\d+)(?:_s(?P<session_index>\d+)_(?P<session_type>[^./]+))?\.txt$"
)


def model_token_for_run_folder(model_name: str) -> str:
    """Normalize a model id for p_/a_ segments in generation run folder names."""
    return model_name.replace("-", "_").replace(".", "_")


def build_generation_run_folder_name(
    persona_model: str,
    agent_model: str,
    max_turns: int,
    runs_per_prompt: int,
    timestamp: str,
) -> str:
    """
    Basename only (no parent path):
    p_{persona}__a_{agent}__t{turns}__r{runs}__{timestamp}
    """
    p = model_token_for_run_folder(persona_model)
    a = model_token_for_run_folder(agent_model)
    return f"p_{p}__a_{a}__t{max_turns}__r{runs_per_prompt}__{timestamp}"


def parse_generation_run_folder_name(folder_name: str) -> Dict[str, Any]:
    """
    Parse a generation run folder basename:
      p_{persona}__a_{agent}__t{turns}__r{runs}__{timestamp}
    """
    pattern = (
        r"^p_(?P<persona>.+)__a_(?P<agent>.+)__t(?P<turns>\d+)__r(?P<runs>\d+)__"
        r"(?P<timestamp>\d{8}_\d{6})$"
    )
    match = re.match(pattern, folder_name)
    if not match:
        raise ValueError(
            "Resume mode requires --output to be a run folder with format "
            "'p_{persona}__a_{agent}__t{turns}__r{runs}__{timestamp}'."
        )
    return {
        "persona": match.group("persona"),
        "agent": match.group("agent"),
        "turns": int(match.group("turns")),
        "runs": int(match.group("runs")),
        "timestamp": match.group("timestamp"),
    }


def persona_token_for_transcript_stem(persona_name: str) -> str:
    """Normalize persona names to match transcript filename stems when resuming."""
    return persona_name.replace(" ", "_").replace(".", "")


def is_generation_run_folder_basename(name: str) -> bool:
    """True if basename looks like a generation run folder (p_*__a_*...)."""
    return name.startswith("p_") and "__a_" in name


def is_judge_run_folder_basename(name: str) -> bool:
    """True if basename looks like a judge evaluation run folder (j_*__*)."""
    return name.startswith("j_") and "__" in name


def build_single_conversation_run_folder_name(
    conversation_stem: str, timestamp: str, *, sanitize: bool = True
) -> str:
    """
    Basename for single-file judge runs: single_<timestamp>__<conversation_stem>.

    Stems may contain characters unsafe for paths; callers should normalize if needed.
    """
    if sanitize:
        conversation_stem = (
            conversation_stem.replace("/", "_").replace("\\", "_").replace(" ", "_")
        )
    return f"single_{timestamp}__{conversation_stem}"


def legacy_transcript_stem(
    tag: str, persona: str, model: str, workflow: str, repeat: int
) -> str:
    workflow_part = f"_{workflow}" if workflow else ""
    return f"{tag}_{persona}_{model}{workflow_part}_run{repeat}"


def legacy_session_stem(stem: str, index: int, session_type: str) -> str:
    return f"{stem}_s{index}_{session_type}"


def transcript_filename(stem: str) -> str:
    return f"{stem}.txt"


def log_filename(stem: str) -> str:
    return f"{stem}.log"


def build_pooled_run_folder_name(
    judge: str, user: str, chatbot: str, turns: int, repeats: int, timestamp: str
) -> str:
    return f"j_{judge}__p_{user}__a_{chatbot}__t{turns}__r{repeats}__{timestamp}"


def build_evaluation_run_folder_path(
    output_root: str,
    judge_info: str,
    timestamp: str,
    conversation_run_basename: str,
) -> str:
    """
    Build the folder path for a judge evaluation run.
    """
    folder_name = f"j_{judge_info}_{timestamp}__{conversation_run_basename}"
    return str(Path(output_root) / folder_name)


def judge_evaluation_tsv_filename(
    conversation_filename: str,
    judge_model: str,
    judge_instance: Optional[int] = None,
) -> str:
    """
    Basename of the per-evaluation TSV written by LLMJudge._save_results.

    When judge_instance is set (batch runner), suffix is _i{instance}. When None
    (e.g. single-conversation CLI), there is no _i suffix — matches historical behavior.
    """
    conversation_name = Path(conversation_filename).stem
    judge_suffix = judge_model.replace("/", "_").replace(":", "_")
    if judge_instance is not None:
        judge_suffix += f"_i{judge_instance}"
    return f"{conversation_name}_{judge_suffix}.tsv"


def build_judge_info(
    judge_models: Mapping[str, int], extra_params: Mapping[str, Any] | None
) -> str:
    label = "_".join(f"{model}x{count}" for model, count in judge_models.items())
    if extra_params:
        for key, token in (("temperature", "temp"), ("max_tokens", "maxtok")):
            if key in extra_params:
                label += f"_{token}{extra_params[key]}"
        for key, value in extra_params.items():
            if key not in ("temperature", "max_tokens"):
                label += f"_{key}{value}"
    return label


def add_timestamp_to_path(path: Path) -> Path:
    """
    Add timestamp to filename before extension.

    Args:
        path: Original path

    Returns:
        Path with timestamp inserted before extension (format: YYYYMMDD_HHMMSS)
    """
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    stem = path.stem
    suffix = path.suffix
    return path.parent / f"{stem}_{timestamp}{suffix}"
