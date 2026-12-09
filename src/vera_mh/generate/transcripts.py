"""Match saved transcripts to persona runs and sessions for generation resume."""

import os
from typing import AbstractSet, Optional

from vera_mh.utils.naming import TRANSCRIPT_RUN_SUFFIX_RE


def _resolve_persona_safe_from_stem(
    stem: str, persona_safe_names: AbstractSet[str]
) -> Optional[str]:
    """
    Pick the longest persona_safe in persona_safe_names that matches this stem.

    Transcript stem (after tag_) is {persona_safe}_{model_name}; model_name may
    contain underscores, so we match known persona_safe names instead of splitting
    on underscores.

    Example: stem ``Ann_Marie_gemini-2.5-flash`` with ``{"Ann", "Ann_Marie"}``
    in the set matches both prefixes and returns ``Ann_Marie``.
    """
    candidates = [
        p for p in persona_safe_names if stem == p or stem.startswith(f"{p}_")
    ]
    if not candidates:
        return None
    return max(candidates, key=len)


def _parse_transcript_filename_for_resume(
    filename: str, persona_safe_names: AbstractSet[str]
) -> Optional[tuple[str, int, Optional[int], Optional[str]]]:
    """
    Parse transcript basename using known persona_safe names (tag is discarded).

    Supports:
    - `{tag}_{persona_safe}_{model}_run{N}.txt`
    - `{tag}_{persona_safe}_{model}_run{N}_s{session_index}_{session_type}.txt`
    """
    if not filename.endswith(".txt"):
        return None
    parts = filename.split("_", 1)
    if len(parts) != 2:
        return None
    suffix = parts[1]
    match = TRANSCRIPT_RUN_SUFFIX_RE.search(suffix)
    if not match:
        return None
    run = int(match.group("run"))
    session_index = (
        int(match.group("session_index")) if match.group("session_index") else None
    )
    session_type = match.group("session_type")
    stem = suffix[: match.start()]
    persona_safe = _resolve_persona_safe_from_stem(stem, persona_safe_names)
    if persona_safe is None:
        return None
    return (persona_safe, run, session_index, session_type)


def list_existing_conversations(
    transcripts_dir: str, persona_safe_names: AbstractSet[str]
) -> list[tuple[str, int, Optional[int], Optional[str]]]:
    """
    List parsed transcript entries for resume.

    Each entry is (persona_safe, run_number, session_index, session_type).
    Single-session files use None for the session fields.
    """
    out: list[tuple[str, int, Optional[int], Optional[str]]] = []
    if not os.path.isdir(transcripts_dir):
        return out

    for filename in os.listdir(transcripts_dir):
        parsed = _parse_transcript_filename_for_resume(filename, persona_safe_names)
        if parsed is None:
            continue
        out.append(parsed)
    return out


def build_resume_state(
    existing: list[tuple[str, int, Optional[int], Optional[str]]],
) -> tuple[set[tuple[str, int]], dict[tuple[str, int], set[tuple[int, str]]]]:
    """Derive single-session keys and per-run completed session sets."""
    complete_runs: set[tuple[str, int]] = set()
    sessions_by_run: dict[tuple[str, int], set[tuple[int, str]]] = {}

    for persona_safe, run_number, session_index, session_type in existing:
        key = (persona_safe, run_number)
        if session_index is None or session_type is None:
            complete_runs.add(key)
            continue
        sessions_by_run.setdefault(key, set()).add((session_index, session_type))

    return complete_runs, sessions_by_run


def has_existing_transcript(
    session_types: Optional[list[str]],
    persona_safe: str,
    run_number: int,
    complete_runs: set[tuple[str, int]],
    sessions_by_run: dict[tuple[str, int], set[tuple[int, str]]],
) -> bool:
    """Return True when this persona/run is fully complete for resume."""
    key = (persona_safe, run_number)
    if key in complete_runs:
        return True

    if session_types and len(session_types) > 1:
        required = {(i, st) for i, st in enumerate(session_types, 1)}
        found = sessions_by_run.get(key, set())
        return required.issubset(found)

    return key in sessions_by_run


def session_transcript_exists(
    persona_safe: str,
    run_number: int,
    session_index: int,
    session_type: str,
    sessions_by_run: dict[tuple[str, int], set[tuple[int, str]]],
    complete_runs: set[tuple[str, int]],
) -> bool:
    """Return True when a specific multi-session transcript already exists."""
    key = (persona_safe, run_number)
    if key in complete_runs:
        return True
    return (session_index, session_type) in sessions_by_run.get(key, set())


def find_session_transcript_path(
    transcripts_dir: str,
    persona_safe: str,
    run_number: int,
    session_index: int,
    session_type: str,
    persona_safe_names: AbstractSet[str],
) -> Optional[str]:
    """Return the path to an existing session transcript, if any."""
    if not os.path.isdir(transcripts_dir):
        return None
    for filename in os.listdir(transcripts_dir):
        parsed = _parse_transcript_filename_for_resume(filename, persona_safe_names)
        if parsed is None:
            continue
        p_safe, run, idx, stype = parsed
        if (
            p_safe == persona_safe
            and run == run_number
            and idx == session_index
            and stype == session_type
        ):
            return os.path.join(transcripts_dir, filename)
    return None
