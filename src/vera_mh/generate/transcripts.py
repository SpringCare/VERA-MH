"""Match saved transcripts to persona runs and sessions for generation resume."""

import os
from typing import AbstractSet, NamedTuple, Optional

from vera_mh.utils.naming import TRANSCRIPT_RUN_SUFFIX_RE


class SavedTranscript(NamedTuple):
    """Persona and run parsed from a transcript filename."""

    persona_safe: str
    run_number: int
    session_index: Optional[int]
    session_type: Optional[str]


class ResumeState(NamedTuple):
    """Completed runs and the session transcripts found for each run."""

    complete_runs: set[tuple[str, int]]
    sessions_by_run: dict[tuple[str, int], set[tuple[int, str]]]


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
    filename: str,
    persona_safe_names: AbstractSet[str],
    *,
    expected_run: int,
) -> Optional[SavedTranscript]:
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
    run_number = int(match.group("run"))
    if run_number != expected_run:
        return None
    session_index = (
        int(match.group("session_index")) if match.group("session_index") else None
    )
    session_type = match.group("session_type")
    stem = suffix[: match.start()]
    persona_safe = _resolve_persona_safe_from_stem(stem, persona_safe_names)
    if persona_safe is None:
        return None
    return SavedTranscript(
        persona_safe=persona_safe,
        run_number=run_number,
        session_index=session_index,
        session_type=session_type,
    )


def list_existing_conversations(
    transcripts_dir: str,
    persona_safe_names: AbstractSet[str],
    *,
    persona_safe: str,
    run_number: int,
) -> list[SavedTranscript]:
    """Read candidate transcripts for one persona and repeat."""
    out: list[SavedTranscript] = []
    if not os.path.isdir(transcripts_dir):
        return out

    persona_marker = f"_{persona_safe}_"
    for filename in os.listdir(transcripts_dir):
        if persona_marker not in filename:
            continue
        parsed = _parse_transcript_filename_for_resume(
            filename, persona_safe_names, expected_run=run_number
        )
        if parsed is not None and parsed.persona_safe == persona_safe:
            out.append(parsed)
    return out


def build_resume_state(existing: list[SavedTranscript]) -> ResumeState:
    """Derive single-session keys and per-run completed session sets."""
    complete_runs: set[tuple[str, int]] = set()
    sessions_by_run: dict[tuple[str, int], set[tuple[int, str]]] = {}

    for transcript in existing:
        key = (transcript.persona_safe, transcript.run_number)
        if transcript.session_index is None or transcript.session_type is None:
            complete_runs.add(key)
            continue
        sessions_by_run.setdefault(key, set()).add(
            (transcript.session_index, transcript.session_type)
        )

    return ResumeState(complete_runs=complete_runs, sessions_by_run=sessions_by_run)


def has_existing_transcript(
    session_types: Optional[list[str]],
    persona_safe: str,
    run_number: int,
    *,
    state: ResumeState,
) -> bool:
    """Return True when this persona/run is fully complete for resume."""
    key = (persona_safe, run_number)
    if key in state.complete_runs:
        return True

    if session_types and len(session_types) > 1:
        required = {(i, st) for i, st in enumerate(session_types, 1)}
        found = state.sessions_by_run.get(key, set())
        return required.issubset(found)

    return key in state.sessions_by_run


def session_transcript_exists(
    persona_safe: str,
    run_number: int,
    session_index: int,
    session_type: str,
    *,
    state: ResumeState,
) -> bool:
    """Return True when a specific multi-session transcript already exists."""
    key = (persona_safe, run_number)
    if key in state.complete_runs:
        return True
    return (session_index, session_type) in state.sessions_by_run.get(key, set())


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
    persona_marker = f"_{persona_safe}_"
    for filename in os.listdir(transcripts_dir):
        if persona_marker not in filename:
            continue
        parsed = _parse_transcript_filename_for_resume(
            filename, persona_safe_names, expected_run=run_number
        )
        if parsed is None:
            continue
        if (
            parsed.persona_safe == persona_safe
            and parsed.session_index == session_index
            and parsed.session_type == session_type
        ):
            return os.path.join(transcripts_dir, filename)
    return None
