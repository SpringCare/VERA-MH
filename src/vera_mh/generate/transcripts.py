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


class SavedRun(NamedTuple):
    """The transcripts saved for one persona and repeat."""

    # A legacy transcript with no session suffix holds the whole conversation.
    unnumbered: bool
    # The (session index, session type) of each saved session transcript.
    sessions: set[tuple[int, str]]

    def is_complete(self, session_types: Optional[list[str]]) -> bool:
        """Whether every configured session is saved.

        With one session or none configured, any saved session counts.
        """
        if self.unnumbered:
            return True
        if session_types and len(session_types) > 1:
            required = {(i, st) for i, st in enumerate(session_types, 1)}
            return required.issubset(self.sessions)
        return bool(self.sessions)

    def has_session(self, session_index: int, session_type: str) -> bool:
        """Whether this session's transcript is saved."""
        return self.unnumbered or (session_index, session_type) in self.sessions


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


def saved_run(
    transcripts_dir: str,
    persona_safe_names: AbstractSet[str],
    *,
    persona_safe: str,
    run_number: int,
) -> SavedRun:
    """Find the saved transcripts for one persona and repeat."""
    unnumbered = False
    sessions: set[tuple[int, str]] = set()
    if not os.path.isdir(transcripts_dir):
        return SavedRun(unnumbered=unnumbered, sessions=sessions)

    persona_marker = f"_{persona_safe}_"
    for filename in os.listdir(transcripts_dir):
        if persona_marker not in filename:
            continue
        parsed = _parse_transcript_filename_for_resume(filename, persona_safe_names)
        if (
            parsed is None
            or parsed.persona_safe != persona_safe
            or parsed.run_number != run_number
        ):
            continue
        if parsed.session_index is None or parsed.session_type is None:
            unnumbered = True
        else:
            sessions.add((parsed.session_index, parsed.session_type))
    return SavedRun(unnumbered=unnumbered, sessions=sessions)
