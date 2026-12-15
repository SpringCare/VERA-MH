"""Find the saved transcripts of one persona and repeat for generation resume."""

from pathlib import Path
from typing import NamedTuple, Optional

from vera_mh.utils.naming import (
    TranscriptName,
    parse_transcript_filename,
    transcript_filename,
)


class SavedRun(NamedTuple):
    """The transcripts saved for one persona and repeat."""

    # A transcript with no session fields holds the whole conversation.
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


def saved_run(transcripts_dir: str, conversation: TranscriptName) -> SavedRun:
    """Find the saved transcripts for one conversation.

    `conversation` has no session fields. Its session transcripts share its
    filename up to the session fields.
    """
    folder = Path(transcripts_dir)
    whole = folder / transcript_filename(conversation)
    sessions: set[tuple[int, str]] = set()
    if folder.is_dir():
        stem = whole.name.removesuffix(".txt")
        for path in folder.glob(f"{stem}__s*.txt"):
            saved = parse_transcript_filename(path.name)
            if saved is not None and saved.session_index is not None:
                sessions.add((saved.session_index, saved.session_type or ""))
    return SavedRun(unnumbered=whole.is_file(), sessions=sessions)
