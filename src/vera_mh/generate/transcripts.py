"""Find the saved transcripts of one persona and repeat for generation resume."""

from pathlib import Path
from typing import NamedTuple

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

    def has_any(self) -> bool:
        """Whether any transcript of this conversation is saved.

        A conversation writes all its session transcripts together, only after
        every session succeeds (see `Conversation.run`). So one saved
        transcript means the whole conversation finished.
        """
        return self.unnumbered or bool(self.sessions)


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


def saved_transcript_paths(
    transcripts_dir: str, conversation: TranscriptName
) -> list[Path]:
    """The saved transcript files of one conversation, in session order.

    `conversation` has no session fields. Used once its job has ended, to find
    which transcripts it wrote: their session fields depend on the sessions the
    chatbot prepared, which the job settings don't record.
    """
    folder = Path(transcripts_dir)
    whole = folder / transcript_filename(conversation)
    paths = [whole] if whole.is_file() else []
    stem = whole.name.removesuffix(".txt")
    sessions = []
    for path in folder.glob(f"{stem}__s*.txt"):
        saved = parse_transcript_filename(path.name)
        if saved is not None and saved.session_index is not None:
            sessions.append((saved.session_index, path))
    return paths + [path for _, path in sorted(sessions)]
