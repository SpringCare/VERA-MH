"""Resolve a versioned generation run or a folder of external transcripts."""

from pathlib import Path
from typing import Optional

from .naming import generation_transcripts, is_generation_run_folder_basename
from .run_record import read_layout_record


def resolve_conversation_input(folder: str) -> tuple[str, Optional[str], str]:
    """Return transcript directory, generation root if present, and run ID."""
    path = Path(folder).resolve()
    if path.parent.name == "generate":
        record = read_layout_record(path)
        (user,) = record["generation"]["user"]
        return (
            str(generation_transcripts(path, user["name"])),
            str(path),
            record["run_id"],
        )
    if path.parent.parent.name == "generate":
        record = read_layout_record(path.parent)
        (user,) = record["generation"]["user"]
        if path != generation_transcripts(path.parent, user["name"]):
            raise ValueError(
                f"{path} is not the transcript folder recorded for this run"
            )
        return str(path), str(path.parent), record["run_id"]
    if is_generation_run_folder_basename(path.name) or (
        path.name == "conversations"
        and is_generation_run_folder_basename(path.parent.name)
    ):
        raise ValueError(
            f"{path} uses an unsupported output layout. Start a new generation run."
        )
    return str(path), None, path.name
