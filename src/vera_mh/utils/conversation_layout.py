"""Resolve a versioned generation run or a folder of external transcripts."""

from pathlib import Path
from typing import Optional

from .naming import generation_model_folders
from .run_record import read_layout_record_if_present


def resolve_conversation_input(folder: str) -> tuple[str, Optional[str], str]:
    """Return transcript directory, generation root if present, and run ID."""
    path = Path(folder).resolve()
    record = read_layout_record_if_present(path)
    if record is not None and "generation" in record:
        folders = generation_model_folders(path, record["generation"])
        transcripts = folders[0] if len(folders) == 1 else path
        return str(transcripts), str(path), record["run_id"]

    if path.parent.parent.name == "generate":
        record = read_layout_record_if_present(path.parent)
        if record is not None and "generation" in record:
            if path not in generation_model_folders(path.parent, record["generation"]):
                raise ValueError(
                    f"{path} is not the transcript folder recorded for this run"
                )
            return str(path), str(path.parent), record["run_id"]
    return str(path), None, path.name
