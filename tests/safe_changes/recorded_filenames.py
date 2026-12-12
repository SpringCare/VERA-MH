"""Adapt frozen test input names to the filename format under test."""

import csv
import re
from pathlib import Path

from utils.naming import TranscriptName, build_transcript_stem, transcript_filename


def transcript_from_recording(filename: str) -> str:
    match = re.fullmatch(r"[0-9a-f]+_([^_]+)_(.+)_run([0-9]+)\.txt", filename)
    if match is None:
        raise ValueError(f"Unrecognized recording filename: {filename}")
    name, user, repeat = match.groups()
    return transcript_filename(
        build_transcript_stem(
            TranscriptName(name, int(repeat), "fixture", user, "SI", "fixture")
        )
    )


def copy_recorded_results(source: Path, destination: Path) -> None:
    """Copy frozen results with current names while leaving scores and inputs intact."""
    with source.open(newline="", encoding="utf-8") as source_csv:
        rows = csv.DictReader(source_csv)
        with destination.open("w", newline="", encoding="utf-8") as copy:
            assert rows.fieldnames is not None
            writer = csv.DictWriter(copy, fieldnames=rows.fieldnames)
            writer.writeheader()
            for row in rows:
                row["filename"] = transcript_from_recording(row["filename"])
                writer.writerow(row)
