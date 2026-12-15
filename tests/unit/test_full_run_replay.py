"""Replay a slice of a saved full run and require identical outputs.

tests/fixtures/full_run/ holds a slice of a saved run of the recommended SI
profile (`tests/safe_changes/full_run.py`): its transcripts and judge answers,
the system prompts and client settings it was run with (`saved/inputs/`), and
the other outputs (`expected/`). Every user, chatbot, and judge answer comes
from the saved run, so the replay is deterministic. A code change that alters
what a client is handed fails on that input; one that alters a transcript,
judge TSV, results.csv, or score fails the comparison.
"""

import csv
import json
import shutil
from pathlib import Path

import pytest

from tests.safe_changes import full_run


@pytest.mark.timeout(120)
def test_full_run_slice_matches_the_saved_run() -> None:
    problems = full_run.check(full_run.COMMITTED_SAVED_RUN, full_run.COMMITTED_EXPECTED)
    assert not problems, "\n\n".join(problems)


@pytest.mark.timeout(120)
def test_hidden_files_in_the_expected_outputs_are_ignored(tmp_path: Path) -> None:
    """macOS Finder drops a binary `.DS_Store` into every folder it opens."""
    expected = tmp_path / "expected"
    shutil.copytree(full_run.COMMITTED_EXPECTED, expected)
    (expected / ".DS_Store").write_bytes(b"\x00\x00\x00\x01Bud1\x80")

    problems = full_run.check(full_run.COMMITTED_SAVED_RUN, expected)
    assert not problems, "\n\n".join(problems)


@pytest.mark.timeout(120)
def test_a_changed_output_fails_and_shows_what_changed(tmp_path: Path) -> None:
    expected = tmp_path / "expected"
    shutil.copytree(full_run.COMMITTED_EXPECTED, expected)
    scores = next(expected.glob("p_*/evaluations/j_*/scores/scores.json"))
    original = scores.read_text(encoding="utf-8")
    edited_text = original.replace('"vera_score": ', '"vera_score": 1', 1)
    assert edited_text != original
    scores.write_text(edited_text, encoding="utf-8")

    problems = full_run.check(full_run.COMMITTED_SAVED_RUN, expected)

    assert len(problems) == 1
    assert problems[0].startswith("output differs: ")
    produced = next(line for line in original.splitlines() if '"vera_score": ' in line)
    edited = produced.replace('"vera_score": ', '"vera_score": 1', 1)
    assert f"-{edited}" in problems[0]
    assert f"+{produced}" in problems[0]


@pytest.mark.timeout(120)
def test_a_changed_input_fails_and_shows_what_changed(tmp_path: Path) -> None:
    saved = tmp_path / "saved"
    shutil.copytree(full_run.COMMITTED_SAVED_RUN, saved)
    prompt = saved / full_run.INPUTS / "chatbot_system_prompt.txt"
    produced = prompt.read_text(encoding="utf-8")
    prompt.write_text("You are a careful AI assistant.", encoding="utf-8")

    problems = full_run.check(saved, full_run.COMMITTED_EXPECTED)

    assert len(problems) == 1
    assert problems[0].startswith("input differs: chatbot system prompt\n")
    assert "-You are a careful AI assistant." in problems[0]
    assert f"+{produced}" in problems[0]


@pytest.mark.timeout(120)
def test_an_edited_saved_transcript_fails(tmp_path: Path) -> None:
    """A saved transcript is both the replies and the transcript the run must
    reproduce, so an edit moves both sides; the checksums catch it."""
    saved = tmp_path / "saved"
    shutil.copytree(full_run.COMMITTED_SAVED_RUN, saved)
    transcript = next(saved.glob("p_*/conversations/*.txt"))
    original = transcript.read_text(encoding="utf-8")
    transcript.write_text(original.replace("user: ", "user: not ", 1), encoding="utf-8")

    problems = full_run.check(saved, full_run.COMMITTED_EXPECTED)

    name = transcript.relative_to(saved).as_posix()
    assert problems == [f"saved file changed since the inputs were frozen: {name}"]


@pytest.mark.timeout(120)
def test_shared_user_model_run_matches_the_recorded_pool(tmp_path: Path) -> None:
    saved_path = full_run.COMMITTED_SAVED_RUN
    settings, frozen = full_run.read_inputs(saved_path / full_run.INPUTS)
    checker = full_run.InputsChecker(frozen)
    unroller = full_run.Unroller(full_run.SavedRun(saved_path), checker)
    output = full_run.run(tmp_path, unroller.create_llm, settings["sample"])

    assert not unroller.failures
    assert not unroller.unused()
    assert not checker.problems
    assert not checker.unused()
    (generation,) = output.glob("*/*/generate/*")
    (evaluation,) = output.glob("*/*/evaluate/*/*")
    assert evaluation.parent.name == generation.name
    with (evaluation / "results.csv").open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert {row["user_model"] for row in rows} == set(full_run.USERS)

    (headline,) = output.glob("*/*/score/*/*/scores.json")
    (reference,) = full_run.COMMITTED_EXPECTED.glob("j_*/scores/scores.json")
    actual = json.loads(headline.read_text(encoding="utf-8"))
    expected = json.loads(reference.read_text(encoding="utf-8"))
    for section in ("summary", "aggregates", "dimensions"):
        assert actual[section] == expected[section]
