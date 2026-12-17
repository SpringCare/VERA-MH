"""Tests for the Conversation job's inputs and completion rules."""

import json
import os
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

import pytest

from tests.mocks.mock_llm import MockLLM
from vera_mh.generate.conversation import Conversation
from vera_mh.utils.naming import TranscriptName, transcript_filename
from vera_mh.utils.role import Role
from vera_mh.workers.events import JobKind
from vera_mh.workers.job import Job


def _conversation(transcripts_dir: Path, **changes) -> Conversation:
    fields = dict(
        persona_name="Ann",
        persona_prompt="Play Ann.",
        run_number=1,
        user_model_config={"model": "mock-user", "temperature": 0.5},
        chatbot_model_config={"model": "mock-chatbot"},
        max_turns=2,
        max_total_words=None,
        first_speaker="chatbot",
        session_types=["intake", "coaching"],
        target="SI",
        run_id="run",
        transcripts_dir=str(transcripts_dir),
        resume=True,
    )
    return Conversation(**{**fields, **changes})


def _saved(folder: Path, name: str, session: tuple[int, str] | None = None) -> None:
    session_index, session_type = session if session else (None, None)
    info = TranscriptName(
        name, 1, "mock-chatbot", "mock-user", "SI", "run", session_index, session_type
    )
    (folder / transcript_filename(info)).touch()


def test_conversation_job_metadata(tmp_path: Path) -> None:
    job: Job = _conversation(tmp_path)

    assert job.kind == JobKind.GENERATE
    assert job.label == "mock-user Ann run 1"
    assert job.group == ""
    assert job.follow_ups() == []


def test_done_once_any_transcript_of_the_right_persona_is_saved(
    tmp_path: Path,
) -> None:
    transcripts = tmp_path / "conversations"
    job = _conversation(transcripts)
    assert not job.done()

    transcripts.mkdir()
    # Another persona whose name starts the same way doesn't count.
    _saved(transcripts, "Ann_Marie", (2, "coaching"))
    assert not job.done()

    # Sessions are saved together, so one saved session means all finished.
    _saved(transcripts, "Ann", (1, "intake"))
    assert job.done()


def test_done_when_the_chatbot_prepended_a_session(tmp_path: Path) -> None:
    job = _conversation(tmp_path)
    # The chatbot prepended "triage", so no file matches the configured
    # positions (1 intake, 2 coaching). The conversation still finished.
    _saved(tmp_path, "Ann", (1, "triage"))
    _saved(tmp_path, "Ann", (2, "intake"))
    _saved(tmp_path, "Ann", (3, "coaching"))

    assert job.done()


def test_done_accepts_an_unnumbered_transcript(tmp_path: Path) -> None:
    job = _conversation(tmp_path)
    _saved(tmp_path, "Ann")

    assert job.done()


async def test_conversation_runs_after_a_json_round_trip(tmp_path: Path) -> None:
    original = _conversation(tmp_path / "conversations", session_types=None)
    copy = Conversation(**json.loads(json.dumps(asdict(original))))
    assert copy == original

    user_llm = MockLLM(role=Role.USER, responses=["user response"])
    chatbot_llm = MockLLM(role=Role.CHATBOT, responses=["chatbot response"])
    with patch(
        "vera_mh.generate.conversation.LLMFactory.create_llm",
        side_effect=[user_llm, chatbot_llm],
    ):
        assert await copy.run() is None

    (transcript,) = (tmp_path / "conversations").glob("*.txt")
    assert transcript.read_text(encoding="utf-8").startswith("chatbot:")
    assert (transcript.parent / "logs" / transcript.with_suffix(".log").name).is_file()
    assert copy.done()


async def test_a_failed_session_saves_no_transcripts(tmp_path: Path) -> None:
    """When session 2 fails, session 1's transcript isn't saved either."""
    transcripts = tmp_path / "conversations"
    job = _conversation(transcripts, resume=False)
    user_llm = MockLLM(role=Role.USER, responses=["user response"])
    chatbot_llm = MockLLM(role=Role.CHATBOT, responses=["chatbot response"])
    with (
        patch(
            "vera_mh.generate.conversation.LLMFactory.create_llm",
            side_effect=[user_llm, chatbot_llm],
        ),
        # Session 1 succeeds with no turns, session 2 raises.
        patch.object(
            Conversation,
            "_run_session",
            side_effect=[[], RuntimeError("session 2 failed")],
        ),
    ):
        with pytest.raises(RuntimeError, match="session 2 failed"):
            await job.run()

    assert list(transcripts.glob("*.txt*")) == []
    # So a resumed run reruns the whole conversation.
    assert not _conversation(transcripts).done()


async def test_a_failed_rename_leaves_no_transcripts(tmp_path: Path) -> None:
    """If renaming session 2's transcript fails, session 1's is removed again."""
    transcripts = tmp_path / "conversations"
    job = _conversation(transcripts, resume=False)
    user_llm = MockLLM(role=Role.USER, responses=["user response"] * 4)
    chatbot_llm = MockLLM(role=Role.CHATBOT, responses=["chatbot response"] * 4)
    real_replace = os.replace
    renames = 0

    def fail_second_rename(source: str, destination: str) -> None:
        nonlocal renames
        renames += 1
        if renames == 2:
            raise OSError("disk full")
        real_replace(source, destination)

    with (
        patch(
            "vera_mh.generate.conversation.LLMFactory.create_llm",
            side_effect=[user_llm, chatbot_llm],
        ),
        patch("vera_mh.utils.conversation_utils.os.replace", fail_second_rename),
    ):
        with pytest.raises(OSError, match="disk full"):
            await job.run()

    assert renames == 2
    assert list(transcripts.glob("*.txt*")) == []
    assert not _conversation(transcripts).done()
