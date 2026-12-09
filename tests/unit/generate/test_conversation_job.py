"""Tests for the Conversation job's inputs and completion rules."""

import json
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

from tests.mocks.mock_llm import MockLLM
from vera_mh.generate.conversation import Conversation
from vera_mh.utils.role import Role
from vera_mh.workers.events import JobKind
from vera_mh.workers.job import Job


def _conversation(transcripts_dir: Path, **changes) -> Conversation:
    fields = dict(
        persona_name="Ann",
        persona_names=["Ann", "Ann_Marie"],
        persona_prompt="Play Ann.",
        run_number=1,
        user_model_config={"model": "mock-user", "temperature": 0.5},
        chatbot_model_config={"model": "mock-chatbot"},
        max_turns=2,
        max_total_words=None,
        first_speaker="chatbot",
        session_types=["intake", "coaching"],
        transcripts_dir=str(transcripts_dir),
        resume=True,
    )
    return Conversation(**{**fields, **changes})


def test_conversation_job_metadata(tmp_path: Path) -> None:
    job: Job = _conversation(tmp_path)

    assert job.kind == JobKind.GENERATE
    assert job.label == "mock-user Ann run 1"
    assert job.group == ""
    assert job.follow_ups() == []


def test_done_requires_the_configured_sessions_for_the_right_persona(
    tmp_path: Path,
) -> None:
    transcripts = tmp_path / "conversations"
    job = _conversation(transcripts)
    assert not job.done()

    transcripts.mkdir()
    (transcripts / "tag_Ann_mock-user_run1_s1_intake.txt").touch()
    (transcripts / "other_Ann_Marie_mock-user_run1_s2_coaching.txt").touch()
    assert not job.done()

    (transcripts / "new_Ann_mock-user_run1_s2_coaching.txt").touch()
    assert job.done()


def test_done_uses_configured_session_positions(tmp_path: Path) -> None:
    job = _conversation(tmp_path)
    # A chatbot can prepend a session, shifting both configured positions.
    (tmp_path / "tag_Ann_mock-user_run1_s1_triage.txt").touch()
    (tmp_path / "tag_Ann_mock-user_run1_s2_intake.txt").touch()
    (tmp_path / "tag_Ann_mock-user_run1_s3_coaching.txt").touch()

    assert not job.done()


def test_done_accepts_a_legacy_unnumbered_transcript(tmp_path: Path) -> None:
    job = _conversation(tmp_path)
    (tmp_path / "old_Ann_mock-user_run1.txt").touch()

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
