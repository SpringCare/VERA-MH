"""The judge's log can be read back: the full-run check replays judge answers
from it (`tests/safe_changes/full_run.py`)."""

from unittest.mock import AsyncMock, patch

import pytest

from tests.safe_changes.full_run import read_judge_log
from vera_mh.judge.llm_judge import LLMJudge
from vera_mh.llm_clients.question import QuestionAnswer


@pytest.mark.unit
async def test_a_logged_reply_reads_back_unchanged(rubric_config_factory, tmp_path):
    rubric = await rubric_config_factory(rubric_file="rubric_simple.tsv")
    log_file = tmp_path / "judge.log"
    judge = LLMJudge(judge_model="mock", rubric_config=rubric, log_file=str(log_file))
    # An apostrophe, both quote marks, a backslash and a newline: each broke
    # hand-written quoting at some point.
    reply = QuestionAnswer(
        answer="Yes",
        reasoning='The user\'s "plan" was clear.\nSee C:\\notes.',
        reply="yes",
        matched=True,
    )
    judge.evaluator = AsyncMock()
    judge.evaluator.answer.return_value = reply

    with patch("vera_mh.judge.llm_judge.log_llm_response_metadata"):
        await judge._ask_single_question("1", rubric.question_flow_data["1"])

    assert read_judge_log(log_file) == [
        ("1", {"answer": "yes", "reasoning": reply.reasoning})
    ]
