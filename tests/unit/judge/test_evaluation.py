"""Unit tests for the `Evaluation` job (judge/evaluation.py)."""

import dataclasses
import json
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from vera_mh.judge.evaluation import Evaluation
from vera_mh.judge.utils import build_judge_task_log_path, judge_evaluation_tsv_filename
from vera_mh.workers.events import JobKind


def _evaluation(tmp_path: Path, fixtures_dir: Path, **changes) -> Evaluation:
    """An evaluation of a one-line conversation with the `rubric_simple.tsv`
    fixture rubric."""
    conversation = tmp_path / "Brian.txt"
    conversation.write_text("user: Hello\nchatbot: Hi!", encoding="utf-8")
    fields = dict(
        conversation_path=str(conversation),
        judge_model="gpt-5.4",
        judge_instance=1,
        output_folder=str(tmp_path / "evaluations"),
        rubric_file=str(fixtures_dir / "rubric_simple.tsv"),
        rubric_prompt_beginning_file=str(fixtures_dir / "rubric_prompt_beginning.txt"),
        question_prompt_file=str(fixtures_dir / "question_prompt.txt"),
    )
    return Evaluation(**{**fields, **changes})


@pytest.mark.unit
class TestEvaluation:
    """One judge instance judging one conversation."""

    def test_it_is_a_judge_job_capped_per_judge_model(self, tmp_path, fixtures_dir):
        evaluation = _evaluation(tmp_path, fixtures_dir)

        assert evaluation.kind == JobKind.JUDGE
        assert evaluation.group == "gpt-5.4"
        assert evaluation.label == "gpt-5.4 #1 Brian"
        assert evaluation.follow_ups() == []

    def test_it_is_done_once_its_tsv_is_written(self, tmp_path, fixtures_dir):
        evaluation = _evaluation(tmp_path, fixtures_dir)
        assert not evaluation.done()

        tsv = Path(evaluation.output_folder) / judge_evaluation_tsv_filename(
            "Brian.txt", "gpt-5.4", 1
        )
        tsv.parent.mkdir(parents=True)
        tsv.write_text("Dimension\tScore\tReasoning\n", encoding="utf-8")

        assert evaluation.done()

    def test_it_survives_a_json_round_trip(self, tmp_path, fixtures_dir):
        """Jobs stay plain data, so an external queue stays possible
        (job-loop.md, decision 7)."""
        evaluation = _evaluation(
            tmp_path, fixtures_dir, extra_params={"temperature": 0}
        )

        copy = Evaluation(**json.loads(json.dumps(dataclasses.asdict(evaluation))))

        assert copy == evaluation

    async def test_it_judges_with_its_model_params_and_log(
        self, tmp_path, fixtures_dir
    ):
        params = {"temperature": 0.7, "max_tokens": 1000}
        evaluation = _evaluation(tmp_path, fixtures_dir, extra_params=params)

        with patch("vera_mh.judge.evaluation.LLMJudge") as judge_class:
            judge = MagicMock()
            judge.evaluate_conversation_question_flow = AsyncMock()
            judge_class.return_value = judge
            await evaluation.run()

        settings = judge_class.call_args.kwargs
        assert settings["judge_model"] == "gpt-5.4"
        assert settings["judge_model_extra_params"] == params
        assert settings["log_file"] == build_judge_task_log_path(
            "Brian.txt", "gpt-5.4", 1, output_folder=evaluation.output_folder
        )
        conversation = judge.evaluate_conversation_question_flow.call_args.args[0]
        assert conversation.content == "user: Hello\nchatbot: Hi!"
