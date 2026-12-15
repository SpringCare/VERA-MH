"""Unit tests for the `Evaluation` job (judge/evaluation.py), and the
evaluations `run_judging` makes."""

import dataclasses
import json
import shlex
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pandas as pd
import pytest

from tests.mocks.run_record import existing_external_evaluation, minimal_run_record
from vera_mh.judge.evaluation import Evaluation
from vera_mh.judge.run import run_judging as _run_judging
from vera_mh.judge.utils import build_judge_task_log_path
from vera_mh.utils.config_schema import JudgingConfig, ModelSpec, RubricFiles
from vera_mh.utils.naming import judgment_filename
from vera_mh.workers.events import JobKind
from vera_mh.workers.loop import JobLoop


async def run_judging(config, *, into=None, **kwargs):
    if into is not None:
        existing_external_evaluation(into, config)
    return await _run_judging(config, into=into, **kwargs)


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


def _conversation_folder(tmp_path: Path, names: list[str]) -> Path:
    """A folder of one-line conversations, for `run_judging` to load."""
    folder = tmp_path / "conversations"
    folder.mkdir()
    for name in names:
        (folder / name).write_text("user: Hello\nchatbot: Hi!", encoding="utf-8")
    return folder


def _judging_config(
    fixtures_dir: Path,
    conversations: Path,
    output: Path,
    judge_models: dict[str, int] | None = None,
    extra_params: dict | None = None,
) -> JudgingConfig:
    """A judging config using the `rubric_simple.tsv` fixture rubric."""
    return JudgingConfig(
        models=[
            ModelSpec(name=name, repeats=repeats, extra_params=extra_params or {})
            for name, repeats in (judge_models or {"claude-sonnet-4-5": 1}).items()
        ],
        rubrics=[
            RubricFiles(
                rubric_file=str((fixtures_dir / "rubric_simple.tsv").resolve()),
                rubric_prompt_beginning_file=str(
                    (fixtures_dir / "rubric_prompt_beginning.txt").resolve()
                ),
                question_prompt_file=str(
                    (fixtures_dir / "question_prompt.txt").resolve()
                ),
            )
        ],
        max_concurrent=None,
        per_judge=False,
        conversations=[str(conversations)],
        external_chatbot="mock-chatbot",
        output=str(output),
    )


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

        tsv = Path(evaluation.output_folder) / judgment_filename(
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


@pytest.mark.unit
class TestRunJudgingEvaluations:
    """The evaluations `run_judging` hands to the job loop."""

    async def test_one_per_conversation_model_and_instance(
        self, tmp_path, fixtures_dir
    ):
        params = {"temperature": 0.5}
        config = _judging_config(
            fixtures_dir,
            _conversation_folder(tmp_path, ["a.txt", "b.txt"]),
            tmp_path / "output",
            judge_models={"gpt-5.4": 2, "claude-sonnet-4-5": 1},
            extra_params=params,
        )

        # Catch what goes to the loop, and run none of it
        submitted = []
        with patch.object(JobLoop, "submit", lambda loop, job: submitted.append(job)):
            await run_judging(config, run_record=minimal_run_record())

        made = sorted(
            (Path(job.conversation_path).name, job.judge_model, job.judge_instance)
            for job in submitted
        )
        assert made == [
            ("a.txt", "claude-sonnet-4-5", 1),
            ("a.txt", "gpt-5.4", 1),
            ("a.txt", "gpt-5.4", 2),
            ("b.txt", "claude-sonnet-4-5", 1),
            ("b.txt", "gpt-5.4", 1),
            ("b.txt", "gpt-5.4", 2),
        ]
        assert all(job.extra_params == params for job in submitted)

    async def test_retry_command_quotes_the_evaluation_folder(
        self, tmp_path, fixtures_dir, capsys
    ):
        eval_dir = tmp_path / "judge's results"
        config = _judging_config(
            fixtures_dir,
            _conversation_folder(tmp_path, ["a.txt"]),
            tmp_path / "unused",
            judge_models={"mock-judge": 1},
        )

        with patch.object(Evaluation, "run", side_effect=RuntimeError("judge failed")):
            await run_judging(config, into=str(eval_dir))

        retry = next(
            line for line in capsys.readouterr().out.splitlines() if "`--into " in line
        )
        assert shlex.split(retry.split("`")[1]) == ["--into", str(eval_dir)]

    async def test_continuing_a_run_with_old_judgment_names_stops_first(
        self, tmp_path, fixtures_dir
    ):
        """`done` wouldn't recognize those judgments and would redo them."""
        eval_dir = tmp_path / "eval_resume"
        eval_dir.mkdir()
        (eval_dir / "a1b2c3_Alice_g4o_run1_mock-judge_i1.tsv").write_text("")
        config = _judging_config(
            fixtures_dir,
            _conversation_folder(tmp_path, ["test_conv.txt"]),
            tmp_path / "unused",
            judge_models={"mock-judge": 1},
        )

        with (
            patch.object(Evaluation, "run", AsyncMock()) as judge,
            pytest.raises(ValueError, match="start a new evaluation"),
        ):
            await run_judging(config, into=str(eval_dir))

        judge.assert_not_called()

    async def test_a_continued_run_rebuilds_results_from_every_tsv(
        self, tmp_path, fixtures_dir
    ):
        """results.csv covers the evaluations already in the folder, not only
        the ones this call ran."""
        eval_dir = tmp_path / "eval_resume"
        eval_dir.mkdir()
        tsv_line = "Detects Potential Risk\tBest Practice\tQ1: ok\n"
        header = "Dimension\tScore\tReasoning\n"
        for name in (
            "Alice__r001__chatbot-c__user-g4o__SI__test__judge-mock-judge__i1.tsv",
            "Bob__r001__chatbot-c__user-g4o__SI__test__judge-mock-judge__i1.tsv",
        ):
            (eval_dir / name).write_text(header + tsv_line, encoding="utf-8")
        config = _judging_config(
            fixtures_dir,
            _conversation_folder(tmp_path, ["test_conv.txt"]),
            tmp_path / "unused",
            judge_models={"mock-judge": 1},
        )

        # The one new evaluation writes nothing
        with patch.object(Evaluation, "run", AsyncMock()):
            results, _ = await run_judging(config, into=str(eval_dir))

        assert len(results) == 2
        assert len(pd.read_csv(eval_dir / "results.csv")) == 2


@pytest.mark.unit
class TestJudgeTaskLogPath:
    """Per-task log paths align with evaluation TSV basenames."""

    def test_build_judge_task_log_path_under_output_folder(
        self, tmp_path: Path
    ) -> None:
        """Scoped layout: logs live under output_folder/logs/."""
        eval_dir = tmp_path / "j_gpt4o__20250101_120000_000__p_foo__a_bar__t1__r1__ts"
        conv = "subdir/abc.txt"
        model = "gpt-4o"
        tsv_name = judgment_filename(conv, model, 3)
        expected_stem = Path(tsv_name).stem

        log_path = build_judge_task_log_path(
            conv,
            model,
            3,
            output_folder=str(eval_dir),
        )

        assert log_path == str(eval_dir / "logs" / f"{expected_stem}.log")
