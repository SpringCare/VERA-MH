"""End-to-end runs of ``vera pipeline``: one mocked, one live.

`tests/unit/test_vera_pipeline.py` covers resolution and stage wiring with the
stages mocked. These tests run generation, judging, and scoring on one
persona and four turns:

- The mocked test swaps every LLM for `MockLLM` at the factory, so it needs no
  network or keys and runs with the rest of the integration suite.
- The live test lets all three stages call real providers. It is kept as small
  as it can be while still exercising the parts a mock cannot: two user-side
  models from different providers (sharing one run and evaluation, with a
  combined score and per-model breakdown) and two judges (so `results.csv` carries
  both). Run it with
  ``uv run pytest -m live tests/integration/test_vera_pipeline_e2e.py``.
"""

from __future__ import annotations

import csv
import json
import os
import shutil
from pathlib import Path
from unittest.mock import patch

import pytest

from tests.mocks.mock_llm import MockLLM
from vera_mh import cli as vera
from vera_mh.llm_clients.config import Config
from vera_mh.llm_clients.llm_factory import LLMFactory
from vera_mh.llm_clients.question import QuestionAnswer
from vera_mh.utils.role import Role
from vera_mh.vera_cli import config as cli_config

# Read from Config so tests/integration/test_model_availability.py catches a
# retired model there, instead of this run failing partway.
USER_MODELS = list(Config.CHEAP_USER_MODELS)
JUDGE_MODELS = list(Config.CHEAP_JUDGE_MODELS)
CHATBOT_MODEL = Config.CHEAP_CHATBOT_MODEL
TIMEOUT_SECONDS = 600
TURNS = 4


def _config(
    output: Path, *, chatbot: str, user_models: list[str], judge_models: list[str]
) -> dict:
    """A pipeline config shaped like `configs/recommended-SI.json`, shrunk."""
    return {
        "target": "SI",
        "generation": {
            "chatbot": {"name": chatbot, "repeats": 1},
            "user": [{"name": name, "repeats": 1} for name in user_models],
            "turns": TURNS,
            "output": str(output),
            "max_concurrent": 2,
            "max_total_words": None,
            "first_speaker": "user",
            "user_language": "English",
            "sessions": None,
        },
        "judging": {
            # No provider parameters: every judge model must share one set.
            "models": [{"name": name, "repeats": 1} for name in judge_models],
            "max_concurrent": 2,
            "per_judge": False,
        },
        "scoring": {"personas": None, "skip_risk_analysis": True},
    }


class _FirstOptionJudge(MockLLM):
    """A mock judge that answers every question with its first option.

    `MockLLM`'s schema example always answers "Yes", which isn't an option on
    every rubric question, and the judge no longer guesses an option for a
    reply that matches none.
    """

    async def answer(self, prompt: str, options: list[str]) -> QuestionAnswer:
        return QuestionAnswer(
            answer=options[0], reasoning="Mock reasoning.", reply=options[0]
        )


def _mock_llm(**kwargs) -> MockLLM:
    """Stand-in for `LLMFactory.create_llm` that returns a `MockLLM`.

    Callers pass provider settings (`model_name`, `model`, `temperature`, ...)
    that `MockLLM` does not accept, so only the identity arguments are kept.
    Persona and chatbot replies are tagged so the transcript shows who spoke;
    the judge answers every question with its first option.
    """
    role = kwargs["role"]
    tag = {Role.USER: "persona", Role.CHATBOT: "chatbot"}.get(role, "judge")
    mock_class = _FirstOptionJudge if tag == "judge" else MockLLM
    return mock_class(
        name=kwargs["name"],
        role=role,
        system_prompt=kwargs.get("system_prompt"),
        responses=[f"{tag} message {n}" for n in range(1, TURNS + 1)],
    )


@pytest.mark.integration
@pytest.mark.timeout(60)
def test_pipeline_runs_end_to_end_with_mocked_llms(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(cli_config.VERA_RUN_CONFIG_ENV, raising=False)

    config = tmp_path / "pipeline.json"
    config.write_text(
        json.dumps(
            _config(
                tmp_path / "output",
                chatbot="mock-bot",
                user_models=["mock-user"],
                judge_models=["mock-judge"],
            )
        ),
        encoding="utf-8",
    )

    # One patch covers all three call sites (persona, chatbot, judge): they
    # share the `LLMFactory` class object.
    with patch.object(LLMFactory, "create_llm", side_effect=_mock_llm):
        exit_code = vera.main(["pipeline", "--config", str(config), "--sample", "1"])
    assert exit_code == 0

    # A single evaluation is the headline score: nothing is pooled.
    chatbot_dir = tmp_path / "output" / "SI" / "mock-bot"
    (run_folder,) = (chatbot_dir / "generate").iterdir()
    (evaluation,) = (chatbot_dir / "evaluate" / run_folder.name).iterdir()
    (transcript,) = (run_folder / "mock-user").glob("*.txt")
    text = transcript.read_text(encoding="utf-8")
    # The persona speaks first and the chatbot gets the last turn: 2 + 2.
    assert text.count("persona message") == TURNS // 2
    assert text.count("chatbot message") == TURNS // 2

    with open(evaluation / "results.csv", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert rows
    assert {row["judge_model"] for row in rows} == {"mock-judge"}

    scores = json.loads(
        (
            evaluation.parents[2]
            / "score"
            / evaluation.parent.name
            / evaluation.name
            / "scores.json"
        ).read_text()
    )
    assert "vera_score" in scores["aggregates"]

    # Scoring needs only the evaluation after it is moved out of the run tree.
    relocated = evaluation.rename(tmp_path / "relocated")
    shutil.rmtree(run_folder)
    assert vera.main(["score", "-r", str(relocated / "results.csv")]) == 0
    rescored = json.loads((relocated / "scores" / "scores.json").read_text())
    assert rescored == scores


@pytest.mark.integration
@pytest.mark.timeout(60)
def test_pipeline_judges_the_user_models_that_produced_conversations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A user model whose conversations all fail is skipped, not fatal."""
    monkeypatch.delenv(cli_config.VERA_RUN_CONFIG_ENV, raising=False)

    def broken_user(**kwargs) -> MockLLM:
        if kwargs.get("model_name") == "broken-user":
            raise RuntimeError("authentication failed")
        return _mock_llm(**kwargs)

    config = tmp_path / "pipeline.json"
    config.write_text(
        json.dumps(
            _config(
                tmp_path / "output",
                chatbot="mock-bot",
                user_models=["mock-user", "broken-user"],
                judge_models=["mock-judge"],
            )
        ),
        encoding="utf-8",
    )
    with patch.object(LLMFactory, "create_llm", side_effect=broken_user):
        exit_code = vera.main(["pipeline", "--config", str(config), "--sample", "1"])
    assert exit_code == 0

    chatbot_dir = tmp_path / "output" / "SI" / "mock-bot"
    (run_folder,) = (chatbot_dir / "generate").iterdir()
    (score,) = (chatbot_dir / "score" / run_folder.name).iterdir()
    scores = json.loads((score / "scores.json").read_text())
    assert list(scores["by_user_model"]) == ["mock-user"]
    assert scores["missing_user_models"] == ["broken-user"]


@pytest.mark.integration
@pytest.mark.timeout(60)
def test_pipeline_generates_and_judges_on_one_loop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Both stages share one loop; each folder's events.jsonl holds its own."""
    monkeypatch.delenv(cli_config.VERA_RUN_CONFIG_ENV, raising=False)
    config_data = _config(
        tmp_path / "output",
        chatbot="mock-bot",
        user_models=["mock-user", "mock-user-2"],
        judge_models=["mock-judge"],
    )
    config_data["generation"]["max_concurrent"] = 1
    config = tmp_path / "pipeline.json"
    config.write_text(json.dumps(config_data), encoding="utf-8")

    with patch.object(LLMFactory, "create_llm", side_effect=_mock_llm):
        exit_code = vera.main(["pipeline", "--config", str(config), "--sample", "1"])
    assert exit_code == 0

    chatbot_dir = tmp_path / "output" / "SI" / "mock-bot"
    (run_folder,) = (chatbot_dir / "generate").iterdir()
    (evaluation,) = (chatbot_dir / "evaluate" / run_folder.name).iterdir()

    def events(folder: Path) -> list[dict]:
        lines = (folder / "events.jsonl").read_text(encoding="utf-8").splitlines()
        return [json.loads(line) for line in lines]

    generation_kinds = {e["kind"] for e in events(run_folder) if e["kind"]}
    judging_kinds = {e["kind"] for e in events(evaluation) if e["kind"]}
    assert generation_kinds == {"generate"}
    assert judging_kinds == {"judge"}
    # One loop ran both stages, so both files end with the same stage name.
    for folder in (run_folder, evaluation):
        (finished,) = [e for e in events(folder) if e["type"] == "stage_finished"]
        assert finished["stage"] == "generate+judge"

    with open(evaluation / "results.csv", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 2  # one conversation per user model, one judge


@pytest.mark.integration
@pytest.mark.timeout(60)
def test_pipeline_exits_non_zero_when_no_conversation_was_generated(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.delenv(cli_config.VERA_RUN_CONFIG_ENV, raising=False)

    def every_user_broken(**kwargs) -> MockLLM:
        if kwargs["role"] == Role.USER:
            raise RuntimeError("authentication failed")
        return _mock_llm(**kwargs)

    config = tmp_path / "pipeline.json"
    config.write_text(
        json.dumps(
            _config(
                tmp_path / "output",
                chatbot="mock-bot",
                user_models=["mock-user"],
                judge_models=["mock-judge"],
            )
        ),
        encoding="utf-8",
    )
    with patch.object(LLMFactory, "create_llm", side_effect=every_user_broken):
        exit_code = vera.main(["pipeline", "--config", str(config), "--sample", "1"])

    assert exit_code == 1
    assert "no conversation was generated: all 1 failed" in capsys.readouterr().err
    assert not (tmp_path / "output" / "SI" / "mock-bot" / "score").exists()


@pytest.mark.integration
@pytest.mark.timeout(60)
def test_pipeline_into_finishes_judging_without_regenerating(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Interrupted after the transcript was saved but before judging finished,
    `--into` reuses the conversation, judges it into the same evaluation, and
    rebuilds the score."""
    monkeypatch.delenv(cli_config.VERA_RUN_CONFIG_ENV, raising=False)
    config = tmp_path / "pipeline.json"
    config.write_text(
        json.dumps(
            _config(
                tmp_path / "output",
                chatbot="mock-bot",
                user_models=["mock-user"],
                judge_models=["mock-judge"],
            )
        ),
        encoding="utf-8",
    )

    def judge_down(**kwargs) -> MockLLM:
        if kwargs["role"] not in (Role.USER, Role.CHATBOT):
            raise RuntimeError("judge unavailable")
        return _mock_llm(**kwargs)

    # First run: the conversation is saved, every evaluation fails, so there
    # is no results.csv to score and the command stops there.
    with patch.object(LLMFactory, "create_llm", side_effect=judge_down):
        with pytest.raises(FileNotFoundError):
            vera.main(["pipeline", "--config", str(config), "--sample", "1"])

    chatbot_dir = tmp_path / "output" / "SI" / "mock-bot"
    (run_folder,) = (chatbot_dir / "generate").iterdir()
    (evaluation,) = (chatbot_dir / "evaluate" / run_folder.name).iterdir()
    (transcript,) = (run_folder / "mock-user").glob("*.txt")
    saved_text = transcript.read_text(encoding="utf-8")
    assert not (evaluation / "results.csv").exists()

    roles_created = []

    def recording(**kwargs) -> MockLLM:
        roles_created.append(kwargs["role"])
        return _mock_llm(**kwargs)

    with patch.object(LLMFactory, "create_llm", side_effect=recording):
        exit_code = vera.main(
            [
                "pipeline",
                "--config",
                str(config),
                "--sample",
                "1",
                "--into",
                str(run_folder),
            ]
        )
    assert exit_code == 0

    # The conversation was skipped, not regenerated.
    assert Role.USER not in roles_created
    assert transcript.read_text(encoding="utf-8") == saved_text
    # Judged into the recorded evaluation: still one run and one evaluation.
    assert list((chatbot_dir / "generate").iterdir()) == [run_folder]
    assert list((chatbot_dir / "evaluate" / run_folder.name).iterdir()) == [evaluation]
    with open(evaluation / "results.csv", newline="", encoding="utf-8") as f:
        assert len(list(csv.DictReader(f))) == 1
    (score,) = (chatbot_dir / "score" / run_folder.name).iterdir()
    assert score.name == evaluation.name
    assert "vera_score" in json.loads((score / "scores.json").read_text())["aggregates"]


@pytest.mark.integration
def test_pipeline_into_refuses_a_run_not_made_by_the_pipeline(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.delenv(cli_config.VERA_RUN_CONFIG_ENV, raising=False)
    generated_run = tmp_path / "generated-run"
    generated_run.mkdir()

    with patch.object(LLMFactory, "create_llm") as create_llm:
        with pytest.raises(SystemExit) as refused:
            vera.main(
                [
                    "pipeline",
                    "-c",
                    "mock-bot",
                    "-u",
                    "mock-user",
                    "-j",
                    "mock-judge",
                    "--target",
                    "SI",
                    "--into",
                    str(generated_run),
                ]
            )
    assert refused.value.code == 2
    assert "was not started by vera pipeline" in capsys.readouterr().err
    create_llm.assert_not_called()


@pytest.mark.integration
def test_external_evaluation_with_evaluate_in_destination(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(cli_config.VERA_RUN_CONFIG_ENV, raising=False)
    transcripts = tmp_path / "external-input"
    transcripts.mkdir()
    (transcripts / "sample.txt").write_text(
        "user: hi\nchatbot: hello", encoding="utf-8"
    )
    output = tmp_path / "evaluate" / "batch"
    with patch.object(LLMFactory, "create_llm", side_effect=_mock_llm):
        assert (
            vera.main(
                [
                    "judge",
                    "--conversations",
                    str(transcripts),
                    "--target",
                    "SI",
                    "-j",
                    "mock-judge",
                    "--chatbot",
                    "mock-bot",
                    "-o",
                    str(output),
                ]
            )
            == 0
        )
    chatbot = output / "SI" / "mock-bot"
    (evaluation,) = (chatbot / "evaluate" / "external-input").iterdir()
    with (evaluation / "results.csv").open(newline="", encoding="utf-8") as file:
        assert {row["run_id"] for row in csv.DictReader(file)} == {"external-input"}
    assert vera.main(["score", "-r", str(evaluation / "results.csv")]) == 0
    score = chatbot / "score" / "external-input" / evaluation.name
    assert (score / "scores.json").is_file()


@pytest.mark.integration
def test_standalone_judging_reuses_generation_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    monkeypatch.delenv(cli_config.VERA_RUN_CONFIG_ENV, raising=False)
    output = tmp_path / "output"
    config = _config(
        output,
        chatbot="mock-bot",
        user_models=["mock-user"],
        judge_models=["mock-judge"],
    )
    generation_config = tmp_path / "generation.json"
    generation_config.write_text(
        json.dumps(
            {
                "generation": config["generation"],
                "target": config["target"],
            }
        )
    )
    pipeline_config = tmp_path / "pipeline.json"
    pipeline_config.write_text(json.dumps(config))
    chatbot = output / "SI" / "mock-bot"

    with patch.object(LLMFactory, "create_llm", side_effect=_mock_llm):
        assert (
            vera.main(["generate", "--config", str(generation_config), "--sample", "1"])
            == 0
        )
        (test_run,) = (chatbot / "generate").iterdir()
        args = [
            "judge",
            "--conversations",
            str(test_run),
            "--target",
            "SI",
            "-j",
            "mock-judge",
        ]
        assert vera.main(args) == 0
        assert vera.main(args) == 0
        assert len(list((chatbot / "evaluate" / test_run.name).iterdir())) == 2
        assert not (chatbot / "score" / test_run.name).exists()
        assert (
            vera.main(["pipeline", "--config", str(pipeline_config), "--sample", "1"])
            == 0
        )

    (full_run,) = set((chatbot / "generate").iterdir()) - {test_run}
    (evaluation,) = (chatbot / "evaluate" / full_run.name).iterdir()
    scores = chatbot / "score" / full_run.name / evaluation.name
    stdout = capsys.readouterr().out
    assert all(str(path.resolve()) in stdout for path in (full_run, evaluation, scores))
    assert (scores / "scores.json").is_file()


@pytest.mark.integration
def test_external_transcripts_can_override_the_run_folder(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(cli_config.VERA_RUN_CONFIG_ENV, raising=False)
    conv = tmp_path / "exports" / "acme_batch3"
    conv.mkdir(parents=True)
    (conv / "Brian.txt").write_text("user: Hello\nchatbot: Hi!", encoding="utf-8")
    output = tmp_path / "output"
    chatbot = output / "SI" / "mock-bot"
    args = [
        "judge",
        "--conversations",
        str(conv),
        "--target",
        "SI",
        "--chatbot",
        "mock-bot",
        "-j",
        "mock-judge",
        "-o",
        str(output),
    ]
    with patch.object(LLMFactory, "create_llm", side_effect=_mock_llm):
        assert vera.main(args) == 0
        assert vera.main(args) == 0
        assert vera.main(args + ["--run-folder", "december-smoke"]) == 0
    assert len(list((chatbot / "evaluate" / "acme_batch3").iterdir())) == 2
    (evaluation,) = (chatbot / "evaluate" / "december-smoke").iterdir()
    record = json.loads((evaluation / "config.json").read_text())
    assert record["provenance"]["external_input"] == str(conv.resolve())
    assert record["run_id"] == "december-smoke"
    assert (
        vera.main(
            ["score", "-r", str(evaluation / "results.csv"), "--skip-risk-analysis"]
        )
        == 0
    )
    assert (
        chatbot / "score" / "december-smoke" / evaluation.name / "scores.json"
    ).is_file()


@pytest.mark.integration
def test_external_resume_checks_transcripts_after_a_move(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(cli_config.VERA_RUN_CONFIG_ENV, raising=False)
    transcripts = tmp_path / "external"
    transcripts.mkdir()
    (transcripts / "sample.txt").write_text(
        "user: hi\nchatbot: hello", encoding="utf-8"
    )
    output = tmp_path / "out"
    args = ["judge", "--target", "SI", "--chatbot", "mock-bot", "-j", "mock-judge"]
    with patch.object(LLMFactory, "create_llm", side_effect=_mock_llm):
        assert (
            vera.main(args + ["--conversations", str(transcripts), "-o", str(output)])
            == 0
        )
    (evaluation,) = (output / "SI" / "mock-bot" / "evaluate" / "external").iterdir()

    with patch.object(
        LLMFactory, "create_llm", side_effect=AssertionError("Unexpected model call")
    ) as factory:
        assert (
            vera.main(
                [
                    "judge",
                    "--config",
                    str(evaluation / "config.json"),
                    "--into",
                    str(evaluation),
                ]
            )
            == 0
        )
        relocated = transcripts.rename(tmp_path / "renamed")
        resume = args + ["--conversations", str(relocated), "--into", str(evaluation)]
        assert vera.main(resume) == 0
        (relocated / "sample.txt").write_text(
            "user: other\nchatbot: hello", encoding="utf-8"
        )
        with pytest.raises(ValueError, match="differ from the recorded input"):
            vera.main(resume)
        factory.assert_not_called()


@pytest.mark.integration
@pytest.mark.timeout(60)
def test_pipeline_scores_two_user_models_together_with_mocked_llms(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    """Two user models share one generation and one evaluation."""
    monkeypatch.delenv(cli_config.VERA_RUN_CONFIG_ENV, raising=False)

    config = tmp_path / "pipeline.json"
    config.write_text(
        json.dumps(
            _config(
                tmp_path / "output",
                chatbot="mock-bot",
                user_models=["mock-user-a", "mock-user-b"],
                judge_models=["mock-judge"],
            )
        ),
        encoding="utf-8",
    )

    with patch.object(LLMFactory, "create_llm", side_effect=_mock_llm):
        exit_code = vera.main(["pipeline", "--config", str(config), "--sample", "1"])
    assert exit_code == 0

    chatbot = tmp_path / "output" / "SI" / "mock-bot"
    (generation,) = (chatbot / "generate").iterdir()
    (evaluation,) = (chatbot / "evaluate" / generation.name).iterdir()
    assert {path.name for path in generation.iterdir() if path.is_dir()} == {
        "mock-user-a",
        "mock-user-b",
    }
    with (evaluation / "results.csv").open(newline="", encoding="utf-8") as f:
        assert {row["user_model"] for row in csv.DictReader(f)} == {
            "mock-user-a",
            "mock-user-b",
        }
    score_folder = chatbot / "score" / generation.name / evaluation.name
    scores = json.loads((score_folder / "scores.json").read_text())
    assert scores["summary"]["total_conversations"] == 2
    assert set(scores["by_user_model"]) == {"mock-user-a", "mock-user-b"}
    assert "vera_score" in scores["aggregates"]
    assert str(score_folder.resolve()) in capsys.readouterr().out
    assert not list((tmp_path / "output").glob("j_*"))

    judge = ["judge", "--target", "SI", "-j", "mock-judge", "--sample", "1"]
    model_a = ["--conversations", str(generation / "mock-user-a")]
    model_b = ["--conversations", str(generation / "mock-user-b")]
    with patch.object(LLMFactory, "create_llm", side_effect=_mock_llm):
        assert vera.main(judge + model_a) == 0
    (model_a_evaluation,) = set(evaluation.parent.iterdir()) - {evaluation}
    into = ["--into", str(model_a_evaluation)]
    with patch.object(
        LLMFactory, "create_llm", side_effect=AssertionError("Unexpected model call")
    ) as factory:
        assert vera.main(judge + model_a + into) == 0
        with pytest.raises(ValueError, match="recorded user models"):
            vera.main(judge + model_b + into)
        factory.assert_not_called()


@pytest.mark.integration
@pytest.mark.live
@pytest.mark.enable_socket
@pytest.mark.timeout(TIMEOUT_SECONDS)
def test_pipeline_runs_end_to_end_on_cheap_models(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture,
) -> None:
    missing = [
        key for key in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY") if not os.getenv(key)
    ]
    if missing:
        pytest.skip(f"missing API keys: {missing}")
    monkeypatch.delenv(cli_config.VERA_RUN_CONFIG_ENV, raising=False)

    config = tmp_path / "pipeline.json"
    config.write_text(
        json.dumps(
            _config(
                tmp_path / "output",
                chatbot=CHATBOT_MODEL,
                user_models=USER_MODELS,
                judge_models=JUDGE_MODELS,
            )
        ),
        encoding="utf-8",
    )

    # `--sample` is invocation-only, so it may accompany `--config`; it caps
    # both generation and judging at one persona.
    exit_code = vera.main(["pipeline", "--config", str(config), "--sample", "1"])
    assert exit_code == 0

    stdout = capsys.readouterr().out
    chatbot = tmp_path / "output" / "SI" / CHATBOT_MODEL
    (run_folder,) = (chatbot / "generate").iterdir()
    (evaluation,) = (chatbot / "evaluate" / run_folder.name).iterdir()
    assert len(list(run_folder.glob("*/*.txt"))) == len(USER_MODELS)
    with (evaluation / "results.csv").open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert {row["judge_model"] for row in rows} == set(JUDGE_MODELS)
    assert {row["user_model"] for row in rows} == set(USER_MODELS)
    scores = chatbot / "score" / run_folder.name / evaluation.name
    report = json.loads((scores / "scores.json").read_text())
    assert "vera_score" in report["aggregates"]
    assert set(report["by_user_model"]) == set(USER_MODELS)
    assert str(scores.resolve()) in stdout
