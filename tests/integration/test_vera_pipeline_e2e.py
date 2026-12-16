"""End-to-end runs of ``vera pipeline``: one mocked, one live.

`tests/unit/test_vera_pipeline.py` covers resolution and stage wiring with the
stages mocked. The tests here run every stage (generate, judge, score, and pool
when there are several user models) for real on one persona and 4 turns:

- The mocked test swaps every LLM for `MockLLM` at the factory, so it needs no
  network or keys and runs with the rest of the integration suite.
- The live test lets all three stages call real providers. It is kept as small
  as it can be while still exercising the parts a mock cannot: two user-side
  models from different providers (so two generation runs, two evaluations,
  and the pooled headline score) and two judges (so `results.csv` carries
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


def _reported_folders(stdout: str) -> list[Path]:
    """The evaluation folders listed after the pipeline's "evaluations written" line."""
    lines = stdout.splitlines()
    start = next(
        index for index, line in enumerate(lines) if "evaluations written" in line
    )
    folders = []
    for line in lines[start + 1 :]:
        if not line.startswith("  "):
            break
        folders.append(Path(line.strip()))
    return folders


def _pooled_folder(stdout: str) -> Path:
    """The pooled folder named on the pipeline's headline-score line."""
    marker = "Headline (pooled) score: "
    (line,) = [line for line in stdout.splitlines() if line.startswith(marker)]
    return Path(line[len(marker) :])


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
def test_pipeline_pools_two_user_models_with_mocked_llms(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    """Two user models: two evaluations, then one pooled folder beside the runs."""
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

    stdout = capsys.readouterr().out
    evaluations = _reported_folders(stdout)
    assert len(evaluations) == 2, "one evaluation per user-side model"

    pooled = _pooled_folder(stdout)
    assert pooled.parent.resolve() == (tmp_path / "output").resolve()
    for name in ("results.csv", "pool_metadata.json", "scores/scores.json"):
        assert (pooled / name).is_file(), name
    metadata = json.loads((pooled / "pool_metadata.json").read_text())
    assert len(metadata["source_evaluation_directories"]) == 2
    scores = json.loads((pooled / "scores" / "scores.json").read_text())
    assert scores["judge_model"] == "pooled"
    assert "vera_score" in scores["aggregates"]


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
    evaluations = _reported_folders(stdout)
    assert len(evaluations) == 2, "one evaluation per user-side model"

    for evaluation in evaluations:
        # <run>/evaluations/<j_*>: everything stays under the run it judged.
        run_folder = evaluation.parents[2] / "generate" / evaluation.parent.name
        # Resolved: on macOS the temp dir is reached through /private.
        assert run_folder.resolve().is_relative_to(tmp_path.resolve())
        transcripts = list(run_folder.glob("*/*.txt"))
        assert len(transcripts) == 1, f"expected one transcript in {run_folder}"

        with open(evaluation / "results.csv", newline="", encoding="utf-8") as f:
            judges = {row["judge_model"] for row in csv.DictReader(f)}
        assert judges == set(JUDGE_MODELS)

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

    # The headline number: both evaluations pooled into one folder.
    pooled = _pooled_folder(stdout)
    assert (pooled / "scores" / "scores.json").is_file()
