"""Tests for the ``vera pipeline`` command."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

from vera_mh import cli as vera
from vera_mh.generate import GenerationIncomplete
from vera_mh.generate import run as generation_domain
from vera_mh.llm_clients.config import Config
from vera_mh.utils.config_schema import JudgingConfig
from vera_mh.vera_cli import config as cli_config
from vera_mh.vera_cli import pipeline
from vera_mh.workers.job import Outcome, Status


@pytest.fixture(autouse=True)
def clear_env_config(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(cli_config.VERA_RUN_CONFIG_ENV, raising=False)


def _cli(*extra: str) -> list[str]:
    return [
        "pipeline",
        "-c",
        "claude-sonnet-5",
        "-u",
        "gpt-5.2:1",
        "-j",
        "gpt-5.4:1",
        "--target",
        "SI",
        *extra,
    ]


def _write_config(tmp_path: Path, data: dict) -> Path:
    path = tmp_path / "run.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def _resolved_config() -> dict:
    """The canonical config form, taken from the CLI path's own resolution."""
    parser = vera.build_parser()
    (resolved,) = pipeline.resolve_configs(parser.parse_args(_cli()))
    return resolved.to_dict()


def test_pipeline_is_registered_and_has_help() -> None:
    parser = vera.build_parser()
    with pytest.raises(SystemExit) as exit_info:
        parser.parse_args(["pipeline", "--help"])
    assert exit_info.value.code == 0


def test_shorthand_resolves_all_three_stages() -> None:
    parser = vera.build_parser()
    (resolved,) = pipeline.resolve_configs(parser.parse_args(_cli()))

    generation = resolved.generation.generation
    assert generation is not None
    assert generation.chatbot.name == "claude-sonnet-5"
    assert [model.name for model in generation.user] == ["gpt-5.2"]
    assert [model.name for model in resolved.judging.models] == ["gpt-5.4"]
    assert resolved.judging.rubrics[0].rubric_file.endswith("data/SI/rubric.tsv")


def test_one_target_supplies_both_personas_and_rubric() -> None:
    """The point of `--target` on a pipeline: both halves come from one bundle."""
    parser = vera.build_parser()
    (resolved,) = pipeline.resolve_configs(parser.parse_args(_cli()))

    generation = resolved.generation.generation
    assert generation is not None
    personas_dir = Path(generation.personas[0]).parent
    assert Path(resolved.judging.rubrics[0].rubric_file).parent == personas_dir


def test_completing_the_judging_spec_yields_a_full_judging_config() -> None:
    """The spec holds everything but the folders; `complete` adds exactly those."""
    parser = vera.build_parser()
    (resolved,) = pipeline.resolve_configs(parser.parse_args(_cli()))

    judging = resolved.judging.complete(
        conversations=["output/run/conversations"], output="output/run/evaluations"
    )

    assert isinstance(judging, JudgingConfig)
    assert judging.to_dict() == {
        **resolved.judging.to_dict(),
        "conversations": ["output/run/conversations"],
        "output": "output/run/evaluations",
    }


@pytest.mark.parametrize("flag", [["-j", "gpt-5.4:1"], ["--target", "SI"]])
def test_shorthand_requires_judge_and_target(flag: list[str]) -> None:
    """Neither can be `required=True`: a config may supply them instead."""
    argv = ["pipeline", "-c", "bot", "-u", "user:1", *flag]
    parser = vera.build_parser()
    with pytest.raises(cli_config.ConfigError, match="pipeline requires"):
        pipeline.resolve_configs(parser.parse_args(argv))


def test_judge_params_apply_to_every_judge_model() -> None:
    parser = vera.build_parser()
    argv = _cli("--judge-params", "reasoning_effort=low")
    (resolved,) = pipeline.resolve_configs(parser.parse_args(argv))

    assert all(
        model.extra_params == {"reasoning_effort": "low"}
        for model in resolved.judging.models
    )


def test_print_round_trips_through_a_config(tmp_path: Path) -> None:
    """`--print` emits a document that resolves back to the same pipeline."""
    original = _resolved_config()
    config = _write_config(tmp_path, original)
    parser = vera.build_parser()

    (replayed,) = pipeline.resolve_configs(
        parser.parse_args(["pipeline", "--config", str(config)])
    )

    assert replayed.to_dict() == original


def test_config_must_not_supply_conversations(tmp_path: Path) -> None:
    """Generation supplies them; stating them too is a contradiction.

    This is the one field a pipeline config deliberately omits, so naming it is
    rejected outright rather than silently overridden by the generated folder.
    """
    data = _resolved_config()
    data["judging"]["conversations"] = ["output/somewhere"]
    config = _write_config(tmp_path, data)
    parser = vera.build_parser()

    with pytest.raises(
        cli_config.ConfigError, match="must not set judging.conversations"
    ):
        pipeline.resolve_configs(
            parser.parse_args(["pipeline", "--config", str(config)])
        )


@pytest.mark.parametrize(
    ("section", "field", "value", "message"),
    [
        ("judging", "max_concurrent", "ten", "judging.max_concurrent"),
        ("judging", "per_judge", "yes", "judging.per_judge"),
        ("scoring", "skip_risk_analysis", "no", "scoring.skip_risk_analysis"),
    ],
)
def test_config_judging_and_scoring_are_validated_before_generation(
    tmp_path: Path, section: str, field: str, value: str, message: str
) -> None:
    """A malformed judging or scoring field fails at resolve time.

    Not after generation has already spent the budget: these sections resolve
    to `JudgingSpec`/`ScoringSpec`, which validate every field they hold.
    """
    data = _resolved_config()
    data[section][field] = value
    config = _write_config(tmp_path, data)
    parser = vera.build_parser()

    with pytest.raises(cli_config.ConfigError, match=message):
        pipeline.resolve_configs(
            parser.parse_args(["pipeline", "--config", str(config)])
        )


def test_config_rejects_run_defining_cli_flags(tmp_path: Path) -> None:
    config = _write_config(tmp_path, _resolved_config())
    parser = vera.build_parser()

    with pytest.raises(cli_config.ConfigError, match="cannot be combined"):
        pipeline.resolve_configs(
            parser.parse_args(
                ["pipeline", "--config", str(config), "-c", "other-model"]
            )
        )


def test_config_target_and_explicit_rubrics_are_mutually_exclusive(
    tmp_path: Path,
) -> None:
    """A target already determines the rubric; naming both is a contradiction."""
    data = _resolved_config()
    data["target"] = "SI"
    # A target is mutually exclusive with the explicit generation fields too, so
    # drop those to isolate the judging-side rule this test is about.
    for field in ("personas", "persona_context_template"):
        data["generation"].pop(field)
    config = _write_config(tmp_path, data)
    parser = vera.build_parser()

    with pytest.raises(cli_config.ConfigError, match="mutually exclusive"):
        pipeline.resolve_configs(
            parser.parse_args(["pipeline", "--config", str(config)])
        )


def test_scoring_section_is_optional_and_defaults_to_skipping_risk(
    tmp_path: Path,
) -> None:
    """With no personas file, scoring skips the risk breakdown (see score.py)."""
    data = _resolved_config()
    del data["scoring"]
    config = _write_config(tmp_path, data)
    parser = vera.build_parser()

    (resolved,) = pipeline.resolve_configs(
        parser.parse_args(["pipeline", "--config", str(config)])
    )

    assert resolved.scoring.personas is None
    assert resolved.scoring.skip_risk_analysis is False


def test_target_all_is_rejected(tmp_path: Path) -> None:
    """Deferred until a use case asks for it, as `vera judge` defers it."""
    parser = vera.build_parser()
    argv = ["pipeline", "-c", "bot", "-u", "user:1", "-j", "judge:1", "--target", "all"]

    with pytest.raises(cli_config.ConfigError, match="does not support --target all"):
        pipeline.resolve_configs(parser.parse_args(argv))

    # And through a config, where `generate` would otherwise fan it out.
    data = _resolved_config()
    data["target"] = "all"
    for field in ("personas", "persona_context_template"):
        data["generation"].pop(field)
    config = _write_config(tmp_path, data)
    with pytest.raises(cli_config.ConfigError, match="does not support --target all"):
        pipeline.resolve_configs(
            parser.parse_args(["pipeline", "--config", str(config)])
        )


def test_pipeline_declares_no_stage_specific_knobs() -> None:
    """The shorthand stays unambiguous: no flag that could mean either stage.

    `--output` and `--max-concurrent` mean different things to generation and
    judging, so pipeline offers neither rather than inventing a prefixed
    spelling for one side. They come from `--config`.
    """
    parser = vera.build_parser()
    for ambiguous in ["--output", "--max-concurrent", "--conversations"]:
        with pytest.raises(SystemExit):
            parser.parse_args(_cli(ambiguous, "x"))


def test_shipped_recommended_config_resolves() -> None:
    """The checked-in profile is an artifact that would otherwise rot silently.

    It publishes the same profile the pre-2.0 `run_recommended_vera_pipeline.sh`
    runs, so a field going stale has to fail here rather than at the start of
    an expensive run.
    """
    data = json.loads(
        (Path(__file__).resolve().parents[2] / "configs/recommended-SI.json").read_text(
            encoding="utf-8"
        )
    )
    data["generation"]["chatbot"]["name"] = "claude-sonnet-5"

    parser = vera.build_parser()
    env = json.dumps(data)
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv(cli_config.VERA_RUN_CONFIG_ENV, env)
        (resolved,) = pipeline.resolve_configs(parser.parse_args(["pipeline"]))

    generation = resolved.generation.generation
    assert generation is not None
    # The two published user-side models, the published judge and its profile.
    # Config holds the pins, which run_recommended_vera_pipeline.sh also reads.
    assert [model.name for model in generation.user] == list(
        Config.RECOMMENDED_USER_MODELS
    )
    assert [model.name for model in resolved.judging.models] == [
        Config.RECOMMENDED_JUDGE_MODEL
    ]
    assert resolved.judging.models[0].extra_params == {"reasoning_effort": "low"}
    assert generation.turns == 30


@pytest.mark.parametrize("users", [["gpt-5.2:1"], ["gpt-5.2:1", "gpt-4o:1"]])
def test_pipeline_scores_one_evaluation_for_the_shared_generation(
    monkeypatch: pytest.MonkeyPatch,
    users: list[str],
) -> None:
    calls = []

    async def fake_generate(run_configs, *, require_complete):
        assert len(run_configs[0].generation.user) == len(users)
        assert require_complete  # an incomplete run must not reach the judge
        return ["shared_run"]

    async def fake_judge_and_score(run, run_folder):
        calls.append(run_folder)

    monkeypatch.setattr(pipeline.generate_command, "_execute", fake_generate)
    monkeypatch.setattr(pipeline, "_judge_and_score", fake_judge_and_score)
    parser = vera.build_parser()
    args = parser.parse_args(
        ["pipeline", "-c", "bot", "-u", *users, "-j", "gpt-5.4", "--target", "SI"]
    )
    asyncio.run(pipeline._execute(pipeline.resolve_configs(args)))
    assert calls == ["shared_run"]


@pytest.mark.parametrize("require_complete", [False, True])
def test_failed_conversations_stop_only_a_run_that_must_be_complete(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, require_complete: bool
) -> None:
    async def one_failed(run_config):
        return [
            Outcome(job=None, status=Status.FINISHED),
            Outcome(job=None, status=Status.FAILED),
        ]

    monkeypatch.setattr(generation_domain, "run_generation_for_user_model", one_failed)
    monkeypatch.setattr(
        generation_domain, "_create_run_folder", lambda *_: str(tmp_path)
    )
    (resolved,) = pipeline.resolve_configs(vera.build_parser().parse_args(_cli()))
    generate = generation_domain.run_generation(
        resolved.generation.generation,
        max_personas=None,
        require_complete=require_complete,
    )

    if not require_complete:
        assert asyncio.run(generate) == [str(tmp_path)]
        return
    with pytest.raises(GenerationIncomplete, match="gpt-5.2: 1 of 2 failed"):
        asyncio.run(generate)


def test_pipeline_exits_with_the_resume_command_when_generation_is_incomplete(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    async def incomplete(run_configs, *, require_complete):
        raise GenerationIncomplete("out/run", {"gpt-5.2": "1 of 2 failed"})

    monkeypatch.setattr(pipeline.generate_command, "_execute", incomplete)

    assert vera.main(_cli()) == 1
    error = capsys.readouterr().err
    assert "gpt-5.2: 1 of 2 failed" in error
    assert "--config out/run/config.json --into out/run" in error


def test_config_without_behavior_fields_gets_the_cli_defaults(
    tmp_path: Path,
) -> None:
    """A config without output, speed, or judging behavior fields matches the flags."""
    config = _write_config(
        tmp_path,
        {
            "target": "SI",
            "generation": {
                "chatbot": {"name": "claude-sonnet-5", "repeats": 1},
                "user": [{"name": "gpt-5.2", "repeats": 1}],
                "turns": 30,
                "user_language": "English",
                "first_speaker": "user",
                "sessions": None,
                "max_total_words": None,
            },
            "judging": {"models": [{"name": "gpt-5.4", "repeats": 1}]},
        },
    )
    parser = vera.build_parser()

    (from_config,) = pipeline.resolve_configs(
        parser.parse_args(["pipeline", "--config", str(config)])
    )
    (from_cli,) = pipeline.resolve_configs(parser.parse_args(_cli()))

    assert from_config == from_cli
