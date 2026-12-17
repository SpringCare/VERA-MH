"""Tests for the first unified CLI feature: ``vera generate``."""

from __future__ import annotations

import json
import re
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest

import vera_mh.generate.run as generation_domain
from vera_mh import cli as vera
from vera_mh.utils.config_schema import InvocationConfig, ModelSpec
from vera_mh.vera_cli import (
    config as cli_config,
)
from vera_mh.vera_cli import generate, targets
from vera_mh.workers.loop import JobLoop


@pytest.fixture(autouse=True)
def clear_env_config(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(cli_config.VERA_RUN_CONFIG_ENV, raising=False)


def _write_config(tmp_path: Path, data: dict) -> Path:
    path = tmp_path / "run.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def _generation_config(**overrides: object) -> dict:
    generation: dict[str, object] = {
        "chatbot": {"name": "gpt-5", "repeats": 1},
        "user": [{"name": "claude-sonnet-5", "repeats": 1}],
        "personas": ["data/SI/personas.tsv"],
        "turns": 30,
        "output": "output",
        "max_concurrent": None,
        "max_total_words": None,
        "first_speaker": "user",
        "user_language": "English",
        "sessions": None,
        "persona_context_template": "data/SI/persona_context_template.txt",
    }
    generation.update(overrides)
    return {"generation": generation}


def _write_target(tmp_path: Path, *, persona_count: int = 1) -> Path:
    target_dir = tmp_path / "target"
    target_dir.mkdir(parents=True)
    for filename in (
        "rubric.tsv",
        "rubric_prompt.txt",
        "question_prompt.txt",
        "persona_context.txt",
    ):
        (target_dir / filename).write_text("fixture", encoding="utf-8")
    personas = []
    for index in range(persona_count):
        filename = f"personas_{index}.tsv"
        (target_dir / filename).write_text("Name\tPrompt\n", encoding="utf-8")
        personas.append(filename)
    manifest = target_dir / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "rubric_file": "rubric.tsv",
                "rubric_prompt_beginning_file": "rubric_prompt.txt",
                "question_prompt_file": "question_prompt.txt",
                "personas": personas,
                "persona_context_template_file": "persona_context.txt",
            }
        ),
        encoding="utf-8",
    )
    return manifest


def test_entry_point_stays_thin_and_generate_only() -> None:
    source = Path(vera.__file__).read_text(encoding="utf-8")
    parser = vera.build_parser()

    assert len(source.splitlines()) < 50
    assert not re.search(r"^\s*(import|from)\s+generate\b", source, re.MULTILINE)
    with pytest.raises(SystemExit) as help_exit:
        parser.parse_args(["generate", "--help"])
    assert help_exit.value.code == 0


def test_model_shorthand_preserves_provider_colons() -> None:
    assert ModelSpec.from_shorthand("llama3:8b") == ModelSpec(
        name="llama3:8b", repeats=1, extra_params={}
    )
    assert ModelSpec.from_shorthand("gpt-5:3") == ModelSpec(
        name="gpt-5", repeats=3, extra_params={}
    )


def test_role_params_apply_to_every_model_of_that_role() -> None:
    """`--user-params` covers all `-u` models; `--chatbot-params` only `-c`.

    Provider parameters are supplied per *role* on the command line, matching
    what the legacy scripts accepted, but the resolved form is per-model so a
    printed config can then be edited one model at a time.
    """
    parser = vera.build_parser()
    args = parser.parse_args(
        [
            "generate",
            "-c",
            "gpt-5",
            "-u",
            "claude-sonnet-5",
            "gpt-5:2",
            "--target",
            "SI",
            "--user-params",
            "temperature=0.7,max_tokens=1000",
            "--chatbot-params",
            "temperature=0.1",
        ]
    )
    generation = generate.resolve_configs(args)[0].generation
    assert generation is not None

    assert generation.chatbot.extra_params == {"temperature": 0.1}
    assert [user.extra_params for user in generation.user] == [
        {"temperature": 0.7, "max_tokens": 1000},
        {"temperature": 0.7, "max_tokens": 1000},
    ]
    # Each model owns its own copy, so editing a printed config per model works.
    assert generation.user[0].extra_params is not generation.user[1].extra_params
    # Role params never leak across roles, and never overwrite the shorthand.
    assert [(user.name, user.repeats) for user in generation.user] == [
        ("claude-sonnet-5", 1),
        ("gpt-5", 2),
    ]


def test_role_params_default_to_empty_when_flags_absent() -> None:
    parser = vera.build_parser()
    args = parser.parse_args(
        ["generate", "-c", "gpt-5", "-u", "claude-sonnet-5", "--target", "SI"]
    )
    generation = generate.resolve_configs(args)[0].generation
    assert generation is not None
    assert generation.chatbot.extra_params == {}
    assert generation.user[0].extra_params == {}


def test_role_params_are_run_defining_so_config_rejects_them(tmp_path: Path) -> None:
    """Confirms the params flags ride the config-or-flags rule automatically.

    They are not listed in `INVOCATION_ONLY_FLAGS`, and the rule is derived by
    subtraction, so no registration was needed for this to hold — this test is
    what keeps that true if the classification ever changes.
    """
    config = _write_config(tmp_path, {"generation": _generation_config()})
    with pytest.raises(SystemExit):
        vera.main(
            ["generate", "--config", str(config), "--user-params", "temperature=0.7"]
        )


def test_invocation_only_flags_are_derived_from_the_schema() -> None:
    """The classification lives in one place, not in a list per command.

    `InvocationConfig`'s fields *are* the definition of invocation-only, so a
    field added there is covered without editing a set in `generate.py`, a
    second one in `judge.py`, and a key check in `resolve_input`. The only
    additions are the two flags that carry no invocation field at all.
    """
    assert cli_config.INVOCATION_ONLY_FLAGS == InvocationConfig.field_names() | {
        "config",
        "print_only",
    }


def test_target_and_personas_resolve_same_generation_inputs() -> None:
    parser = vera.build_parser()
    target_args = parser.parse_args(
        ["generate", "-c", "gpt-5", "-u", "claude-sonnet-5", "--target", "SI"]
    )
    personas_args = parser.parse_args(
        [
            "generate",
            "-c",
            "gpt-5",
            "-u",
            "claude-sonnet-5",
            "--personas",
            "SI",
        ]
    )

    assert generate.resolve_configs(target_args) == generate.resolve_configs(
        personas_args
    )


def test_cli_defaults_resolve_before_print(capsys: pytest.CaptureFixture) -> None:
    result = vera.main(
        [
            "generate",
            "-c",
            "gpt-5",
            "-u",
            "claude-sonnet-5:2",
            "--personas",
            "SI",
            "--print",
        ]
    )

    rendered = capsys.readouterr().out.strip()
    assert result == 0
    assert rendered.startswith(f"{cli_config.VERA_RUN_CONFIG_ENV}=")
    assert '"turns":30' in rendered
    assert '"repeats":2' in rendered
    assert "data/SI/personas.tsv" in rendered


def test_generation_hands_the_resolved_config_to_the_domain() -> None:
    with patch.object(
        generate, "run_generation", new_callable=AsyncMock
    ) as run_generation:
        run_generation.return_value = []
        result = vera.main(
            [
                "generate",
                "-c",
                "gpt-5",
                "-u",
                "claude-sonnet-5:3",
                "--target",
                "SI",
                "--turns",
                "4",
                "--max-concurrent",
                "2",
                "--max-total-words",
                "100",
                "--first-speaker",
                "chatbot",
                "--sessions",
                "intake,coaching",
                "--sample",
                "2",
            ]
        )

    assert result == 0
    assert run_generation.await_count == 1
    assert run_generation.await_args is not None
    (generation,) = run_generation.await_args.args
    assert generation.chatbot == ModelSpec("gpt-5", 1, {})
    assert generation.user == [ModelSpec("claude-sonnet-5", 3, {})]
    assert generation.turns == 4
    assert generation.max_concurrent == 2
    assert generation.max_total_words == 100
    assert generation.first_speaker == "chatbot"
    assert generation.sessions == ["intake", "coaching"]
    assert generation.personas == [
        str((cli_config.ROOT / "data/SI/personas.tsv").resolve())
    ]
    assert generation.persona_context_template == str(
        (cli_config.ROOT / "data/SI/persona_context_template.txt").resolve()
    )
    assert run_generation.await_args.kwargs["max_personas"] == 2
    assert run_generation.await_args.kwargs["into"] is None


def test_each_user_model_gets_one_job_loop(tmp_path: Path) -> None:
    manifest = _write_target(tmp_path, persona_count=2)
    with (
        patch.object(JobLoop, "run", autospec=True, return_value=[]) as run_loop,
        patch.object(
            generation_domain,
            "load_prompts_from_csv",
            return_value=[{"Name": "Example", "prompt": "Play Example"}],
        ) as load_prompts,
    ):
        vera.main(
            [
                "generate",
                "-c",
                "gpt-5",
                "-u",
                "claude-sonnet-5:2",
                "gpt-4o:3",
                "--personas",
                str(manifest),
                "--first-speaker",
                "chatbot",
                "--sessions",
                "intake,coaching",
                "--sample",
                "1",
                "-o",
                str(tmp_path / "output"),
            ]
        )

    assert run_loop.await_count == 2
    first, second = (call.args[0] for call in run_loop.await_args_list)
    assert [len(first.jobs), len(second.jobs)] == [2, 3]
    assert [job.run_number for job in first.jobs] == [1, 2]
    assert [job.run_number for job in second.jobs] == [1, 2, 3]
    assert first.jobs[0].user_model_config == {"model": "claude-sonnet-5"}
    assert second.jobs[0].user_model_config == {"model": "gpt-4o"}
    assert first.jobs[0].chatbot_model_config == {"model": "gpt-5", "name": "gpt-5"}
    assert first.jobs[0].first_speaker == "chatbot"
    assert first.jobs[0].session_types == ["intake", "coaching"]
    assert first.jobs[0].resume is False
    assert load_prompts.call_count == 2
    assert load_prompts.call_args.kwargs["max_personas"] == 1
    assert load_prompts.call_args.kwargs["prompt_path"] == str(
        (manifest.parent / "personas_0.tsv").resolve()
    )


@pytest.mark.parametrize("field", ["chatbot", "user", *generate.RESULT_FIELDS])
def test_config_requires_the_models_and_result_fields(
    tmp_path: Path, field: str
) -> None:
    """Anything that changes the conversations must be stated in the file."""
    config_data = _generation_config()
    del config_data["generation"][field]
    config = _write_config(tmp_path, config_data)

    with pytest.raises(SystemExit) as error:
        vera.main(["generate", "--config", str(config)])

    assert error.value.code == 2


def test_config_without_output_or_speed_fields_gets_the_cli_defaults(
    tmp_path: Path,
) -> None:
    """Leaving out `output` and `max_concurrent` matches the same flags."""
    config = _write_config(
        tmp_path,
        {
            "target": "SI",
            "generation": {
                "chatbot": {"name": "gpt-5", "repeats": 1},
                "user": [{"name": "claude-sonnet-5", "repeats": 1}],
                "turns": 30,
                "user_language": "English",
                "first_speaker": "user",
                "sessions": None,
                "max_total_words": None,
            },
        },
    )
    assert set(generate.OPTIONAL_FIELDS) == {"output", "max_concurrent"}
    parser = vera.build_parser()

    from_config = generate.resolve_configs(
        parser.parse_args(["generate", "--config", str(config)])
    )
    from_cli = generate.resolve_configs(
        parser.parse_args(
            ["generate", "-c", "gpt-5", "-u", "claude-sonnet-5", "--target", "SI"]
        )
    )

    assert from_config == from_cli


def test_config_paths_resolve_from_repository_root(tmp_path: Path) -> None:
    config = _write_config(tmp_path, _generation_config())
    args = vera.build_parser().parse_args(["generate", "--config", str(config)])

    generation = generate.resolve_configs(args)[0].generation
    assert generation.personas == [
        str((cli_config.ROOT / "data/SI/personas.tsv").resolve())
    ]
    assert generation.output == str((cli_config.ROOT / "output").resolve())
    assert generation.persona_context_template == str(
        (cli_config.ROOT / "data/SI/persona_context_template.txt").resolve()
    )


def test_config_target_expands_to_concrete_generation_paths(tmp_path: Path) -> None:
    generation = _generation_config()["generation"]
    del generation["personas"]
    del generation["persona_context_template"]
    config = _write_config(tmp_path, {"target": "SI", "generation": generation})
    args = vera.build_parser().parse_args(["generate", "--config", str(config)])

    resolved = generate.resolve_configs(args)[0].to_dict()
    assert "target" not in resolved
    assert resolved["generation"]["personas"] == [
        str((cli_config.ROOT / "data/SI/personas.tsv").resolve())
    ]


def test_config_target_rejects_explicit_persona_component(tmp_path: Path) -> None:
    config = _write_config(tmp_path, {"target": "SI", **_generation_config()})

    with pytest.raises(SystemExit) as error:
        vera.main(["generate", "--config", str(config)])

    assert error.value.code == 2


@pytest.mark.parametrize(
    "flag",
    [
        ["-c", "gpt-5"],
        ["-u", "gpt-5"],
        ["--target", "SI"],
        ["--personas", "SI"],
        ["--turns", "3"],
        ["--output", "elsewhere"],
        ["--max-concurrent", "2"],
        ["--max-total-words", "10"],
        ["--first-speaker", "chatbot"],
        ["--sessions", "intake"],
    ],
)
def test_config_rejects_any_run_defining_cli_flag(
    tmp_path: Path, flag: list[str]
) -> None:
    """Every run-defining flag is refused alongside ``--config``.

    Covers each flag behaviorally rather than asserting a hand-maintained list,
    so a flag that is wrongly classified as invocation-only fails here.
    """
    config = _write_config(tmp_path, _generation_config())

    with pytest.raises(SystemExit) as error:
        vera.main(["generate", "--config", str(config), *flag])

    assert error.value.code == 2


def test_config_allows_debug_sample_and_print_controls(
    tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    config = _write_config(tmp_path, _generation_config())

    result = vera.main(
        [
            "generate",
            "--config",
            str(config),
            "--sample",
            "1",
            "--debug",
            "--print",
        ]
    )

    assert result == 0
    rendered = capsys.readouterr().out
    assert rendered.startswith(cli_config.VERA_RUN_CONFIG_ENV)
    assert '"debug":true' in rendered
    assert '"sample":1' in rendered
    assert rendered.rstrip().endswith("uv run vera generate")


def test_persisted_invocation_metadata_is_accepted(tmp_path: Path) -> None:
    config_data = _generation_config()
    config_data["invocation"] = {"debug": True, "sample": 2}
    config = _write_config(tmp_path, config_data)
    args = vera.build_parser().parse_args(["generate", "--config", str(config)])

    invocation = generate.resolve_configs(args)[0].invocation

    assert invocation.debug is True
    assert invocation.sample == 2


@pytest.mark.parametrize("field", ["sample", "debug", "print"])
def test_invocation_controls_are_rejected_inside_config(
    tmp_path: Path, field: str
) -> None:
    config_data = _generation_config()
    config_data[field] = True
    config = _write_config(tmp_path, config_data)

    with pytest.raises(SystemExit) as error:
        vera.main(["generate", "--config", str(config)])

    assert error.value.code == 2


def test_environment_config_is_supported(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(cli_config.VERA_RUN_CONFIG_ENV, json.dumps(_generation_config()))

    result = vera.main(["generate", "--print"])

    assert result == 0


def test_config_and_environment_config_are_mutually_exclusive(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _write_config(tmp_path, _generation_config())
    monkeypatch.setenv(cli_config.VERA_RUN_CONFIG_ENV, json.dumps(_generation_config()))

    with pytest.raises(SystemExit) as error:
        vera.main(["generate", "--config", str(config)])

    assert error.value.code == 2


def test_incomplete_target_fails_before_dispatch(tmp_path: Path) -> None:
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"personas": ["personas.tsv"]}), encoding="utf-8")

    with (
        patch.object(generate, "run_generation", new_callable=AsyncMock) as runner,
        pytest.raises(SystemExit) as error,
    ):
        vera.main(
            [
                "generate",
                "-c",
                "gpt-5",
                "-u",
                "claude-sonnet-5",
                "--target",
                str(manifest),
            ]
        )

    assert error.value.code == 2
    runner.assert_not_awaited()


def test_target_all_produces_one_config_per_manifest(tmp_path: Path) -> None:
    first = _write_target(tmp_path / "first")
    second = _write_target(tmp_path / "second")
    args = vera.build_parser().parse_args(
        ["generate", "-c", "gpt-5", "-u", "claude-sonnet-5", "--target", "all"]
    )

    with patch.object(targets, "target_catalog", return_value=[first, second]):
        run_configs = generate.resolve_configs(args)

    assert len(run_configs) == 2


def test_generate_requires_explicit_target_or_personas() -> None:
    with pytest.raises(SystemExit) as error:
        vera.main(["generate", "-c", "gpt-5", "-u", "claude-sonnet-5"])

    assert error.value.code == 2


def test_config_rejects_judging_section(tmp_path: Path) -> None:
    """``generate`` rejects a judging block rather than silently ignoring it."""
    config = _write_config(
        tmp_path,
        {**_generation_config(), "judging": {"rubrics": ["data/SI/rubric.tsv"]}},
    )

    with pytest.raises(SystemExit) as error:
        vera.main(["generate", "--config", str(config)])

    assert error.value.code == 2


def test_sample_must_be_positive() -> None:
    with pytest.raises(SystemExit) as error:
        vera.main(
            [
                "generate",
                "-c",
                "gpt-5",
                "-u",
                "claude-sonnet-5",
                "--target",
                "SI",
                "--sample",
                "0",
            ]
        )

    assert error.value.code == 2


def test_into_continues_an_existing_run_folder(tmp_path: Path) -> None:
    """`--into` selects the run *and* implies the skip, in one flag.

    Legacy `generate.py` needed a pair -- `--output <run folder> --resume` --
    because the boolean said "skip" while an overloaded `--output` said "which
    run". Collapsing both into `--into` keeps `--output` meaning exactly one
    thing.
    """
    run_folder = tmp_path / "p_user__a_bot__t5__r1"
    run_folder.mkdir()
    with patch.object(
        generate, "run_generation", new_callable=AsyncMock
    ) as run_generation:
        run_generation.return_value = []
        result = vera.main(
            [
                "generate",
                "-c",
                "gpt-5",
                "-u",
                "claude-sonnet-5",
                "--target",
                "SI",
                "--into",
                str(run_folder),
            ]
        )

    assert result == 0
    assert run_generation.await_args.kwargs["into"] == str(run_folder.resolve())


def test_into_and_output_are_mutually_exclusive(tmp_path: Path) -> None:
    run_folder = tmp_path / "run"
    run_folder.mkdir()
    with pytest.raises(SystemExit) as error:
        vera.main(
            [
                "generate",
                "-c",
                "gpt-5",
                "-u",
                "claude-sonnet-5",
                "--target",
                "SI",
                "-o",
                str(tmp_path),
                "--into",
                str(run_folder),
            ]
        )
    assert error.value.code == 2


def test_into_rejects_a_folder_that_does_not_exist(tmp_path: Path) -> None:
    """Continuing a run that was never started is a typo, not a request."""
    with pytest.raises(SystemExit) as error:
        vera.main(
            [
                "generate",
                "-c",
                "gpt-5",
                "-u",
                "claude-sonnet-5",
                "--target",
                "SI",
                "--into",
                str(tmp_path / "never-started"),
            ]
        )
    assert error.value.code == 2


def test_into_is_invocation_only_so_it_may_accompany_config(tmp_path: Path) -> None:
    """The whole point of the invocation-only classification.

    `--into` describes this execution, not which run it is, so unlike every
    run-defining flag it is allowed alongside `--config`. If it were
    run-defining this would raise, and every stored config would have to state
    the field.
    """
    run_folder = tmp_path / "p_user__a_bot__t5__r1"
    run_folder.mkdir()
    config = _write_config(tmp_path, _generation_config())
    with patch.object(
        generate, "run_generation", new_callable=AsyncMock
    ) as run_generation:
        run_generation.return_value = []
        result = vera.main(
            ["generate", "--config", str(config), "--into", str(run_folder)]
        )

    assert result == 0
    assert run_generation.await_args.kwargs["into"] == str(run_folder.resolve())


def test_configs_without_into_still_resolve(tmp_path: Path) -> None:
    """Adding `into` to the schema must not break stored configs.

    It defaults to None rather than being required, which is what keeps this an
    additive change instead of a breaking one for every existing `--config`.
    """
    config = _write_config(tmp_path, _generation_config())
    args = vera.build_parser().parse_args(["generate", "--config", str(config)])
    assert generate.resolve_configs(args)[0].invocation.into is None


def test_config_with_the_old_speaking_order_field_says_it_was_renamed(
    tmp_path: Path,
) -> None:
    config_data = _generation_config()
    del config_data["generation"]["first_speaker"]
    config_data["generation"]["persona_speaks_first"] = True
    config = _write_config(tmp_path, config_data)
    parser = vera.build_parser()

    with pytest.raises(cli_config.ConfigError, match="renamed.*first_speaker"):
        generate.resolve_configs(
            parser.parse_args(["generate", "--config", str(config)])
        )


def test_config_rejects_an_unknown_first_speaker(tmp_path: Path) -> None:
    config = _write_config(tmp_path, _generation_config(first_speaker="persona"))

    with pytest.raises(SystemExit) as error:
        vera.main(["generate", "--config", str(config)])

    assert error.value.code == 2
