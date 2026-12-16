"""Tests for the ``vera judge`` command."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest

from tests.mocks.run_record import generation_run_fixture
from vera_mh import cli as vera
from vera_mh.utils.config_schema import RubricFiles
from vera_mh.utils.conversation_layout import resolve_conversation_input
from vera_mh.vera_cli import config as cli_config
from vera_mh.vera_cli import judge


@pytest.fixture(autouse=True)
def clear_env_config(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(cli_config.VERA_RUN_CONFIG_ENV, raising=False)


def _generation_run(tmp_path: Path, *, conversations: int = 1) -> Path:
    """Create a folder shaped like a generation run, which judge derives output from."""
    run = generation_run_fixture(tmp_path)
    transcripts = run / "user"
    for index in range(conversations):
        (transcripts / f"c{index}.txt").write_text("transcript", encoding="utf-8")
    return run


def _flat_folder(tmp_path: Path) -> Path:
    """Create a legacy flat folder of transcripts, with no derivable run root."""
    folder = tmp_path / "flat"
    folder.mkdir(parents=True)
    (folder / "c.txt").write_text("transcript", encoding="utf-8")
    return folder


def _write_config(tmp_path: Path, data: dict) -> Path:
    path = tmp_path / "run.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def _judging_config(tmp_path: Path, **overrides: object) -> dict:
    judging: dict[str, object] = {
        "models": [{"name": "gpt-4o", "repeats": 1}],
        "conversations": [str(_generation_run(tmp_path))],
        "rubrics": [
            {
                "rubric_file": "data/SI/rubric.tsv",
                "rubric_prompt_beginning_file": "data/SI/rubric_prompt_beginning.txt",
                "question_prompt_file": "data/SI/question_prompt.txt",
            }
        ],
        "output": "output",
        "max_concurrent": None,
        "per_judge": False,
    }
    judging.update(overrides)
    return {"judging": judging}


def test_judge_is_registered_and_has_help() -> None:
    parser = vera.build_parser()
    with pytest.raises(SystemExit) as exit_info:
        parser.parse_args(["judge", "--help"])
    assert exit_info.value.code == 0


def test_target_and_rubric_resolve_the_same_rubric(tmp_path: Path) -> None:
    """`--target` and `--rubric` differ in intent only, like generate's --personas."""
    run = _generation_run(tmp_path)
    parser = vera.build_parser()
    base = ["judge", "-j", "gpt-4o", "--conversations", str(run)]

    from_target = judge.resolve_configs(parser.parse_args([*base, "--target", "SI"]))
    from_rubric = judge.resolve_configs(parser.parse_args([*base, "--rubric", "SI"]))

    assert from_target == from_rubric


def test_output_defaults_beside_the_conversation_run(tmp_path: Path) -> None:
    run = _generation_run(tmp_path)
    args = vera.build_parser().parse_args(
        ["judge", "-j", "gpt-4o", "--conversations", str(run), "--target", "SI"]
    )

    judging = judge.resolve_configs(args)[0].judging
    assert judging is not None
    assert judging.output == str(tmp_path.resolve())


def test_flat_folder_requires_chatbot(tmp_path: Path) -> None:
    """External inputs must identify the chatbot under test."""
    folder = _flat_folder(tmp_path)

    with pytest.raises(SystemExit) as error:
        vera.main(
            ["judge", "-j", "gpt-4o", "--conversations", str(folder), "--target", "SI"]
        )

    assert error.value.code == 2


@pytest.mark.parametrize("name", [".", "..", "a/b", r"a\b"])
def test_external_run_folder_must_be_one_name(tmp_path, name):
    argv = [
        "judge",
        "-j",
        "gpt-4o",
        "--target",
        "SI",
        "--conversations",
        str(_flat_folder(tmp_path)),
        "--chatbot",
        "test",
        "--run-folder",
        name,
    ]
    with pytest.raises(ValueError, match="single"):
        judge.resolve_configs(vera.build_parser().parse_args(argv))


def test_flat_folder_works_with_explicit_output(tmp_path: Path) -> None:
    folder = _flat_folder(tmp_path)
    destination = tmp_path / "evals"
    args = vera.build_parser().parse_args(
        [
            "judge",
            "-j",
            "gpt-4o",
            "--conversations",
            str(folder),
            "--chatbot",
            "acme-bot",
            "--target",
            "SI",
            "-o",
            str(destination),
        ]
    )

    judging = judge.resolve_configs(args)[0].judging
    assert judging is not None
    assert judging.output == str(destination.resolve())


def test_target_all_is_rejected(tmp_path: Path) -> None:
    """Deferred to the Traceability phase: N rubrics would share one output folder."""
    run = _generation_run(tmp_path)

    with pytest.raises(SystemExit) as error:
        vera.main(
            ["judge", "-j", "gpt-4o", "--conversations", str(run), "--target", "all"]
        )

    assert error.value.code == 2


def test_multiple_conversation_folders_are_rejected(tmp_path: Path) -> None:
    """Exactly one folder; judge separately and combine with vera pool."""
    first = _generation_run(tmp_path / "a")
    second = _generation_run(tmp_path / "b")

    with pytest.raises(SystemExit) as error:
        vera.main(
            [
                "judge",
                "-j",
                "gpt-4o",
                "--conversations",
                str(first),
                str(second),
                "--target",
                "SI",
            ]
        )

    assert error.value.code == 2


def test_judge_params_apply_to_every_model(tmp_path: Path) -> None:
    run = _generation_run(tmp_path)
    args = vera.build_parser().parse_args(
        [
            "judge",
            "-j",
            "gpt-4o:2",
            "claude:1",
            "--conversations",
            str(run),
            "--target",
            "SI",
            "--judge-params",
            "temperature=0,max_tokens=500",
        ]
    )

    judging = judge.resolve_configs(args)[0].judging
    assert judging is not None
    assert [model.extra_params for model in judging.models] == [
        {"temperature": 0, "max_tokens": 500},
        {"temperature": 0, "max_tokens": 500},
    ]


def test_repeated_model_name_is_rejected(tmp_path: Path) -> None:
    """The domain keys judge models by name, so duplicates would silently collapse."""
    run = _generation_run(tmp_path)

    with pytest.raises(SystemExit) as error:
        vera.main(
            [
                "judge",
                "-j",
                "gpt-4o",
                "gpt-4o",
                "--conversations",
                str(run),
                "--target",
                "SI",
            ]
        )

    assert error.value.code == 2


def test_per_model_judge_params_are_rejected(tmp_path: Path) -> None:
    """The domain takes one params dict, so differing per-model params must error."""
    config_data = _judging_config(
        tmp_path,
        models=[
            {"name": "gpt-4o", "repeats": 1, "temperature": 0},
            {"name": "claude", "repeats": 1, "temperature": 1},
        ],
    )

    with pytest.raises(SystemExit) as error:
        vera.main(["judge", "--config", str(_write_config(tmp_path, config_data))])

    assert error.value.code == 2


def test_judge_requires_target_or_rubric(tmp_path: Path) -> None:
    run = _generation_run(tmp_path)

    with pytest.raises(SystemExit) as error:
        vera.main(["judge", "-j", "gpt-4o", "--conversations", str(run)])

    assert error.value.code == 2


def test_judge_requires_conversations() -> None:
    with pytest.raises(SystemExit) as error:
        vera.main(["judge", "-j", "gpt-4o", "--target", "SI"])

    assert error.value.code == 2


def test_config_rejects_generation_section(tmp_path: Path) -> None:
    """`judge` rejects a generation block rather than silently ignoring it."""
    config_data = _judging_config(tmp_path)
    config_data["generation"] = {"chatbot": {"name": "x", "repeats": 1}}

    with pytest.raises(SystemExit) as error:
        vera.main(["judge", "--config", str(_write_config(tmp_path, config_data))])

    assert error.value.code == 2


def test_config_rejects_run_defining_cli_flag(tmp_path: Path) -> None:
    config = _write_config(tmp_path, _judging_config(tmp_path))

    with pytest.raises(SystemExit) as error:
        vera.main(["judge", "--config", str(config), "-j", "gpt-4o"])

    assert error.value.code == 2


def test_config_target_rejects_explicit_rubrics(tmp_path: Path) -> None:
    config_data = _judging_config(tmp_path)
    config_data["target"] = "SI"

    with pytest.raises(SystemExit) as error:
        vera.main(["judge", "--config", str(_write_config(tmp_path, config_data))])

    assert error.value.code == 2


def test_config_paths_resolve_from_repository_root(tmp_path: Path) -> None:
    config = _write_config(tmp_path, _judging_config(tmp_path))
    args = vera.build_parser().parse_args(["judge", "--config", str(config)])

    judging = judge.resolve_configs(args)[0].judging
    assert judging is not None
    assert judging.rubrics[0].rubric_file == str(
        (cli_config.ROOT / "data/SI/rubric.tsv").resolve()
    )
    assert judging.output == str((cli_config.ROOT / "output").resolve())


def test_every_rubric_file_is_resolved_not_just_the_first(tmp_path: Path) -> None:
    """`RubricFiles` is the resolved form, so all three fields must be absolute.

    Asserting only `rubric_file` (as the test above does) would pass even if the
    two prompt paths were handed through unresolved, which is exactly the shape
    the old two-step construction made possible.
    """
    config = _write_config(tmp_path, _judging_config(tmp_path))
    args = vera.build_parser().parse_args(["judge", "--config", str(config)])

    judging = judge.resolve_configs(args)[0].judging
    assert judging is not None
    rubric = judging.rubrics[0]
    assert [
        rubric.rubric_file,
        rubric.rubric_prompt_beginning_file,
        rubric.question_prompt_file,
    ] == [
        str((cli_config.ROOT / "data/SI/rubric.tsv").resolve()),
        str((cli_config.ROOT / "data/SI/rubric_prompt_beginning.txt").resolve()),
        str((cli_config.ROOT / "data/SI/question_prompt.txt").resolve()),
    ]


def test_rubric_files_cannot_be_built_straight_from_a_config_entry() -> None:
    """The resolved-by-construction invariant has no `from_dict` escape hatch.

    If one is reintroduced, raw repo-relative config strings can reach
    `RubricFiles` again and the type stops meaning what it says.
    """
    assert not hasattr(RubricFiles, "from_dict")


def test_rubric_files_reject_a_relative_path() -> None:
    """A repo-relative path is rejected by the type, not just by the callers.

    The three resolved routes cannot exercise this: each resolves before
    constructing, so only a direct call can hand the type an unresolved path.
    Without the check, `"data/SI/rubric.tsv"` would be accepted and later opened
    relative to the working directory — a different file from the one a config
    naming that same string means.
    """
    with pytest.raises(ValueError, match="rubric_prompt_beginning_file") as error:
        RubricFiles(
            rubric_file=str((cli_config.ROOT / "data/SI/rubric.tsv").resolve()),
            rubric_prompt_beginning_file="data/SI/rubric_prompt_beginning.txt",
            question_prompt_file=str(
                (cli_config.ROOT / "data/SI/question_prompt.txt").resolve()
            ),
        )

    # The value as written appears, so the message is actionable without
    # reconstructing which of the three fields was passed through unresolved.
    assert "data/SI/rubric_prompt_beginning.txt" in str(error.value)


def test_missing_rubric_file_in_config_fails_before_dispatch(
    tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    """A typo'd rubric path fails at resolution, naming the field that named it.

    Existence is `vera_cli.config.config_path`'s job rather than `RubricFiles`',
    because only the boundary still knows which config field a bad path came
    from. This is the first test of that failure branch.

    Asserting the message, not just the exit code: every input error here exits
    2, so a code-only assertion would keep passing if the existence check were
    removed and something else rejected the config instead.
    """
    config_data = _judging_config(tmp_path)
    config_data["judging"]["rubrics"][0]["rubric_file"] = "data/SI/rubirc.tsv"

    with pytest.raises(SystemExit) as error:
        vera.main(["judge", "--config", str(_write_config(tmp_path, config_data))])

    assert error.value.code == 2
    message = capsys.readouterr().err
    assert "judging.rubrics.rubric_file" in message
    assert "does not exist or is not a file" in message


def test_missing_rubric_file_in_target_fails_before_dispatch(
    tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    """The target route's existence check is `load_target`'s, and it also holds.

    Pins that the guarantee survives on both routes, so removing either check
    cannot be masked by the other.
    """
    target_dir = tmp_path / "target"
    target_dir.mkdir(parents=True)
    for filename in ("rubric.tsv", "rubric_prompt.txt", "personas.tsv"):
        (target_dir / filename).write_text("fixture", encoding="utf-8")
    # Every field but `question_prompt_file` names a real file, so the manifest
    # is well-formed and only the dangling entry can fail it.
    manifest = target_dir / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "rubric_file": "rubric.tsv",
                "rubric_prompt_beginning_file": "rubric_prompt.txt",
                "question_prompt_file": "question_prompt.txt",
                "personas": ["personas.tsv"],
                "persona_context_template_file": "rubric_prompt.txt",
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(SystemExit) as error:
        vera.main(
            [
                "judge",
                "-j",
                "gpt-4o",
                "--conversations",
                str(_generation_run(tmp_path)),
                "--target",
                str(manifest),
            ]
        )

    assert error.value.code == 2
    message = capsys.readouterr().err
    assert "question_prompt_file" in message
    assert "does not exist or is not a file" in message


def test_resolved_run_omits_the_generation_section(tmp_path: Path) -> None:
    """A judging run must not emit `generation: null`.

    `to_dict` output doubles as input config, and `generate` rejects unknown
    top-level fields, so a null section would make `--print` emit something the
    other command refuses.
    """
    run = _generation_run(tmp_path)
    args = vera.build_parser().parse_args(
        ["judge", "-j", "gpt-4o", "--conversations", str(run), "--target", "SI"]
    )

    resolved = judge.resolve_configs(args)[0].to_dict()
    assert "generation" not in resolved
    assert set(resolved) == {"invocation", "judging"}


def test_print_round_trips_through_the_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`--print` emits a config that reproduces the same resolved run."""
    run = _generation_run(tmp_path)
    parser = vera.build_parser()
    first = judge.resolve_configs(
        parser.parse_args(
            ["judge", "-j", "gpt-4o:2", "--conversations", str(run), "--target", "SI"]
        )
    )[0]

    monkeypatch.setenv(cli_config.VERA_RUN_CONFIG_ENV, json.dumps(first.to_dict()))
    replayed = judge.resolve_configs(parser.parse_args(["judge"]))

    assert replayed == [first]


def test_sample_caps_conversations_judged(tmp_path: Path) -> None:
    """`--sample` is the shared debug cap; for judge it limits conversations."""
    run = _generation_run(tmp_path, conversations=3)
    with patch.object(judge, "run_judging", new_callable=AsyncMock) as run_judging:
        vera.main(
            [
                "judge",
                "-j",
                "gpt-4o",
                "--conversations",
                str(run),
                "--target",
                "SI",
                "--sample",
                "2",
            ]
        )

    assert run_judging.await_count == 1
    assert run_judging.await_args is not None
    assert run_judging.await_args.kwargs["sample"] == 2


def test_execution_forwards_resolved_values(tmp_path: Path) -> None:
    run = _generation_run(tmp_path)
    with patch.object(judge, "run_judging", new_callable=AsyncMock) as run_judging:
        result = vera.main(
            [
                "judge",
                "-j",
                "gpt-4o:3",
                "--conversations",
                str(run),
                "--target",
                "SI",
                "--max-concurrent",
                "4",
                "--per-judge",
            ]
        )

    assert result == 0
    assert run_judging.await_args is not None
    (judging,) = run_judging.await_args.args
    assert {model.name: model.repeats for model in judging.models} == {"gpt-4o": 3}
    assert judging.max_concurrent == 4
    assert judging.per_judge is True
    assert judging.output == str(tmp_path.resolve())
    # A parent to mint a new `j_*` run under, not an existing run to land in.
    assert run_judging.await_args.kwargs["into"] is None
    transcripts_dir, _, _ = resolve_conversation_input(judging.conversations[0])
    assert transcripts_dir == str(run / "user")
    assert judging.rubrics[0].rubric_file == str(
        (cli_config.ROOT / "data/SI/rubric.tsv").resolve()
    )


def test_config_target_resolves_the_rubric_bundle(tmp_path: Path) -> None:
    """A config naming a `target` resolves to that target's three rubric files.

    This route had no happy-path test, so the projection from a resolved target
    onto judging's three fields was unexercised — the branch a refactor of it
    could break silently. Matches `test_target_and_rubric_resolve_the_same_rubric`,
    which covers the flag route.
    """
    config_data = {
        "target": "SI",
        "judging": {
            "models": [{"name": "gpt-4o", "repeats": 1}],
            "conversations": [str(_generation_run(tmp_path))],
            "output": "output",
            "max_concurrent": None,
            "per_judge": False,
        },
    }
    args = vera.build_parser().parse_args(
        ["judge", "--config", str(_write_config(tmp_path, config_data))]
    )

    judging = judge.resolve_configs(args)[0].judging
    assert judging is not None
    rubric = judging.rubrics[0]
    assert [
        rubric.rubric_file,
        rubric.rubric_prompt_beginning_file,
        rubric.question_prompt_file,
    ] == [
        str((cli_config.ROOT / "data/SI/rubric.tsv").resolve()),
        str((cli_config.ROOT / "data/SI/rubric_prompt_beginning.txt").resolve()),
        str((cli_config.ROOT / "data/SI/question_prompt.txt").resolve()),
    ]


def test_into_continues_an_existing_evaluation_run(tmp_path: Path) -> None:
    """Judge gets the same flag, and passes it on as `into`: the exact folder
    to land back in, rather than a parent to mint a new `j_*` run under."""
    run = _generation_run(tmp_path)
    evaluation = tmp_path / "j_gpt_4o__existing"
    evaluation.mkdir()
    with patch.object(judge, "run_judging", new_callable=AsyncMock) as run_judging:
        run_judging.return_value = ([], str(evaluation))
        result = vera.main(
            [
                "judge",
                "-j",
                "gpt-4o",
                "--conversations",
                str(run / "user"),
                "--target",
                "SI",
                "--into",
                str(evaluation),
            ]
        )

    assert result == 0
    kwargs = run_judging.await_args.kwargs
    assert kwargs["into"] == str(evaluation.resolve())
    # A continued run keeps the record it started with.
    assert kwargs["run_record"] is None


def test_config_without_behavior_fields_gets_the_cli_defaults(
    tmp_path: Path,
) -> None:
    """A config that states only models, conversations, and target matches the flags.

    That includes `output`, which lands beside the conversation run either way.
    """
    run = _generation_run(tmp_path)
    config = _write_config(
        tmp_path,
        {
            "target": "SI",
            "judging": {
                "models": [{"name": "gpt-4o", "repeats": 1}],
                "conversations": [str(run)],
            },
        },
    )
    parser = vera.build_parser()

    from_config = judge.resolve_configs(
        parser.parse_args(["judge", "--config", str(config)])
    )
    from_cli = judge.resolve_configs(
        parser.parse_args(
            ["judge", "-j", "gpt-4o", "--conversations", str(run), "--target", "SI"]
        )
    )

    assert from_config == from_cli
    assert from_config[0].judging is not None
    assert from_config[0].judging.output == str(tmp_path.resolve())


@pytest.mark.parametrize("field", ["models", "conversations"])
def test_config_requires_models_and_conversations(tmp_path: Path, field: str) -> None:
    data = _judging_config(tmp_path)
    del data["judging"][field]  # type: ignore[union-attr]
    config = _write_config(tmp_path, data)
    parser = vera.build_parser()

    with pytest.raises(
        cli_config.ConfigError, match=f"missing required field: {field}"
    ):
        judge.resolve_configs(parser.parse_args(["judge", "--config", str(config)]))
