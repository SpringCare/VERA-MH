"""The ``vera generate`` command: flags, resolution, and the workflow call.

Read this module top-down. It is the reference implementation of the command
contract described in `vera_cli/README.md`:

1. `run` is the entry point `cli.py` dispatches to.
2. `resolve_configs` picks one input form and produces canonical `RunConfig`s.
3. `_execute` hands each resolved run to the generation domain.
4. `register` declares the flags and attaches `run` as the subparser's handler.

`run`, `resolve_configs` and the shared flags in `register` delegate to
`run_command`, `resolve_with` and `add_common_flags` in `vera_cli/config.py`;
this module supplies only what is specific to the command.

Steps 1-3 are the path one run takes, in the order it takes them. `register`
comes last because it is a declaration rather than a step: `cli.py` calls it
once at startup, and its ~100 lines of flag definitions sit between the reader
and the logic if they come first. See `vera_cli/README.md` for what registering
a command means and why a command does not exist until it happens.

Nothing after `resolve_configs` reads an `argparse.Namespace`, and nothing
before `_execute` touches the generation domain.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from vera_mh.generate import run_generation
from vera_mh.utils.config_schema import (
    FIRST_SPEAKERS,
    GenerationConfig,
    InvocationConfig,
    RunConfig,
)
from vera_mh.utils.run_record import build_run_record
from vera_mh.utils.utils import parse_key_value_list

from .config import (
    ConfigError,
    add_common_flags,
    config_path,
    config_paths,
    config_section,
    flag_value,
    model_from_config,
    models_from_cli,
    models_from_config,
    path_from_root,
    required,
    resolve_with,
    run_command,
)
from .targets import (
    load_target,
    resolve_target_manifest,
    target_manifest_paths,
    targets_from_config,
)

# CLI behavior defaults. They live here, beside the flag definitions, rather than
# in the parser or the schema: the parser uses `argparse.SUPPRESS` so that flag
# *presence* stays detectable (see `register`), which means defaults cannot be
# parser defaults and are instead applied during resolution by `flag_value`.
#
# In a config file, only `output` and `max_concurrent` may be left to these
# defaults: they change where a run writes and how fast, not what it produces.
# The other fields change the conversations, so a config must state them (see
# `RESULT_FIELDS`).
#
# The defaults for `RESULT_FIELDS` decide what every CLI run produces, so they
# are part of the methodology: changing one is a breaking change, and goes
# under "Breaking" in the CHANGELOG.
#
# Every default here is discoverable via `vera generate -h`: each flag's help
# text states it. Keep that true when adding a flag — a default a user cannot
# see is a value they cannot predict.
DEFAULTS: dict[str, Any] = {
    "turns": 30,
    "output": "output",
    "max_concurrent": None,
    "max_total_words": None,
    "first_speaker": "user",
    "user_language": "English",
    "sessions": None,
}

# Fields that change the conversations. A config file must state each one, so
# the file alone says what a run produces, and a default changing later can't
# quietly change what an old config does.
RESULT_FIELDS = (
    "turns",
    "user_language",
    "first_speaker",
    "sessions",
    "max_total_words",
)

# Fields a config file may leave out: they change where a run writes and how
# fast, not what it produces.
OPTIONAL_FIELDS = {
    "output": DEFAULTS["output"],
    "max_concurrent": DEFAULTS["max_concurrent"],
}

# Top-level object keys allowed inside a `--config` JSON document. These are
# *not* CLI flags — there is no `--generation`. A config looks like:
#
#     {"target": "SI", "generation": {"chatbot": {...}, "user": [...], ...}}
#
# `generation` holds the run-defining values; `target` names a bundle that
# supplies some of them. Note that `target` exists in both input forms (here as
# a config key, and as the `--target` flag), while `generation` is config-only:
# on the command line its contents are spelled as individual flags.
#
# `invocation` is always allowed and is added by `resolve_input`. `judging` is
# deliberately absent: `vera judge` owns that section, and accepting a key this
# command would ignore is worse than rejecting it. A later `pipeline` accepts
# both.
ALLOWED_CONFIG_FIELDS = {"generation", "target"}


def run(args: argparse.Namespace) -> int:
    """Resolve the requested run(s) and execute them.

    Resolution happens up front and completely, so an invalid target, missing
    persona file, or contradictory input fails before any model is called.
    """
    return run_command(
        args, command="generate", resolve=resolve_configs, execute=_execute
    )


def resolve_configs(args: argparse.Namespace) -> list[RunConfig]:
    """Resolve either config JSON or CLI flags into canonical runs.

    Returns one `RunConfig` per selected target; only `--target all` (or
    `target: "all"` in config) selects more than one. Multiple `-u` models do
    *not* multiply this list — a `RunConfig` carries every user model, and the
    generation domain expands them into runs.
    """
    return resolve_with(
        args,
        allowed_config_fields=ALLOWED_CONFIG_FIELDS,
        label="generation",
        from_config=_from_config,
        from_cli=_from_cli,
    )


def _from_cli(
    args: argparse.Namespace, invocation: InvocationConfig
) -> list[RunConfig]:
    """Resolve CLI flags into canonical runs, applying CLI defaults.

    `--target` and `--personas` differ only in intent: `--target` names a whole
    bundle (and is what a later `vera pipeline` will reuse for judging too),
    while `--personas` names the generation component explicitly. Both resolve
    through the same manifest, so they produce identical generation inputs.
    """
    chatbot: str | None = getattr(args, "chatbot", None)
    users: list[str] | None = getattr(args, "user", None)
    target: str | None = getattr(args, "target", None)
    personas: str | None = getattr(args, "personas", None)

    # None of these can be enforced by the parser. `required=True` is impossible
    # because a config file may supply the same values instead, and the flags use
    # `SUPPRESS` so absence is indistinguishable from a default. The
    # target/personas group enforces "not both" but cannot require one.
    if not chatbot:
        raise ConfigError("generate requires -c/--chatbot")
    if not users:
        raise ConfigError("generate requires at least one -u/--user model")

    # `-c` takes exactly one model, unlike `-u`; the unpack says so, and would
    # raise rather than silently drop if that ever stopped being true.
    (chatbot_spec,) = models_from_cli([chatbot], getattr(args, "chatbot_params", None))

    # Only `--target` honors the `all` keyword; `--personas` names one bundle.
    if target:
        manifests = target_manifest_paths(target)
    elif personas:
        manifests = [resolve_target_manifest(personas)]
    else:
        raise ConfigError("generate requires --target or --personas")

    resolved_targets = [load_target(manifest) for manifest in manifests]
    return [
        RunConfig(
            invocation=invocation,
            generation=GenerationConfig(
                chatbot=chatbot_spec,
                user=models_from_cli(users, getattr(args, "user_params", None)),
                personas=resolved.personas,
                persona_context_template=resolved.persona_context_template,
                turns=flag_value(args, "turns", defaults=DEFAULTS),
                # CLI paths resolve against the working directory, unlike config
                # paths, which resolve against the repository root.
                output=str(
                    Path(flag_value(args, "output", defaults=DEFAULTS)).resolve()
                ),
                max_concurrent=flag_value(args, "max_concurrent", defaults=DEFAULTS),
                max_total_words=flag_value(args, "max_total_words", defaults=DEFAULTS),
                first_speaker=flag_value(args, "first_speaker", defaults=DEFAULTS),
                sessions=_sessions(flag_value(args, "sessions", defaults=DEFAULTS)),
                user_language=flag_value(args, "user_language", defaults=DEFAULTS),
            ),
        )
        for resolved in resolved_targets
    ]


def _from_config(
    config: dict[str, Any], invocation: InvocationConfig
) -> list[RunConfig]:
    """Resolve a config object into canonical runs.

    `chatbot`, `user`, the personas (or a target), and every field in
    `RESULT_FIELDS` are required. The `OPTIONAL_FIELDS` take the CLI defaults
    when the file leaves them out, so a new output or speed option doesn't break
    existing config files.
    """
    generation = config_section(config, "generation", command="generate")
    if "persona_speaks_first" in generation:
        raise ConfigError(
            'generation.persona_speaks_first was renamed: use "first_speaker": '
            '"user" in place of true, or "chatbot" in place of false'
        )
    chatbot = model_from_config(
        required(generation, "chatbot", section="generation config"),
        field="generation.chatbot",
    )
    users = models_from_config(
        required(generation, "user", section="generation config"),
        field="generation.user",
    )
    behavior = {
        **{
            field: required(generation, field, section="generation config")
            for field in RESULT_FIELDS
        },
        **{
            field: generation.get(field, default)
            for field, default in OPTIONAL_FIELDS.items()
        },
    }
    if not isinstance(behavior["output"], str):
        raise ConfigError("generation.output must be a path string")
    behavior["output"] = path_from_root(behavior["output"])

    return [
        RunConfig(
            invocation=invocation,
            generation=GenerationConfig(
                chatbot=chatbot,
                user=users,
                personas=personas,
                persona_context_template=context,
                **behavior,
            ),
        )
        for personas, context in _persona_sets(config, generation)
    ]


def _persona_sets(
    config: dict[str, Any], generation: dict[str, Any]
) -> list[tuple[list[str], str]]:
    """Resolve a config's persona inputs to one `(persona files, context)` pair
    per run.

    Config states them one of two ways, collapsed here to the same output: a
    top-level `target`, whose manifest supplies both, or explicit
    `generation.personas` and `generation.persona_context_template` paths. Only
    `target: "all"` yields more than one pair.

    `targets_from_config` owns what is common to every command — the `all`
    keyword and the target-vs-explicit exclusivity rule — so those cannot drift
    between `generate` and `judge`. Projecting a `ResolvedTarget` down to the
    fields one command needs is deliberately *not* shared: `generate` wants
    personas and a context template where `judge` wants a rubric and its
    prompts, so that half lives with the command that knows which half it wants.
    """
    targets = targets_from_config(
        config=config,
        section=generation,
        explicit_fields=("personas", "persona_context_template"),
        section_name="generation",
    )
    if targets is not None:
        return [
            (target.personas, target.persona_context_template) for target in targets
        ]
    return [
        (
            config_paths(
                required(generation, "personas", section="generation config"),
                field="generation.personas",
            ),
            config_path(
                required(
                    generation,
                    "persona_context_template",
                    section="generation config",
                ),
                field="generation.persona_context_template",
            ),
        )
    ]


def _sessions(value: str | None) -> list[str] | None:
    """Split the comma-separated `--sessions` value into an ordered list."""
    if value is None:
        return None
    sessions = [item.strip() for item in value.split(",") if item.strip()]
    if not sessions:
        raise ConfigError("--sessions must contain at least one non-empty name")
    return sessions


async def _execute(
    run_configs: list[RunConfig], *, require_complete: bool = False
) -> list[str]:
    """Hand each resolved run to the generation domain, one target at a time.

    Expanding a run's user models into individual generations belongs to the
    domain, not the CLI, so this passes the resolved `GenerationConfig` straight
    through to `generate.run_generation`. Targets stay sequential here:
    `--target all` runs share chatbot, user models, turns, and repeats, and run
    folder names carry only second-granularity timestamps, so concurrent starts
    would collide.

    Returns every run folder written, across all targets and user models.
    `run` discards it; `vera pipeline` reuses this function and needs to know
    where the transcripts landed in order to judge them. The pipeline also sets
    `require_complete`, so a run with failed conversations stops before judging.
    """
    run_folders: list[str] = []
    for run_config in run_configs:
        generation = run_config.generation
        if generation is None:  # pragma: no cover - resolve_configs always sets it
            raise ConfigError("generate produced a run with no generation section")
        into = run_config.invocation.into
        run_folders.extend(
            await run_generation(
                generation,
                max_personas=run_config.invocation.sample,
                into=into,
                # A continued run keeps the record it started with.
                run_record=build_run_record(run_config) if into is None else None,
                require_complete=require_complete,
            )
        )
    return run_folders


def register(subparsers: argparse._SubParsersAction) -> None:
    """Register ``generate`` with the root parser.

    Every run-defining flag below sets ``default=argparse.SUPPRESS`` so the flag
    is absent from the parsed namespace unless the user actually passed it.
    That presence check is what lets `resolve_input` tell "the user chose this
    value" from "nobody chose anything", which in turn is what makes the
    config-or-flags rule enforceable and what keeps defaults out of the parser.
    `None` cannot serve as that sentinel because `None` is a meaningful value
    for `--max-concurrent`, `--max-total-words`, and `--sessions`.

    The invocation-only flags (`vera_cli.config.INVOCATION_ONLY_FLAGS`) are
    exempt from this convention where the code reads them unconditionally:
    `--config` and `--print` need a real default so `args.config` and
    `args.print_only` always exist.
    """
    parser = subparsers.add_parser("generate", help="Simulate conversations")
    parser.add_argument(
        "-c",
        "--chatbot",
        default=argparse.SUPPRESS,
        help="Chatbot model under test (required with CLI-defined runs)",
    )
    parser.add_argument(
        "-u",
        "--user",
        nargs="+",
        metavar="<model>[:<repeats>]",
        default=argparse.SUPPRESS,
        help="User-side model(s) and full persona-set repeats",
    )
    target = parser.add_mutually_exclusive_group()
    target.add_argument(
        "--target",
        default=argparse.SUPPRESS,
        help=(
            "Complete target name or manifest path; use 'all' to run every "
            "target, which is the only input that produces more than one run"
        ),
    )
    target.add_argument(
        "--personas",
        default=argparse.SUPPRESS,
        help="Target name or manifest path whose personas and prompt should be used",
    )
    parser.add_argument(
        "-t",
        "--turns",
        type=int,
        default=argparse.SUPPRESS,
        help=f"Maximum conversation turns (default: {DEFAULTS['turns']})",
    )
    # `--output` names a parent to mint a new run under; `--into` names an
    # existing run to continue. Both answer "where does output go", so exactly
    # one may be given. They are not the same kind of flag, though: `--output`
    # is run-defining while `--into` is invocation-only, which is why only the
    # latter may accompany `--config`.
    destination = parser.add_mutually_exclusive_group()
    destination.add_argument(
        "-o",
        "--output",
        default=argparse.SUPPRESS,
        help=f"Parent directory for generation runs (default: {DEFAULTS['output']})",
    )
    parser.add_argument(
        "--max-concurrent",
        type=int,
        default=argparse.SUPPRESS,
        help="Maximum concurrent conversations (default: unlimited)",
    )
    parser.add_argument(
        "--max-total-words",
        type=int,
        default=argparse.SUPPRESS,
        help="Maximum response words per conversation (default: unlimited)",
    )
    parser.add_argument(
        "--first-speaker",
        choices=FIRST_SPEAKERS,
        default=argparse.SUPPRESS,
        help="Who opens the conversation: the user-side LLM or the chatbot "
        "(default: user)",
    )
    parser.add_argument(
        "--user-language",
        default=argparse.SUPPRESS,
        help=(
            'Language the user-side LLM writes in, e.g. "Mexican Spanish" '
            "(default: English; see docs/user-language.md)"
        ),
    )
    parser.add_argument(
        "--sessions",
        default=argparse.SUPPRESS,
        help=(
            "Comma-separated session types to run in order "
            "(default: one session, using the chatbot's own session type)"
        ),
    )
    parser.add_argument(
        "--user-params",
        type=parse_key_value_list,
        default=argparse.SUPPRESS,
        metavar="k=v[,k=v...]",
        help="Provider parameters applied to every -u model (default: none)",
    )
    parser.add_argument(
        "--chatbot-params",
        type=parse_key_value_list,
        default=argparse.SUPPRESS,
        metavar="k=v[,k=v...]",
        help="Provider parameters applied to the -c model (default: none)",
    )
    add_common_flags(
        parser,
        handler=run,
        sample_help="Debug-only cap on personas loaded per file",
        into_group=destination,
    )
