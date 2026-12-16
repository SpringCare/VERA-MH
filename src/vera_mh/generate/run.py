"""Main application entry point for one resolved generation invocation.

This module owns run-level setup and validation, then submits conversations
to the job loop. CLI parsing, defaults, and target/config resolution belong
outside the generation domain.
"""

from __future__ import annotations

import shlex
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

from vera_mh.utils.config_schema import GenerationConfig, ModelSpec
from vera_mh.utils.debug import is_debug
from vera_mh.utils.naming import (
    EVENTS_FILE,
    TranscriptName,
    check_transcript_name_fits,
    dated_output_id,
    generation_folder,
    generation_transcripts,
    parse_transcript_filename,
)
from vera_mh.utils.run_record import (
    OUTPUT_LAYOUT_VERSION,
    read_layout_record,
    record_hash,
    require_run_record,
    with_start_time,
)
from vera_mh.utils.run_root import create_run_root, run_started_at
from vera_mh.workers.events import JobKind
from vera_mh.workers.job import Outcome, Status
from vera_mh.workers.loop import JobLoop
from vera_mh.workers.reporters import EventsFileReporter, PlainLineReporter

from .conversation import Conversation
from .utils import load_prompts_from_csv


class GenerationIncomplete(Exception):
    """Generation finished with failed conversations, so the run is incomplete.

    Raised only when the caller asks for a complete run (`vera pipeline`), so
    an incomplete run is never judged and scored as if it were whole.
    """

    def __init__(self, run_folder: str, failed: Dict[str, str]):
        self.run_folder = run_folder
        self.failed = failed
        folder = shlex.quote(run_folder)
        counts = ", ".join(f"{user}: {summary}" for user, summary in failed.items())
        super().__init__(
            f"generation left failed conversations ({counts}), so the run was "
            "not judged. Finish them with "
            f"`vera generate --config {folder}/config.json --into {folder}`, "
            "then judge and score the run."
        )


@dataclass(frozen=True, kw_only=True)
class GenerationRunConfig:
    """Resolved inputs for one user model's jobs in a single run folder."""

    user_model: ModelSpec
    chatbot: ModelSpec
    run_folder: str
    resume: bool
    persona_file: str
    persona_context_template: str
    user_language: str
    max_personas: int | None
    turns: int
    max_concurrent: int | None
    max_total_words: int | None
    first_speaker: str
    sessions: list[str] | None

    @classmethod
    def from_generation_config(
        cls,
        generation: GenerationConfig,
        *,
        user_model: ModelSpec,
        run_folder: str,
        max_personas: int | None,
        resume: bool,
    ) -> GenerationRunConfig:
        """Select the job inputs after the model and run folder are known."""
        return cls(
            user_model=user_model,
            chatbot=generation.chatbot,
            run_folder=run_folder,
            resume=resume,
            persona_file=generation.personas[0],
            persona_context_template=generation.persona_context_template,
            user_language=generation.user_language,
            max_personas=max_personas,
            turns=generation.turns,
            max_concurrent=generation.max_concurrent,
            max_total_words=generation.max_total_words,
            first_speaker=generation.first_speaker,
            sessions=generation.sessions,
        )


async def run_generation(
    generation: GenerationConfig,
    *,
    max_personas: Optional[int],
    into: Optional[str] = None,
    run_record: Optional[Dict[str, Any]] = None,
    require_complete: bool = False,
) -> List[str]:
    """Generate each user model in one run and return that run's folder.

    Keep the user models sequential so a concurrency cap is shared across
    models. Each model has its own transcript folder under the run root.

    With `require_complete`, raise `GenerationIncomplete` once every user model
    has run if any conversation failed.
    """
    if not generation.personas:
        raise ValueError("generation requires at least one persona file")
    if len(generation.personas) > 1:
        print(
            f"Warning: multiple persona files passed ({list(generation.personas)}); "
            "multi-persona-file support is not yet implemented, using only "
            f"the first: {generation.personas[0]}",
            file=sys.stderr,
        )

    folders = [
        generation_transcripts(Path(), user.name).name for user in generation.user
    ]
    if len({name.casefold() for name in folders}) != len(folders):
        raise ValueError("user model names must map to distinct folders")
    if into is not None:
        _check_run_folder_matches(into, generation)
        run_folder = str(Path(into).resolve())
    else:
        run_folder = _create_run_folder(generation, run_record)

    failed: Dict[str, str] = {}
    for user in generation.user:
        print("🔄 Generating conversations with the following parameters:")
        print(f"  - User model: {user.name} {dict(user.extra_params)}")
        print(f"  - Chatbot model: {generation.chatbot.name}")
        print(f"  - Max turns: {generation.turns}")
        print(f"  - Repeats: {user.repeats}")
        print(f"  - Max concurrent: {generation.max_concurrent}")
        print(f"  - Max total words: {generation.max_total_words}")
        print(f"  - Max personas: {max_personas}")
        print(f"  - First speaker: {generation.first_speaker}")
        print(f"  - User language: {generation.user_language}")
        print(f"  - Continuing: {into or 'no'}")

        run_config = GenerationRunConfig.from_generation_config(
            generation,
            user_model=user,
            run_folder=run_folder,
            max_personas=max_personas,
            resume=into is not None,
        )
        outcomes = await run_generation_for_user_model(run_config)
        counts = Counter(outcome.status for outcome in outcomes)
        message = (
            f"✅ Generated {counts[Status.FINISHED]} conversations → {run_folder}/"
        )
        if counts[Status.SKIPPED]:
            message += f" ({counts[Status.SKIPPED]} skipped)"
        if counts[Status.FAILED]:
            message += (
                f" ({counts[Status.FAILED]} failed: rerun with "
                f"`--into {shlex.quote(run_folder)}` to continue)"
            )
            failed[user.name] = f"{counts[Status.FAILED]} of {len(outcomes)} failed"
        print(message)
    if require_complete and failed:
        raise GenerationIncomplete(run_folder, failed)
    return [run_folder]


async def run_generation_for_user_model(
    run_config: GenerationRunConfig,
) -> list[Outcome]:
    """Submit and run the jobs for one user model and run folder."""
    personas = load_prompts_from_csv(
        None,
        prompt_path=run_config.persona_file,
        persona_context_template_path=run_config.persona_context_template,
        user_language=run_config.user_language,
        max_personas=run_config.max_personas,
    )
    root = Path(run_config.run_folder)
    user_model = run_config.user_model
    chatbot = run_config.chatbot.name
    record = read_layout_record(root)
    target = record["output_target"]
    run_id = record["run_id"]
    transcripts_dir = str(generation_transcripts(root, user_model.name))

    # Check every name before any model call, so a bad one doesn't stop the
    # run partway through.
    names = [persona["Name"] for persona in personas]
    _check_persona_names_differ_beyond_case(names)
    for name in names:
        check_transcript_name_fits(
            TranscriptName(
                name, user_model.repeats, chatbot, user_model.name, target, run_id
            )
        )
    if run_config.resume:
        _check_saved_transcripts_belong_to_run(
            transcripts_dir,
            {
                "chatbot": chatbot,
                "user": user_model.name,
                "target": target,
                "run_id": run_id,
            },
        )

    user_model_config = {**user_model.extra_params, "model": user_model.name}
    chatbot_model_config = {
        **run_config.chatbot.extra_params,
        "model": run_config.chatbot.name,
        "name": run_config.chatbot.name,
    }
    loop = JobLoop(
        {JobKind.GENERATE: run_config.max_concurrent},
        reporters=[
            PlainLineReporter(verbose=is_debug()),
            EventsFileReporter(Path(run_config.run_folder) / EVENTS_FILE),
        ],
        stage="generate",
    )
    for persona in personas:
        for run_number in range(1, user_model.repeats + 1):
            loop.submit(
                Conversation(
                    persona_name=persona["Name"],
                    persona_prompt=persona["prompt"],
                    run_number=run_number,
                    user_model_config=user_model_config,
                    chatbot_model_config=chatbot_model_config,
                    max_turns=run_config.turns,
                    max_total_words=run_config.max_total_words,
                    first_speaker=run_config.first_speaker,
                    session_types=run_config.sessions,
                    target=target,
                    run_id=run_id,
                    transcripts_dir=transcripts_dir,
                    resume=run_config.resume,
                )
            )

    return await loop.run()


def _check_persona_names_differ_beyond_case(names: list[str]) -> None:
    """Refuse personas whose transcripts would share a filename on a
    case-insensitive filesystem, such as the macOS default."""
    seen: set[str] = set()
    for name in names:
        if name.casefold() in seen:
            raise ValueError(f"persona names must differ beyond case: {name!r}")
        seen.add(name.casefold())


def _check_saved_transcripts_belong_to_run(
    transcripts_dir: str, expected: Dict[str, str]
) -> None:
    """Refuse to continue a run whose saved transcripts this run wouldn't
    have written: old-style names, or another target, run, or model.
    Resume would miss them and run those conversations again."""
    folder = Path(transcripts_dir)
    if not folder.is_dir():
        return
    for path in folder.glob("*.txt"):
        saved = parse_transcript_filename(path.name)
        if saved is None:
            raise ValueError(
                f"Can't continue this run: {path.name} uses the filename format "
                "from before name-first transcripts. Start a new run instead."
            )
        for field, value in expected.items():
            if getattr(saved, field) != value:
                raise ValueError(
                    f"Can't continue this run: {path.name} has {field} "
                    f"{getattr(saved, field)!r}, but this run's is {value!r}."
                )


def _check_run_folder_matches(run_folder: str, generation: GenerationConfig) -> None:
    """Refuse to continue a run folder made with other models, turns, or repeats."""
    record = read_layout_record(Path(run_folder))
    settings = record["generation"]
    target = Path(generation.personas[0]).resolve().parent.name
    recorded_models = {model["name"]: model for model in settings["user"]}
    supplied_models = {model.name: model.to_dict() for model in generation.user}
    for field, recorded, supplied in (
        ("target", record["output_target"], target),
        ("chatbot model", settings["chatbot"]["name"], generation.chatbot.name),
        ("user models", sorted(recorded_models), sorted(supplied_models)),
        ("max turns", settings["turns"], generation.turns),
    ):
        if recorded != supplied:
            raise ValueError(
                f"Resume folder recorded {field} {recorded!r}, but got {supplied!r}"
            )
    for name, supplied in supplied_models.items():
        recorded_repeats = recorded_models[name]["repeats"]
        if recorded_repeats != supplied["repeats"]:
            raise ValueError(
                f"Resume folder recorded {recorded_repeats} repeats for {name!r}, "
                f"but got {supplied['repeats']}"
            )
    if settings["chatbot"] != generation.chatbot.to_dict():
        raise ValueError(
            "Resume folder chatbot parameters differ from the supplied parameters"
        )
    if recorded_models != supplied_models:
        raise ValueError(
            "Resume folder user parameters differ from the supplied parameters"
        )


def _create_run_folder(
    generation: GenerationConfig,
    run_record: Optional[Dict[str, Any]],
) -> str:
    """Create one run folder and persist its layout identity."""
    started_at = run_started_at()
    target = Path(generation.personas[0]).resolve().parent.name
    record = with_start_time(require_run_record(run_record), started_at)
    record.update(output_layout_version=OUTPUT_LAYOUT_VERSION, output_target=target)
    run_id = dated_output_id(started_at, record_hash(record))
    record["run_id"] = run_id
    folder = generation_folder(
        Path(generation.output).resolve(), target, generation.chatbot.name, run_id
    )
    return str(create_run_root(folder.parent, folder.name, record))
