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

from vera_mh.run import run_stages
from vera_mh.utils.config_schema import GenerationConfig, ModelSpec
from vera_mh.utils.naming import (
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
from vera_mh.workers.job import Job, Outcome, Status

from .conversation import Conversation
from .utils import load_prompts_from_csv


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


@dataclass(kw_only=True)
class GenerationStage:
    """One user model's conversations, as a stage that `run_stages` runs.

    Each conversation saves its own transcripts, so generation has no step to
    run once every job has ended.
    """

    max_concurrent: int | None  # conversations running at once; None: no limit
    folder: str  # the run folder, which holds this run's events.jsonl
    conversations: list[Conversation]
    kind: JobKind = JobKind.GENERATE
    cap_per_group: bool = False  # generation has one cap for all its jobs

    def jobs(self) -> list[Job]:
        """One job per persona and repeat."""
        return list(self.conversations)

    def finish(self, outcomes: list[Outcome]) -> None:
        """Nothing to do: transcripts are already saved by their jobs."""


class GenerationFailed(RuntimeError):
    """No conversation was generated: every conversation job failed."""


async def run_generation(
    generation: GenerationConfig,
    *,
    max_personas: Optional[int],
    into: Optional[str] = None,
    run_record: Optional[Dict[str, Any]] = None,
) -> List[str]:
    """Generate each user model in one run and return that run's folder.

    Keep the user models sequential so a concurrency cap is shared across
    models. Each model has its own transcript folder under the run root.

    Raises:
        GenerationFailed: If every conversation of every user model failed.
    """
    run_folder = start_generation_run(
        generation, max_personas=max_personas, into=into, run_record=run_record
    )
    all_outcomes: list[Outcome] = []
    for user in generation.user:
        stage = build_generation_stage(
            generation,
            user=user,
            run_folder=run_folder,
            max_personas=max_personas,
            into=into,
        )
        outcomes = await run_stages([stage])
        print_generation_summary(outcomes, run_folder)
        all_outcomes += outcomes
    check_some_conversation_generated(all_outcomes, run_folder)
    return [run_folder]


def prepare_generation(
    generation: GenerationConfig,
    *,
    max_personas: Optional[int],
    into: Optional[str] = None,
    run_record: Optional[Dict[str, Any]] = None,
) -> GenerationStage:
    """Start a run (or continue `into`) and return all its conversations as
    one stage.

    For a pipeline that runs generation and judging on one loop: every user
    model's conversations share the run's one generation cap, instead of
    running one model after another as `run_generation` does.
    """
    run_folder = start_generation_run(
        generation, max_personas=max_personas, into=into, run_record=run_record
    )
    stages = [
        build_generation_stage(
            generation,
            user=user,
            run_folder=run_folder,
            max_personas=max_personas,
            into=into,
        )
        for user in generation.user
    ]
    return GenerationStage(
        max_concurrent=generation.max_concurrent,
        folder=run_folder,
        conversations=[job for stage in stages for job in stage.conversations],
    )


def start_generation_run(
    generation: GenerationConfig,
    *,
    max_personas: Optional[int],
    into: Optional[str],
    run_record: Optional[Dict[str, Any]],
) -> str:
    """Check the inputs and return the run folder: a new one, or `into`."""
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
        return str(Path(into).resolve())
    return _create_run_folder(generation, run_record)


def build_generation_stage(
    generation: GenerationConfig,
    *,
    user: ModelSpec,
    run_folder: str,
    max_personas: Optional[int],
    into: Optional[str],
) -> GenerationStage:
    """Print one user model's settings and build its conversation jobs."""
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
    return _stage_for_user_model(run_config)


def print_generation_summary(outcomes: list[Outcome], run_folder: str) -> None:
    """Say how many conversations were generated, skipped, or failed."""
    counts = Counter(
        outcome.status for outcome in outcomes if outcome.job.kind == JobKind.GENERATE
    )
    message = f"✅ Generated {counts[Status.FINISHED]} conversations → {run_folder}/"
    if counts[Status.SKIPPED]:
        message += f" ({counts[Status.SKIPPED]} skipped)"
    if counts[Status.FAILED]:
        message += (
            f" ({counts[Status.FAILED]} failed: rerun with "
            f"`--into {shlex.quote(run_folder)}` to continue)"
        )
    print(message)


def check_some_conversation_generated(outcomes: list[Outcome], run_folder: str) -> None:
    """Raise GenerationFailed when every conversation job failed.

    A run where some conversations failed carries on: judging and scoring use
    what exists, and scoring lists the user models with nothing to score. A
    resumed run whose conversations were all saved already counts as a
    success: its jobs were skipped, not failed.
    """
    generation_outcomes = [
        outcome for outcome in outcomes if outcome.job.kind == JobKind.GENERATE
    ]
    if not generation_outcomes:
        return  # no jobs at all, so nothing failed
    if any(outcome.status is not Status.FAILED for outcome in generation_outcomes):
        return
    raise GenerationFailed(
        f"no conversation was generated: all {len(generation_outcomes)} failed. "
        f"See the logs and events.jsonl in {run_folder}/"
    )


async def run_generation_for_user_model(
    run_config: GenerationRunConfig,
) -> list[Outcome]:
    """Submit and run the jobs for one user model and run folder."""
    # run_stages owns the job loop: it runs the jobs under the stage's cap and
    # writes events.jsonl in the run folder.
    return await run_stages([_stage_for_user_model(run_config)])


def _stage_for_user_model(run_config: GenerationRunConfig) -> GenerationStage:
    """Load the personas, check their transcript names, and build one
    `Conversation` job per persona and repeat for one user model."""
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
    conversations = []
    for persona in personas:
        for run_number in range(1, user_model.repeats + 1):
            conversations.append(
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

    return GenerationStage(
        max_concurrent=run_config.max_concurrent,
        folder=run_config.run_folder,
        conversations=conversations,
    )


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
