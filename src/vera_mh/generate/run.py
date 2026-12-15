"""Main application entry point for one resolved generation invocation.

This module owns run-level setup and validation, then submits conversations
to the job loop. CLI parsing, defaults, and target/config resolution belong
outside the generation domain.
"""

from __future__ import annotations

import copy
import os
import shlex
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

from vera_mh.utils.config_schema import GenerationConfig, ModelSpec
from vera_mh.utils.conversation_layout import resolve_conversation_input
from vera_mh.utils.debug import is_debug
from vera_mh.utils.naming import (
    TranscriptName,
    build_generation_run_folder_name,
    check_transcript_name_fits,
    model_token_for_run_folder,
    parse_generation_run_folder_name,
    parse_transcript_filename,
    transcript_run_id,
)
from vera_mh.utils.run_record import require_run_record, with_start_time
from vera_mh.utils.run_root import create_run_root, run_started_at
from vera_mh.workers.events import JobKind
from vera_mh.workers.job import Outcome, Status
from vera_mh.workers.loop import JobLoop
from vera_mh.workers.reporters import EventsFileReporter, PlainLineReporter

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


async def run_generation(
    generation: GenerationConfig,
    *,
    max_personas: Optional[int],
    into: Optional[str] = None,
    run_record: Optional[Dict[str, Any]] = None,
) -> List[str]:
    """Generate conversations for each user-side model in turn.

    Returns the run folder each user model wrote to, in the order the models
    were given; `vera pipeline` judges them next.

    Sequential on purpose: `max_concurrent` caps the conversations *within* one
    user model's run, so running models concurrently would multiply that cap
    against the same provider.

    `into` names an existing run folder to continue; without it, a new run
    folder is created under `generation.output`. `run_record` describes the
    whole request; each new run folder gets a copy naming only its own user
    model, written as its `config.json` (see `utils/run_record.py`), so
    rerunning one folder's `config.json` repeats that folder and not its
    siblings. A continued run already has one.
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

    run_folders: List[str] = []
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

        if into is not None:
            _check_run_folder_matches(into, generation, user)
            run_folder = into
        else:
            run_folder = _create_run_folder(
                generation, user, _record_for_user(run_record, user)
            )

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
        print(message)
        run_folders.append(run_folder)
    return run_folders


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
    transcripts_dir, _, _ = resolve_conversation_input(run_config.run_folder)
    user_model = run_config.user_model
    chatbot = run_config.chatbot.name
    # Persona files live in their target's folder, such as data/SI/personas.tsv.
    target = Path(run_config.persona_file).resolve().parent.name
    run_id = transcript_run_id(
        os.path.basename(os.path.normpath(run_config.run_folder))
    )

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
            EventsFileReporter(Path(run_config.run_folder) / "events.jsonl"),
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


def _check_run_folder_matches(
    run_folder: str, generation: GenerationConfig, user: ModelSpec
) -> None:
    """Refuse to continue a run folder made with other models, turns, or repeats."""
    if not os.path.isdir(run_folder):
        raise ValueError(
            "Resume mode requires --output to point to an existing run folder."
        )
    run_meta = parse_generation_run_folder_name(
        os.path.basename(os.path.normpath(run_folder))
    )
    expected_persona = model_token_for_run_folder(user.name)
    expected_agent = model_token_for_run_folder(generation.chatbot.name)

    if run_meta["persona"] != expected_persona:
        raise ValueError(
            "Resume folder persona model does not match current --user-agent. "
            f"Expected p_{expected_persona}, got p_{run_meta['persona']}."
        )
    if run_meta["agent"] != expected_agent:
        raise ValueError(
            "Resume folder provider model does not match current --provider-agent. "
            f"Expected a_{expected_agent}, got a_{run_meta['agent']}."
        )
    if run_meta["turns"] != generation.turns:
        raise ValueError(
            "Resume folder max turns does not match current --turns. "
            f"Expected t{generation.turns}, got t{run_meta['turns']}."
        )
    if run_meta["runs"] != user.repeats:
        raise ValueError(
            "Resume folder runs-per-prompt does not match current --runs. "
            f"Expected r{user.repeats}, got r{run_meta['runs']}."
        )


def _create_run_folder(
    generation: GenerationConfig,
    user: ModelSpec,
    run_record: Optional[Dict[str, Any]],
) -> str:
    """Create a new run folder for one user model, with its `config.json`."""
    started_at = run_started_at()
    name = build_generation_run_folder_name(
        user.name,
        generation.chatbot.name,
        generation.turns,
        user.repeats,
        started_at.strftime("%Y%m%d_%H%M%S"),
    )
    record = with_start_time(require_run_record(run_record), started_at)
    return str(create_run_root(generation.output, name, record))


def _record_for_user(
    run_record: Optional[Dict[str, Any]], user: ModelSpec
) -> Optional[Dict[str, Any]]:
    """The run record for the folder generated by one user model."""
    if run_record is None:
        return None
    record = copy.deepcopy(run_record)
    record["generation"]["user"] = [user.to_dict()]
    return record
