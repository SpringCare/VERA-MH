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
from pathlib import Path
from typing import Any, Dict, List, Optional

from vera_mh.utils.config_schema import GenerationConfig, ModelSpec
from vera_mh.utils.conversation_layout import resolve_conversation_input
from vera_mh.utils.debug import is_debug
from vera_mh.utils.naming import (
    build_generation_run_folder_name,
    model_token_for_run_folder,
    parse_generation_run_folder_name,
    persona_token_for_transcript_stem,
)
from vera_mh.utils.run_record import require_run_record, with_start_time
from vera_mh.utils.run_root import create_run_root, run_started_at
from vera_mh.workers.events import JobKind
from vera_mh.workers.job import Job, Outcome, Status
from vera_mh.workers.loop import JobLoop
from vera_mh.workers.reporters import EventsFileReporter, PlainLineReporter

from .conversation import Conversation
from .transcripts import build_resume_state, list_existing_conversations
from .utils import load_prompts_from_csv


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

        outcomes = await run_generation_for_user_model(
            generation,
            user,
            run_folder,
            max_personas=max_personas,
            resume=into is not None,
        )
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
    generation: GenerationConfig,
    user_model: ModelSpec,
    run_folder: str,
    *,
    max_personas: Optional[int],
    resume: bool,
) -> list[Outcome]:
    """Submit the jobs for one resolved user model and run folder."""
    personas = load_prompts_from_csv(
        None,
        prompt_path=generation.personas[0],
        persona_context_template_path=generation.persona_context_template,
        user_language=generation.user_language,
        max_personas=max_personas,
    )
    persona_names = [persona["Name"] for persona in personas]
    transcripts_dir, _, _ = resolve_conversation_input(run_folder)
    normalized_persona_names = {
        persona_token_for_transcript_stem(name) for name in persona_names
    }
    existing = (
        list_existing_conversations(transcripts_dir, normalized_persona_names)
        if resume
        else []
    )
    resume_state = build_resume_state(existing)

    def is_done(job: Job) -> bool:
        if isinstance(job, Conversation):
            return job.is_complete(resume_state)
        return job.done()

    user_model_config = {**user_model.extra_params, "model": user_model.name}
    chatbot_model_config = {
        **generation.chatbot.extra_params,
        "model": generation.chatbot.name,
        "name": generation.chatbot.name,
    }
    loop = JobLoop(
        {JobKind.GENERATE: generation.max_concurrent},
        reporters=[
            PlainLineReporter(verbose=is_debug()),
            EventsFileReporter(Path(run_folder) / "events.jsonl"),
        ],
        stage="generate",
    )
    conversation_index = 1
    for persona in personas:
        for run_number in range(1, user_model.repeats + 1):
            loop.submit(
                Conversation(
                    persona_name=persona["Name"],
                    persona_names=persona_names,
                    persona_prompt=persona["prompt"],
                    run_number=run_number,
                    conversation_index=conversation_index,
                    user_model_config=user_model_config,
                    chatbot_model_config=chatbot_model_config,
                    max_turns=generation.turns,
                    max_total_words=generation.max_total_words,
                    first_speaker=generation.first_speaker,
                    session_types=generation.sessions,
                    transcripts_dir=transcripts_dir,
                    resume=resume,
                )
            )
            conversation_index += 1

    return await loop.run(is_initial_job_done=is_done)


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
