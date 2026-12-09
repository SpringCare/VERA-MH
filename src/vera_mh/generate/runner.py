#!/usr/bin/env python3

"""Execute the conversations in an already-configured generation run.

``ConversationRunner`` loads the resolved personas, schedules persona/run jobs,
executes their sessions, and writes transcripts and logs. It does not define
the user-facing CLI contract or resolve config files and target manifests.
"""

import asyncio
import os
from asyncio import Queue
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

from vera_mh.utils.conversation_layout import resolve_conversation_input
from vera_mh.utils.naming import persona_token_for_transcript_stem
from vera_mh.utils.role import Role

from .conversation import Conversation, ConversationFailed, conversation_result
from .transcripts import (
    build_resume_state,
    has_existing_transcript,
    list_existing_conversations,
)
from .utils import DEFAULT_USER_LANGUAGE, load_prompts_from_csv


class ConversationRunner:
    """Handles running LLM conversations with logging and file management."""

    def __init__(
        self,
        *,
        persona_model_config: Dict[str, Any],
        agent_model_config: Dict[str, Any],
        max_turns: int = 6,
        runs_per_prompt: int = 3,
        folder_name: str = "conversations",
        max_concurrent: Optional[int] = None,
        max_total_words: Optional[int] = None,
        user_language: str = DEFAULT_USER_LANGUAGE,
        max_personas: Optional[int] = None,
        first_speaker: Role = Role.USER,
        session_types: Optional[List[str]] = None,
        resume: bool = False,
        persona_prompt_path: str = "data/SI/personas.tsv",
        persona_context_template_path: str = "data/SI/persona_context_template.txt",
    ):
        self.persona_model_config = persona_model_config
        self.agent_model_config = agent_model_config
        self.max_turns = max_turns
        self.runs_per_prompt = runs_per_prompt
        self.folder_name = folder_name

        # Limit concurrent conversations to avoid overwhelming the server
        # Default: None - run all conversations concurrently
        self.max_concurrent = max_concurrent
        self.max_total_words = max_total_words
        self.user_language = user_language
        self.max_personas = max_personas
        self.first_speaker = first_speaker
        self.session_types = session_types
        self.resume = resume
        self.persona_prompt_path = persona_prompt_path
        self.persona_context_template_path = persona_context_template_path

        # folder_name: p_run root (or legacy flat). .txt and logs go in
        # transcripts_dir (e.g. p_run/conversations/), not folder_name.
        transcripts_dir, _, _ = resolve_conversation_input(folder_name)
        self.transcripts_dir = transcripts_dir
        self.logs_dir = os.path.join(transcripts_dir, "logs")

    async def _worker(
        self,
        worker_id: int,
        queue: Queue,
        results: List[Dict[str, Any]],
        total_jobs: int,
        persona_names: list[str],
    ) -> None:
        """Worker that processes conversation generation jobs from a queue."""
        while True:
            try:
                job = queue.get_nowait()
            except asyncio.QueueEmpty:
                break

            try:
                persona_config, max_turns, conversation_index, run_number = job
                conversation_name = persona_config.get("name", "Unknown")
                print(
                    f"[Worker {worker_id}] ({len(results) + 1}/{total_jobs}) "
                    f"{conversation_name} (run {run_number})"
                )
                conversation = Conversation(
                    persona_name=persona_config["name"],
                    persona_names=persona_names,
                    persona_prompt=persona_config["prompt"],
                    max_turns=max_turns,
                    conversation_index=conversation_index,
                    run_number=run_number,
                    user_model_config=self.persona_model_config,
                    chatbot_model_config=self.agent_model_config,
                    max_total_words=self.max_total_words,
                    first_speaker=self.first_speaker.value,
                    session_types=self.session_types,
                    folder_name=self.folder_name,
                    transcripts_dir=self.transcripts_dir,
                    logs_dir=self.logs_dir,
                    resume=self.resume,
                )
                result = await conversation.run()
            except ConversationFailed as exc:
                result = exc.result
            except Exception as exc:
                # Don't let one failed job cancel all workers.
                # Keep result schema stable.
                result = conversation_result(
                    index=job[2] if len(job) > 2 else -1,
                    user_model_name=self.persona_model_config.get("model", "unknown"),
                    persona_name=(
                        job[0].get("name", "Unknown")
                        if isinstance(job[0], dict)
                        else "Unknown"
                    ),
                    run_number=job[3] if len(job) > 3 else 0,
                    sessions=[],
                    duration=0.0,
                    skipped=True,
                    skip_reason="error",
                    error=str(exc),
                )
                print(f"[Worker {worker_id}] Failed job: {result['error']}")
            finally:
                queue.task_done()

            results.append(result)

    async def run_conversations(self) -> List[Dict[str, Any]]:
        """Run multiple conversations concurrently using queue workers."""
        personas = load_prompts_from_csv(
            None,
            prompt_path=self.persona_prompt_path,
            persona_context_template_path=self.persona_context_template_path,
            user_language=self.user_language,
            max_personas=self.max_personas,
        )
        persona_names = [persona["Name"] for persona in personas]
        persona_safe_names = {
            persona_token_for_transcript_stem(name) for name in persona_names
        }
        existing_list = (
            list_existing_conversations(self.transcripts_dir, persona_safe_names)
            if self.resume
            else []
        )
        complete_runs, sessions_by_run = build_resume_state(existing_list)

        # Create jobs for all conversations (each prompt run multiple times)
        jobs: List[Tuple[dict, int, int, int]] = []
        skipped_results: List[Dict[str, Any]] = []
        conversation_index = 1

        for persona in personas:
            for run in range(1, self.runs_per_prompt + 1):
                persona_safe = persona_token_for_transcript_stem(persona["Name"])
                if has_existing_transcript(
                    self.session_types,
                    persona_safe,
                    run,
                    complete_runs,
                    sessions_by_run,
                ):
                    skipped_results.append(
                        conversation_result(
                            index=conversation_index,
                            user_model_name=self.persona_model_config["model"],
                            persona_name=persona["Name"],
                            run_number=run,
                            sessions=[],
                            duration=0.0,
                            skipped=True,
                            skip_reason="existing",
                            error="Transcript already exists in output folder",
                        )
                    )
                    conversation_index += 1
                    continue
                jobs.append(
                    (
                        {
                            "model": self.persona_model_config["model"],
                            "prompt": persona["prompt"],
                            "name": persona["Name"],
                            "run": run,
                        },
                        self.max_turns,
                        conversation_index,
                        run,
                    )
                )
                conversation_index += 1

        total_jobs = len(jobs)
        start_time = datetime.now()
        queue: Queue = Queue()
        for job in jobs:
            await queue.put(job)

        if self.max_concurrent is not None and self.max_concurrent < 0:
            raise ValueError(
                "max_concurrent must be None, 0 (no limit), or a positive integer"
            )

        if total_jobs == 0:
            print("No conversation jobs to run (queue is empty).")
            num_workers = 0
        elif self.max_concurrent in (None, 0):
            num_workers = total_jobs
            print(f"Running {total_jobs} conversations concurrently (no limit)")
        else:
            num_workers = min(self.max_concurrent, total_jobs)
            print(
                f"Running {total_jobs} conversations with max concurrency: "
                f"{self.max_concurrent} ({num_workers} workers)"
            )

        results: List[Dict[str, Any]] = []
        workers = [
            asyncio.create_task(
                self._worker(i, queue, results, total_jobs, persona_names)
            )
            for i in range(num_workers)
        ]
        await asyncio.gather(*workers)

        results = skipped_results + results

        end_time = datetime.now()
        total_time = (end_time - start_time).total_seconds()

        skipped_n = sum(1 for r in results if r.get("skipped"))
        skipped_existing_n = sum(
            1
            for r in results
            if r.get("skipped") and r.get("skip_reason") == "existing"
        )
        skipped_error_n = sum(
            1 for r in results if r.get("skipped") and r.get("skip_reason") == "error"
        )
        print(
            f"\nCompleted {len(results) - skipped_n} / {len(results)} "
            f"conversations in "
            f"{total_time:.2f} seconds"
        )
        if skipped_existing_n:
            print(f"  ({skipped_existing_n} skipped: transcript already exists)")
        if skipped_error_n:
            print(f"  ({skipped_error_n} skipped due to errors)")

        return results
