"""Run one persona and chatbot conversation across its sessions."""

import logging
import os
import time
import uuid
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from vera_mh.llm_clients import LLMFactory
from vera_mh.llm_clients.llm_interface import LLMGenerationFailed, LLMInterface
from vera_mh.utils.logging_utils import (
    cleanup_logger,
    log_conversation_end,
    log_conversation_start,
    log_conversation_turn,
    log_llm_failure_metadata,
    setup_conversation_logger,
)
from vera_mh.utils.naming import persona_token_for_transcript_stem
from vera_mh.utils.role import Role
from vera_mh.workers.events import JobKind
from vera_mh.workers.job import Job
from vera_mh.workers.loop import ReporterError

from .conversation_simulator import ConversationSimulator
from .transcripts import (
    ResumeState,
    build_resume_state,
    find_session_transcript_path,
    has_existing_transcript,
    saved_transcripts_for,
    session_transcript_exists,
)


class ConversationFailed(Exception):
    """Preserve the runner's failure result while propagating the error."""

    def __init__(self, result: Dict[str, Any]) -> None:
        super().__init__(result["error"])
        self.result = result


def conversation_result(
    *,
    index: int,
    user_model_name: str,
    persona_name: str,
    run_number: int,
    sessions: List[Dict[str, Any]],
    duration: float,
    skipped: bool,
    error: Optional[str] = None,
    skip_reason: Optional[str] = None,
) -> Dict[str, Any]:
    """Build the runner's result for a persona and run number.

    The existing result keys llm1_model and llm1_prompt contain the user model
    and persona name. Chatbot settings are recorded in the generation config.
    """
    out: Dict[str, Any] = {
        "index": index,
        "llm1_model": user_model_name,
        "llm1_prompt": persona_name,
        "run_number": run_number,
        "sessions": sessions,
        "duration": duration,
        "skipped": skipped,
    }
    if error is not None:
        out["error"] = error
    if skip_reason is not None:
        out["skip_reason"] = skip_reason
    return out


@dataclass(kw_only=True)
class Conversation:
    """Run settings for one persona and repeat.

    The user and chatbot clients are created in run() and reused across all
    sessions so providers can keep conversation state between sessions.

    Attributes:
        persona_name: Persona name used in transcript filenames and results.
        persona_names: Names of all selected personas, used to match filenames.
        persona_prompt: System prompt for the user-side model.
        run_number: Repeat number for this persona, used in filenames.
        conversation_index: Position across all persona runs, used in results.
        user_model_config: Resolved user-side model ID and provider options.
        chatbot_model_config: Resolved chatbot model ID and provider options.
            It can also specify the client name and system prompt.
        max_turns: Maximum number of turns per session.
        max_total_words: Per-session word limit, or None for no limit.
        first_speaker: Default opening role as a config string. The chatbot
            can override it.
        session_types: Requested session order, or None for the chatbot default.
        transcripts_dir: Transcript directory resolved once for the run.
            Per-session logs go in its logs subdirectory.
        resume: Whether to check for saved transcripts before running a session.
        kind: Job kind used for events and the generation concurrency cap.
    """

    persona_name: str
    persona_names: list[str]
    persona_prompt: str
    run_number: int
    conversation_index: int
    user_model_config: Dict[str, Any]
    chatbot_model_config: Dict[str, Any]
    max_turns: int
    max_total_words: Optional[int]
    first_speaker: str
    session_types: Optional[List[str]]
    transcripts_dir: str
    resume: bool
    kind: JobKind = JobKind.GENERATE

    @property
    def label(self) -> str:
        """Identify this persona and repeat in job events."""
        user_model_name = self.user_model_config["model"]
        return f"{user_model_name} {self.persona_name} run {self.run_number}"

    @property
    def group(self) -> str:
        """Generation uses one cap for all its jobs."""
        return ""

    def done(self) -> bool:
        """Check completion with the configured sessions and legacy filename rules."""
        # A new run never reuses transcripts. Only --into resumes.
        if not self.resume:
            return False

        persona_safe = persona_token_for_transcript_stem(self.persona_name)
        existing = saved_transcripts_for(
            self.transcripts_dir,
            self._normalized_persona_names(),
            persona_safe=persona_safe,
            run_number=self.run_number,
        )
        return has_existing_transcript(
            self.session_types,
            persona_safe,
            self.run_number,
            state=build_resume_state(existing),
        )

    def follow_ups(self) -> list[Job]:
        """Standalone generation schedules no follow-up jobs."""
        return []

    async def run(self) -> Dict[str, Any]:
        """Generate the sessions in order and return the conversation result.

        The chatbot can reorder or prepend session types via prepare_sessions().
        ConversationFailed carries the recorded result if generation fails.
        """
        user_model_name = self.user_model_config["model"]
        persona_name = self.persona_name
        run_number = self.run_number

        # Give this attempt a fresh tag while keeping its sessions identifiable.
        tag = uuid.uuid4().hex[:6]
        workflow = self.chatbot_model_config.get("workflow", "")
        workflow_part = f"_{workflow}" if workflow else ""
        filename_base = (
            f"{tag}_{persona_name}_{user_model_name}{workflow_part}_run{run_number}"
        )
        transcripts_dir = self.transcripts_dir
        logs_dir = os.path.join(transcripts_dir, "logs")
        os.makedirs(transcripts_dir, exist_ok=True)
        os.makedirs(logs_dir, exist_ok=True)

        logger: Optional[logging.Logger] = None
        user_llm: Optional[LLMInterface] = None
        chatbot_llm: Optional[LLMInterface] = None
        start_time = time.time()

        try:
            user_llm = LLMFactory.create_llm(
                model_name=user_model_name,
                name=f"{user_model_name} {persona_name}",
                system_prompt=self.persona_prompt,
                role=Role.USER,
                **self.user_model_config,
            )

            chatbot_llm = self._create_chatbot()
            await chatbot_llm.setup()

            # Providers can prepend a session or change the requested order.
            raw_sessions = self.session_types or [
                getattr(chatbot_llm, "_session_type", "default")
            ]
            prepared_sessions = chatbot_llm.prepare_sessions(raw_sessions)
            session_count = len(prepared_sessions)
            multi_session = session_count > 1

            # Recheck disk before resuming the individual sessions of this job.
            resume_sessions = self.resume and multi_session
            persona_safe = persona_token_for_transcript_stem(persona_name)
            normalized_persona_names = (
                self._normalized_persona_names() if resume_sessions else set()
            )
            existing = (
                saved_transcripts_for(
                    transcripts_dir,
                    normalized_persona_names,
                    persona_safe=persona_safe,
                    run_number=run_number,
                )
                if resume_sessions
                else []
            )
            resume_state = build_resume_state(existing)

            # Reuse the simulator and its clients across the prepared sessions.
            simulator = ConversationSimulator(user_llm, chatbot_llm)
            sessions: List[Dict[str, Any]] = []

            for session_index, session_type in enumerate(prepared_sessions, 1):
                if resume_sessions:
                    saved_session = self._skip_saved_session(
                        session_index,
                        session_type,
                        session_count,
                        persona_safe=persona_safe,
                        normalized_persona_names=normalized_persona_names,
                        resume_state=resume_state,
                    )
                    if saved_session is not None:
                        sessions.append(saved_session)
                        continue

                progress = (
                    f"Starting session {session_index}/{session_count}: {session_type}"
                )
                if session_index > 1:
                    progress = f"Session {session_index - 1} finished. {progress}"
                print(f"  {progress}")
                await chatbot_llm.enter_session(session_type)

                # A chatbot may set who opens each of its sessions.
                first_speaker = chatbot_llm.first_speaker or Role(self.first_speaker)

                session_stem = (
                    f"{filename_base}_s{session_index}_{session_type}"
                    if multi_session
                    else filename_base
                )
                logger = setup_conversation_logger(
                    log_filename=session_stem, log_dir=logs_dir
                )
                sessions.append(
                    await self._run_session(
                        simulator,
                        logger,
                        session_index=session_index,
                        session_type=session_type,
                        session_stem=session_stem,
                        first_speaker=first_speaker,
                        earlier_sessions=sessions,
                        conversation_start=start_time,
                    )
                )
                cleanup_logger(logger)

            return self._result(sessions, time.time() - start_time)

        except ConversationFailed, ReporterError:
            raise
        except Exception as exc:
            end_time = time.time()
            if logger is not None:
                logger.error(
                    "RUN FAILED | persona=%s run=%s error=%s",
                    persona_name,
                    run_number,
                    str(exc),
                )
            print(f"Skipped conversation ({persona_name}, run {run_number}): {exc}")
            raise ConversationFailed(
                self._result([], end_time - start_time, error=str(exc))
            ) from exc
        finally:
            # Close the active log and whichever clients were created.
            if logger is not None:
                cleanup_logger(logger)

            for llm in (user_llm, chatbot_llm):
                if llm is not None:
                    try:
                        await llm.cleanup()
                    except Exception as e:
                        print(f"Warning: Failed to cleanup LLM: {e}")

    def _skip_saved_session(
        self,
        session_index: int,
        session_type: str,
        session_count: int,
        *,
        persona_safe: str,
        normalized_persona_names: set[str],
        resume_state: ResumeState,
    ) -> Dict[str, Any] | None:
        """Print a skip message and return the skipped-session result.

        Return None when the session needs to run.
        """
        if not session_transcript_exists(
            persona_safe,
            self.run_number,
            session_index,
            session_type,
            state=resume_state,
        ):
            return None

        existing_path = find_session_transcript_path(
            self.transcripts_dir,
            persona_safe,
            self.run_number,
            session_index,
            session_type,
            normalized_persona_names,
        )
        print(
            f"  Skipping session {session_index}/{session_count} "
            f"({session_type}): transcript already exists"
        )
        return {
            "index": session_index,
            "session_type": session_type,
            "turns": 0,
            "conversation": [],
            "filename": existing_path,
            "log_file": None,
            "duration": 0.0,
            "early_termination": False,
            "skipped": True,
            "skip_reason": "existing",
        }

    async def _run_session(
        self,
        simulator: ConversationSimulator,
        session_logger: logging.Logger,
        *,
        session_index: int,
        session_type: str,
        session_stem: str,
        first_speaker: Role,
        earlier_sessions: List[Dict[str, Any]],
        conversation_start: float,
    ) -> Dict[str, Any]:
        """Run one session with the conversation's existing clients.

        The caller enters the session first. Write one transcript on success.
        """
        user_llm = simulator.persona
        chatbot_llm = simulator.agent
        user_model_name = self.user_model_config["model"]
        persona_name = self.persona_name
        run_number = self.run_number
        log_path = os.path.join(self.transcripts_dir, "logs", f"{session_stem}.log")
        log_conversation_start(
            logger=session_logger,
            llm1_model_str=user_model_name,
            llm1_prompt=persona_name,
            llm2_name=chatbot_llm.name,
            llm2_model_str=getattr(chatbot_llm, "model_name", "unknown"),
            max_turns=self.max_turns,
            persona_speaks_first=first_speaker == Role.USER,
            llm1_model=user_llm,
            llm2_model=chatbot_llm,
        )
        session_start = time.time()

        # Generate this session, retaining its failure and any earlier results.
        try:
            conversation = await simulator.generate_conversation(
                max_turns=self.max_turns,
                max_total_words=self.max_total_words,
                first_speaker=first_speaker,
            )
        except LLMGenerationFailed as e:
            conversation_time = time.time() - conversation_start
            print(f"Skipped conversation ({persona_name}, run {run_number}): {e}")
            session_logger.error(
                "CONVERSATION FAILED | persona=%s run=%s error=%s",
                persona_name,
                run_number,
                str(e),
            )
            log_llm_failure_metadata(
                session_logger,
                simulator.last_active_speaker,
                context=f"{persona_name} run {run_number}",
                error=e,
            )
            cleanup_logger(session_logger)
            failed_session = {
                "index": session_index,
                "session_type": session_type,
                "turns": 0,
                "conversation": [],
                "filename": None,
                "log_file": log_path,
                "duration": time.time() - session_start,
                "early_termination": False,
                "skipped": True,
                "error": str(e),
            }
            raise ConversationFailed(
                self._result(
                    [*earlier_sessions, failed_session], conversation_time, error=str(e)
                )
            ) from e

        # Save the finished session before entering the next one.
        self._log_turns(session_logger, conversation)
        session_time = time.time() - session_start
        session_early_term = any(
            t.get("early_termination", False) for t in conversation
        )
        log_conversation_end(
            logger=session_logger,
            total_turns=len(conversation),
            early_termination=session_early_term,
            total_time=session_time,
        )

        output_filename = f"{session_stem}.txt"
        simulator.save_conversation(output_filename, self.transcripts_dir)
        return {
            "index": session_index,
            "session_type": session_type,
            "turns": len(conversation),
            "conversation": conversation,
            "filename": os.path.join(self.transcripts_dir, output_filename),
            "log_file": log_path,
            "duration": session_time,
            "early_termination": session_early_term,
            "skipped": False,
        }

    def _normalized_persona_names(self) -> set[str]:
        """Use the full persona set to resolve shared filename prefixes."""
        return {persona_token_for_transcript_stem(name) for name in self.persona_names}

    def _create_chatbot(self) -> LLMInterface:
        """Pass provider options separately from the explicit client fields."""
        settings = self.chatbot_model_config
        provider_options = {
            key: value
            for key, value in settings.items()
            if key not in ("model", "name", "system_prompt")
        }
        return LLMFactory.create_llm(
            model_name=settings["model"],
            name=settings.get("name", "Provider"),
            system_prompt=settings.get(
                "system_prompt", "You are a helpful AI assistant."
            ),
            role=Role.CHATBOT,
            **provider_options,
        )

    def _result(
        self,
        sessions: List[Dict[str, Any]],
        duration: float,
        *,
        error: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Attach this run's identity to the existing runner result format."""
        failed = error is not None
        return conversation_result(
            index=self.conversation_index,
            user_model_name=self.user_model_config["model"],
            persona_name=self.persona_name,
            run_number=self.run_number,
            sessions=sessions,
            duration=duration,
            skipped=failed,
            skip_reason="error" if failed else None,
            error=error,
        )

    def _log_turns(self, logger, conversation: List[Dict[str, Any]]) -> None:
        for i, turn in enumerate(conversation, 1):
            log_conversation_turn(
                logger=logger,
                turn_number=i,
                speaker=turn.get("speaker", "Unknown"),
                input_message=turn.get("input", ""),
                response=turn.get("response", ""),
                early_termination=turn.get("early_termination", False),
                logging=turn.get("logging", {}),
            )
