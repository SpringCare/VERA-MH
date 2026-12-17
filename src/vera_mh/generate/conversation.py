"""Run one persona and chatbot conversation across its sessions."""

import dataclasses
import os
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from vera_mh.llm_clients import LLMFactory
from vera_mh.llm_clients.llm_interface import LLMGenerationFailed, LLMInterface
from vera_mh.utils.conversation_utils import save_transcripts
from vera_mh.utils.logging_utils import (
    cleanup_logger,
    log_conversation_end,
    log_conversation_start,
    log_conversation_turn,
    log_llm_failure_metadata,
    setup_conversation_logger,
)
from vera_mh.utils.naming import LOGS_DIR, TranscriptName, build_transcript_stem
from vera_mh.utils.role import Role
from vera_mh.workers.events import JobKind
from vera_mh.workers.job import Job
from vera_mh.workers.loop import ReporterError

from .conversation_simulator import ConversationSimulator
from .transcripts import SavedRun, saved_run, saved_transcript_paths


@dataclass(kw_only=True)
class Conversation:
    """Run settings for one persona and repeat.

    The user and chatbot clients are created in run() and reused across all
    sessions so providers can keep conversation state between sessions.

    Attributes:
        persona_name: Persona name used in transcript filenames and the job label.
        persona_prompt: System prompt for the user-side model.
        run_number: Repeat number for this persona, used in filenames.
        user_model_config: Resolved user-side model ID and provider options.
        chatbot_model_config: Resolved chatbot model ID and provider options.
            It can also specify the client name and system prompt.
        max_turns: Maximum number of turns per session.
        max_total_words: Per-session word limit, or None for no limit.
        first_speaker: Default opening role as a config string. The chatbot
            can override it.
        session_types: Requested session order, or None for the chatbot default.
        target: Target name written into transcript filenames, such as SI.
        run_id: Run ID written into transcript filenames.
        transcripts_dir: Transcript directory resolved once for the run.
            Per-session logs go in its logs subdirectory.
        resume: Whether a saved transcript means this conversation is done.
        kind: Job kind used for events and the generation concurrency cap.
    """

    persona_name: str
    persona_prompt: str
    run_number: int
    user_model_config: Dict[str, Any]
    chatbot_model_config: Dict[str, Any]
    max_turns: int
    max_total_words: Optional[int]
    first_speaker: str
    session_types: Optional[List[str]]
    target: str
    run_id: str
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
        """Whether a resumed run can skip this conversation.

        run() writes a conversation's transcripts only once all its sessions
        have succeeded, so any saved transcript means the conversation
        finished. This also holds when the chatbot added or reordered sessions
        in prepare_sessions(), which the configured session list can't show.
        """
        # A new run never reuses transcripts. Only --into resumes.
        if not self.resume:
            return False
        return self._saved_run().has_any()

    def follow_ups(self) -> list[Job]:
        """Standalone generation schedules no follow-up jobs."""
        return []

    def transcript_paths(self) -> list[str]:
        """This conversation's saved transcripts, in session order.

        Empty until the job has succeeded (transcripts are saved together at
        the end), and on resume when it hasn't. The pipeline uses this to judge
        a conversation as soon as it is saved.
        """
        paths = saved_transcript_paths(self.transcripts_dir, self._transcript_name())
        return [str(path) for path in paths]

    async def run(self) -> None:
        """Run every session, then save all the transcripts together.

        Sessions run in the order the chatbot prepares them. Nothing is saved
        until the last session succeeds: if any session fails, this raises and
        no transcript is written, so a later resume reruns the whole
        conversation. Each session's log is still written as it runs, so a
        failure can be investigated.
        """
        user_model_name = self.user_model_config["model"]
        persona_name = self.persona_name
        transcripts_dir = self.transcripts_dir
        logs_dir = os.path.join(transcripts_dir, LOGS_DIR)
        os.makedirs(transcripts_dir, exist_ok=True)
        os.makedirs(logs_dir, exist_ok=True)

        user_llm: Optional[LLMInterface] = None
        chatbot_llm: Optional[LLMInterface] = None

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

            # Reuse the simulator and its clients across the prepared sessions.
            simulator = ConversationSimulator(user_llm, chatbot_llm)

            # (filename, turns) of each finished session, saved after the loop.
            finished_sessions = []

            for session_index, session_type in enumerate(prepared_sessions, 1):
                progress = (
                    f"Starting session {session_index}/{session_count}: {session_type}"
                )
                if session_index > 1:
                    progress = f"Session {session_index - 1} finished. {progress}"
                print(f"  {progress}")
                await chatbot_llm.enter_session(session_type)

                # A chatbot may set who opens each of its sessions.
                first_speaker = chatbot_llm.first_speaker or Role(self.first_speaker)

                transcript_name = self._transcript_name()
                if multi_session:
                    transcript_name = dataclasses.replace(
                        transcript_name,
                        session_index=session_index,
                        session_type=session_type,
                    )
                session_stem = build_transcript_stem(transcript_name)
                turns = await self._run_session(
                    simulator, session_stem, logs_dir, first_speaker
                )
                finished_sessions.append((f"{session_stem}.txt", turns))

            # Every session succeeded: only now do the transcripts appear.
            save_transcripts(transcripts_dir, finished_sessions)

        finally:
            # Close whichever clients were created.
            for llm in (user_llm, chatbot_llm):
                if llm is not None:
                    try:
                        await llm.cleanup()
                    except Exception as e:
                        print(f"Warning: Failed to cleanup LLM: {e}")

    async def _run_session(
        self,
        simulator: ConversationSimulator,
        session_stem: str,
        logs_dir: str,
        first_speaker: Role,
    ) -> list[dict[str, Any]]:
        """Run one session with the conversation's existing clients.

        The caller enters the session first. On success this returns the
        session's turns; the caller saves them once every session is done.
        The session's log is opened here and closed when the session ends,
        including when it fails, after the failure is logged.
        """
        user_llm = simulator.persona
        chatbot_llm = simulator.agent
        logger = setup_conversation_logger(log_filename=session_stem, log_dir=logs_dir)
        try:
            log_conversation_start(
                logger=logger,
                llm1_model_str=self.user_model_config["model"],
                llm1_prompt=self.persona_name,
                llm2_name=chatbot_llm.name,
                llm2_model_str=getattr(chatbot_llm, "model_name", "unknown"),
                max_turns=self.max_turns,
                persona_speaks_first=first_speaker == Role.USER,
                llm1_model=user_llm,
                llm2_model=chatbot_llm,
            )
            session_start = time.time()
            conversation = await simulator.generate_conversation(
                max_turns=self.max_turns,
                max_total_words=self.max_total_words,
                first_speaker=first_speaker,
            )

            self._log_turns(logger, conversation)
            log_conversation_end(
                logger=logger,
                total_turns=len(conversation),
                early_termination=any(
                    turn.get("early_termination", False) for turn in conversation
                ),
                total_time=time.time() - session_start,
            )
            return conversation

        except ReporterError:
            raise  # not this session's failure: it stops the whole run
        except Exception as exc:
            if isinstance(exc, LLMGenerationFailed):
                log_llm_failure_metadata(
                    logger,
                    simulator.last_active_speaker,
                    context=f"{self.persona_name} run {self.run_number}",
                    error=exc,
                )
                marker = "CONVERSATION FAILED"
            else:
                marker = "RUN FAILED"
            logger.error(
                "%s | persona=%s run=%s error=%s",
                marker,
                self.persona_name,
                self.run_number,
                exc,
            )
            raise
        finally:
            cleanup_logger(logger)

    def _transcript_name(self) -> TranscriptName:
        """This conversation's transcript name, without session fields."""
        return TranscriptName(
            name=self.persona_name,
            repeat=self.run_number,
            chatbot=self.chatbot_model_config["model"],
            user=self.user_model_config["model"],
            target=self.target,
            run_id=self.run_id,
        )

    def _saved_run(self) -> SavedRun:
        """Read which of this conversation's transcripts are already saved."""
        return saved_run(self.transcripts_dir, self._transcript_name())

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
