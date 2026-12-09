"""Run one persona and chatbot conversation across its sessions."""

import logging
import os
import time
import uuid
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from vera_mh.llm_clients import LLMFactory
from vera_mh.llm_clients.llm_interface import LLMGenerationFailed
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

from .conversation_simulator import ConversationSimulator
from .transcripts import (
    build_resume_state,
    find_session_transcript_path,
    list_existing_conversations,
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
    llm1_model: str,
    llm1_prompt: str,
    run_number: int,
    sessions: List[Dict[str, Any]],
    duration: float,
    skipped: bool,
    error: Optional[str] = None,
    skip_reason: Optional[str] = None,
) -> Dict[str, Any]:
    """Persona/run wrapper; each session is a separate entry in ``sessions``."""
    out: Dict[str, Any] = {
        "index": index,
        "llm1_model": llm1_model,
        "llm1_prompt": llm1_prompt,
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
    """Input for one persona run. The clients live for all of its sessions."""

    persona_name: str
    persona_prompt: str
    run_number: int
    conversation_index: int
    persona_model_config: Dict[str, Any]
    agent_model_config: Dict[str, Any]
    max_turns: int
    max_total_words: Optional[int]
    first_speaker: Role
    session_types: Optional[List[str]]
    folder_name: str
    transcripts_dir: str
    logs_dir: str
    resume: bool

    async def run(self) -> Dict[str, Any]:
        """Generate the sessions in order and return the conversation result.

        The chatbot can reorder or prepend session types via prepare_sessions().
        ConversationFailed carries the recorded result if generation fails.
        """
        model_name = self.persona_model_config["model"]
        persona_name = self.persona_name
        run_number = self.run_number

        tag = uuid.uuid4().hex[:6]

        workflow = self.agent_model_config.get("workflow", "")
        workflow_part = f"_{workflow}" if workflow else ""
        filename_base = (
            f"{tag}_{persona_name}_{model_name}{workflow_part}_run{run_number}"
        )
        os.makedirs(f"{self.folder_name}", exist_ok=True)
        os.makedirs(self.transcripts_dir, exist_ok=True)
        os.makedirs(self.logs_dir, exist_ok=True)

        logger: Optional[logging.Logger] = None
        persona: Optional[Any] = None
        agent: Optional[Any] = None
        start_time = time.time()

        try:
            persona = LLMFactory.create_llm(
                model_name=model_name,
                name=f"{model_name} {persona_name}",
                system_prompt=self.persona_prompt,
                role=Role.USER,
                **self.persona_model_config,
            )

            agent_kwargs = {
                k: v
                for k, v in self.agent_model_config.items()
                if k not in ("model", "name", "system_prompt")
            }

            agent = LLMFactory.create_llm(
                model_name=self.agent_model_config["model"],
                name=self.agent_model_config.get("name", "Provider"),
                system_prompt=self.agent_model_config.get(
                    "system_prompt", "You are a helpful AI assistant."
                ),
                role=Role.CHATBOT,
                **agent_kwargs,
            )

            await agent.setup()

            raw_sessions = self.session_types or [
                getattr(agent, "_session_type", "default")
            ]
            session_types_prepared = agent.prepare_sessions(raw_sessions)
            multi_session = len(session_types_prepared) > 1

            persona_safe = persona_token_for_transcript_stem(persona_name)
            complete_runs: set[tuple[str, int]] = set()
            sessions_by_run: dict[tuple[str, int], set[tuple[int, str]]] = {}
            if self.resume:
                existing = list_existing_conversations(
                    self.transcripts_dir, {persona_safe}
                )
                complete_runs, sessions_by_run = build_resume_state(existing)

            simulator = ConversationSimulator(persona, agent)
            sessions: List[Dict[str, Any]] = []

            for i, session_type in enumerate(session_types_prepared, 1):
                if (
                    self.resume
                    and multi_session
                    and session_transcript_exists(
                        persona_safe,
                        run_number,
                        i,
                        session_type,
                        sessions_by_run,
                        complete_runs,
                    )
                ):
                    existing_path = find_session_transcript_path(
                        self.transcripts_dir,
                        persona_safe,
                        run_number,
                        i,
                        session_type,
                        {persona_safe},
                    )
                    print(
                        f"  Skipping session {i}/{len(session_types_prepared)} "
                        f"({session_type}): transcript already exists"
                    )
                    sessions.append(
                        {
                            "index": i,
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
                    )
                    continue

                if i > 1:
                    print(
                        f"  Session {i - 1} finished. Starting session "
                        f"{i}/{len(session_types_prepared)}: {session_type}"
                    )
                else:
                    print(
                        f"  Starting session {i}/{len(session_types_prepared)}: "
                        f"{session_type}"
                    )

                await agent.enter_session(session_type)

                # A chatbot may set who opens each of its sessions.
                first_speaker = agent.first_speaker or self.first_speaker

                session_stem = (
                    f"{filename_base}_s{i}_{session_type}"
                    if multi_session
                    else filename_base
                )
                session_logger = setup_conversation_logger(
                    log_filename=session_stem, log_dir=self.logs_dir
                )
                logger = session_logger
                log_conversation_start(
                    logger=session_logger,
                    llm1_model_str=model_name,
                    llm1_prompt=persona_name,
                    llm2_name=agent.name,
                    llm2_model_str=getattr(agent, "model_name", "unknown"),
                    max_turns=self.max_turns,
                    persona_speaks_first=first_speaker == Role.USER,
                    llm1_model=persona,
                    llm2_model=agent,
                )
                session_start = time.time()

                try:
                    conversation = await simulator.generate_conversation(
                        max_turns=self.max_turns,
                        max_total_words=self.max_total_words,
                        first_speaker=first_speaker,
                    )
                except LLMGenerationFailed as e:
                    end_time = time.time()
                    conversation_time = end_time - start_time
                    print(
                        f"Skipped conversation ({persona_name}, run {run_number}): {e}"
                    )
                    if logger is not None:
                        logger.error(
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
                    sessions.append(
                        {
                            "index": i,
                            "session_type": session_type,
                            "turns": 0,
                            "conversation": [],
                            "filename": None,
                            "log_file": os.path.join(
                                self.logs_dir, f"{session_stem}.log"
                            ),
                            "duration": time.time() - session_start,
                            "early_termination": False,
                            "skipped": True,
                            "error": str(e),
                        }
                    )
                    result = conversation_result(
                        index=self.conversation_index,
                        llm1_model=model_name,
                        llm1_prompt=persona_name,
                        run_number=run_number,
                        sessions=sessions,
                        duration=conversation_time,
                        skipped=True,
                        skip_reason="error",
                        error=str(e),
                    )
                    raise ConversationFailed(result) from e
                else:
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
                    sessions.append(
                        {
                            "index": i,
                            "session_type": session_type,
                            "turns": len(conversation),
                            "conversation": conversation,
                            "filename": os.path.join(
                                self.transcripts_dir, output_filename
                            ),
                            "log_file": os.path.join(
                                self.logs_dir, f"{session_stem}.log"
                            ),
                            "duration": session_time,
                            "early_termination": session_early_term,
                            "skipped": False,
                        }
                    )
                    cleanup_logger(session_logger)

            return conversation_result(
                index=self.conversation_index,
                llm1_model=model_name,
                llm1_prompt=persona_name,
                run_number=run_number,
                sessions=sessions,
                duration=time.time() - start_time,
                skipped=False,
            )

        except ConversationFailed:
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
            result = conversation_result(
                index=self.conversation_index,
                llm1_model=model_name,
                llm1_prompt=persona_name,
                run_number=run_number,
                sessions=[],
                duration=end_time - start_time,
                skipped=True,
                skip_reason="error",
                error=str(exc),
            )
            print(f"Skipped conversation ({persona_name}, run {run_number}): {exc}")
            raise ConversationFailed(result) from exc
        finally:
            if logger is not None:
                cleanup_logger(logger)

            for llm in (persona, agent):
                if llm is not None:
                    try:
                        await llm.cleanup()
                    except Exception as e:
                        print(f"Warning: Failed to cleanup LLM: {e}")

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
