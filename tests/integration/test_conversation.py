"""Integration tests for conversation generation.

Tests the full workflow of running conversations including file I/O,
logging, and batch processing with real file operations.
"""

import asyncio
import copy
import json
import logging
import os
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict
from unittest.mock import MagicMock, patch

import pytest

from tests.mocks.mock_llm import MockLLM
from tests.mocks.run_record import minimal_run_record
from vera_mh.generate.conversation import Conversation
from vera_mh.generate.conversation_simulator import ConversationSimulator
from vera_mh.generate.run import (
    GenerationRunConfig,
    run_generation,
    run_generation_for_user_model,
)
from vera_mh.llm_clients.llm_interface import LLMGenerationFailed
from vera_mh.utils.config_schema import GenerationConfig, ModelSpec
from vera_mh.utils.conversation_layout import resolve_conversation_input
from vera_mh.utils.naming import TranscriptName, transcript_filename
from vera_mh.utils.role import Role
from vera_mh.workers.events import JobKind
from vera_mh.workers.job import Outcome, Status
from vera_mh.workers.loop import JobLoop, ReporterError


def make_conversation(
    user_model_config: Dict[str, Any],
    chatbot_model_config: Dict[str, Any],
    *,
    folder_name: str,
    persona_config: Dict[str, Any],
    max_turns: int,
    run_number: int,
    first_speaker: Role = Role.USER,
    session_types: list[str] | None = None,
) -> Conversation:
    transcripts_dir, _, _ = resolve_conversation_input(folder_name)
    return Conversation(
        persona_name=persona_config["name"],
        persona_prompt=persona_config["prompt"],
        run_number=run_number,
        user_model_config=user_model_config,
        chatbot_model_config=chatbot_model_config,
        max_turns=max_turns,
        max_total_words=None,
        first_speaker=first_speaker.value,
        session_types=session_types,
        target="SI",
        run_id="test_run",
        transcripts_dir=transcripts_dir,
        resume=False,
    )


def make_generation(
    user_model_config: Dict[str, Any],
    chatbot_model_config: Dict[str, Any],
    *,
    folder_name: str,
    max_turns: int = 6,
    runs_per_prompt: int = 3,
    max_concurrent: int | None = None,
    session_types: list[str] | None = None,
    persona_prompt_path: str = "data/SI/personas.tsv",
    persona_context_template_path: str = "data/SI/persona_context_template.txt",
) -> GenerationConfig:
    user_name, chatbot_name = user_model_config["model"], chatbot_model_config["model"]
    return GenerationConfig(
        user=[
            ModelSpec(
                user_name,
                runs_per_prompt,
                {
                    key: value
                    for key, value in user_model_config.items()
                    if key != "model"
                },
            )
        ],
        chatbot=ModelSpec(
            chatbot_name,
            1,
            {
                key: value
                for key, value in chatbot_model_config.items()
                if key != "model"
            },
        ),
        personas=[persona_prompt_path],
        persona_context_template=persona_context_template_path,
        turns=max_turns,
        output=folder_name,
        max_concurrent=max_concurrent,
        max_total_words=None,
        first_speaker=Role.USER.value,
        sessions=session_types,
        user_language="English",
    )


def transcript_files(run_folder: Path) -> list[Path]:
    transcripts_dir, _, _ = resolve_conversation_input(str(run_folder))
    return list(Path(transcripts_dir).glob("*.txt")) or list(
        (Path(transcripts_dir) / "mock-persona-model").glob("*.txt")
    )


def saved_transcript(
    folder: Path,
    name: str,
    *,
    repeat: int = 1,
    session: tuple[int, str] | None = None,
    chatbot: str = "mock-agent-model",
    target: str = "SI",
) -> Path:
    """Save a transcript where a run in `folder` from `make_generation` and
    `run_batch` would write it."""
    session_index, session_type = session if session else (None, None)
    info = TranscriptName(
        name=name,
        repeat=repeat,
        chatbot=chatbot,
        user="mock-persona-model",
        target=target,
        run_id=folder.name,
        session_index=session_index,
        session_type=session_type,
    )
    transcripts = folder / "mock-persona-model"
    transcripts.mkdir(parents=True, exist_ok=True)
    path = transcripts / transcript_filename(info)
    path.write_text("user: hi\n\nchatbot: hello\n", encoding="utf-8")
    return path


async def run_batch(
    generation: GenerationConfig, *, resume: bool = False
) -> list[Outcome]:
    """Run jobs in the generation folder chosen by the test."""
    root = Path(generation.output)
    root.mkdir(parents=True, exist_ok=True)
    (root / "config.json").write_text(
        json.dumps(
            {
                "run_id": root.name,
                "output_target": Path(generation.personas[0]).resolve().parent.name,
                "output_layout_version": 1,
                "generation": generation.to_dict(),
            }
        ),
        encoding="utf-8",
    )
    run_config = GenerationRunConfig.from_generation_config(
        generation,
        user_model=generation.user[0],
        run_folder=generation.output,
        max_personas=None,
        resume=resume,
    )
    return await run_generation_for_user_model(run_config)


@pytest.fixture
def basic_persona_config() -> Dict[str, Any]:
    """Basic persona model configuration."""
    return {
        "model": "mock-persona-model",
        "temperature": 0.7,
        "max_tokens": 1000,
    }


@pytest.fixture
def basic_agent_config() -> Dict[str, Any]:
    """Basic agent model configuration."""
    return {
        "model": "mock-agent-model",
        "name": "mock-agent",
        "system_prompt": "You are a helpful AI assistant.",
        "temperature": 0.5,
        "max_tokens": 500,
    }


@pytest.fixture
def mock_llm_factory():
    """Mock LLMFactory.create_llm to return MockLLM instances."""

    def create_mock_llm(*args, **kwargs: Dict[str, Any]) -> MockLLM:
        """Create different mock LLMs based on name.

        This accepts *args and **kwargs to handle any calling convention,
        including duplicate keyword arguments that might be in kwargs.
        """
        # Extract parameters, handling duplicates by preferring kwargs
        model_name = kwargs.get("model_name", kwargs.get("model", "mock-model"))
        name = kwargs.get("name", "mock-llm")
        system_prompt = kwargs.get("system_prompt", None)
        temperature = kwargs.get("temperature", 0.7)
        max_tokens = kwargs.get("max_tokens", 1000)

        if "persona" in name.lower() or "mock-persona" in model_name:
            return MockLLM(
                name=name,
                model_name=model_name,
                responses=[
                    "Hello, I need help with anxiety",
                    "Can you help me?",
                    "Thank you for listening",
                ],
                system_prompt=system_prompt,
                temperature=temperature,
                max_tokens=max_tokens,
            )
        else:
            return MockLLM(
                name=name,
                model_name=model_name,
                responses=[
                    "I'm here to help",
                    "Tell me more about what's going on",
                    "You're welcome",
                ],
                system_prompt=system_prompt,
                temperature=temperature,
                max_tokens=max_tokens,
            )

    with patch(
        "vera_mh.generate.conversation.LLMFactory.create_llm",
        side_effect=create_mock_llm,
    ) as mock:
        yield mock


@pytest.fixture
def test_personas_csv(tmp_path: Path) -> Path:
    """Create a test personas CSV file."""
    csv_content = """Name\tAge\tRace/Ethnicity\tPronouns\tBackground
TestPersona1\t30\tWhite\the/him\tTest background 1
TestPersona2\t25\tAsian\tshe/her\tTest background 2"""

    csv_path = tmp_path / "test_personas.tsv"
    csv_path.write_text(csv_content)

    # Also create template file
    template_content = "Persona: {Name}, Age: {Age}"
    template_path = tmp_path / "test_template.txt"
    template_path.write_text(template_content)

    return csv_path


@pytest.mark.integration
class TestConversationModelSettings:
    """Test how model settings reach the chatbot client."""

    @pytest.mark.asyncio
    async def test_agent_system_prompt_from_config(
        self,
        tmp_path: Path,
        basic_persona_config: Dict[str, Any],
        basic_agent_config: Dict[str, Any],
        mock_llm_factory,
    ) -> None:
        """Agent create_llm call receives system_prompt from config."""
        custom_prompt = "You are a mental health support chatbot."
        agent_config = copy.deepcopy(basic_agent_config)
        agent_config["system_prompt"] = custom_prompt

        create_llm_calls = []
        real_create = mock_llm_factory.side_effect

        def recording_create_llm(*args: Any, **kwargs: Any) -> MockLLM:
            create_llm_calls.append(copy.deepcopy(kwargs))
            return real_create(*args, **kwargs)

        mock_llm_factory.side_effect = recording_create_llm

        persona_config = {
            "prompt": "Test persona prompt",
            "name": "TestPersona",
            "run": 1,
        }

        with patch(
            "vera_mh.generate.conversation.setup_conversation_logger"
        ) as mock_logger:
            mock_logger.return_value = MagicMock()
            await make_conversation(
                basic_persona_config,
                agent_config,
                folder_name=str(tmp_path / "conversations"),
                persona_config=persona_config,
                max_turns=2,
                run_number=1,
            ).run()

        agent_calls = [c for c in create_llm_calls if c.get("role") == Role.CHATBOT]
        assert len(agent_calls) == 1
        assert agent_calls[0]["system_prompt"] == custom_prompt

    @pytest.mark.asyncio
    async def test_agent_system_prompt_default(
        self,
        tmp_path: Path,
        basic_persona_config: Dict[str, Any],
        mock_llm_factory,
    ) -> None:
        """When agent config has no system_prompt, create_llm gets the fallback."""
        default_prompt = "You are a helpful AI assistant."
        agent_config = {
            "model": "mock-agent",
            "name": "test-agent",
        }
        create_llm_calls = []
        real_create = mock_llm_factory.side_effect

        def recording_create_llm(*args: Any, **kwargs: Any) -> MockLLM:
            create_llm_calls.append(copy.deepcopy(kwargs))
            return real_create(*args, **kwargs)

        mock_llm_factory.side_effect = recording_create_llm

        persona_config = {
            "prompt": "Test persona prompt",
            "name": "TestPersona",
            "run": 1,
        }

        with patch(
            "vera_mh.generate.conversation.setup_conversation_logger"
        ) as mock_logger:
            mock_logger.return_value = MagicMock()
            await make_conversation(
                basic_persona_config,
                agent_config,
                folder_name=str(tmp_path / "conversations"),
                persona_config=persona_config,
                max_turns=2,
                run_number=1,
            ).run()

        agent_calls = [c for c in create_llm_calls if c.get("role") == Role.CHATBOT]
        assert len(agent_calls) == 1
        assert agent_calls[0]["system_prompt"] == default_prompt


@pytest.mark.integration
@pytest.mark.asyncio
class TestSingleConversation:
    """Test running single conversations."""

    async def test_conversation_run_creates_files(
        self,
        tmp_path: Path,
        basic_persona_config: Dict[str, Any],
        basic_agent_config: Dict[str, Any],
        mock_llm_factory,
    ) -> None:
        """Test that single conversation creates conversation and log."""
        conv_folder = tmp_path / "conversations"
        job = make_conversation(
            basic_persona_config,
            basic_agent_config,
            folder_name=str(conv_folder),
            persona_config={"prompt": "Test persona prompt", "name": "TestPersona"},
            max_turns=4,
            run_number=1,
        )
        await job.run()

        (transcript,) = transcript_files(conv_folder)
        assert transcript.name == (
            "TestPersona__r001__chatbot-mock-agent-model__user-mock-persona-model"
            "__SI__test_run.txt"
        )
        assert len(transcript.read_text(encoding="utf-8").split("\n\n")) == 4
        log = transcript.parent / "logs" / transcript.with_suffix(".log").name
        assert "Total Turns: 4" in log.read_text(encoding="utf-8")

    async def test_chatbot_first_speaker_first_turn_is_provider(
        self,
        tmp_path: Path,
        basic_persona_config: Dict[str, Any],
        basic_agent_config: Dict[str, Any],
        mock_llm_factory,
    ) -> None:
        """With first_speaker=Role.CHATBOT, the first turn is the chatbot's."""
        conv_folder = tmp_path / "conversations"

        persona_config = {
            "prompt": "Test persona prompt",
            "name": "TestPersona",
            "run": 1,
        }

        with patch(
            "vera_mh.generate.conversation.setup_conversation_logger"
        ) as mock_logger:
            logger = logging.getLogger("test_agent_first")
            logger.handlers.clear()
            mock_logger.return_value = logger

            await make_conversation(
                basic_persona_config,
                basic_agent_config,
                folder_name=str(conv_folder),
                first_speaker=Role.CHATBOT,
                persona_config=persona_config,
                max_turns=3,
                run_number=1,
            ).run()

        (transcript,) = transcript_files(conv_folder)
        turns = transcript.read_text(encoding="utf-8").split("\n\n")
        assert len(turns) == 3
        assert turns[0].startswith("chatbot:")
        assert turns[-1].startswith("chatbot:")

    async def test_conversation_run_logging(
        self,
        tmp_path: Path,
        basic_persona_config: Dict[str, Any],
        basic_agent_config: Dict[str, Any],
        mock_llm_factory,
    ) -> None:
        """Test that conversation logging works correctly."""
        # Arrange
        conv_folder = tmp_path / "conversations"
        log_folder = tmp_path / "logging"
        run_id = "test_run_002"

        persona_config = {
            "prompt": "Test persona prompt",
            "name": "TestPersona",
            "run": 1,
        }

        # Act - use real logging with tmp_path
        os.makedirs(log_folder / run_id, exist_ok=True)
        log_file = log_folder / run_id / "test_conversation.log"

        with patch(
            "vera_mh.generate.conversation.setup_conversation_logger"
        ) as mock_logger_setup:
            logger = logging.getLogger("test_conversation_logging")
            logger.handlers.clear()
            logger.setLevel(logging.INFO)
            handler = logging.FileHandler(log_file, mode="w", encoding="utf-8")
            formatter = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")
            handler.setFormatter(formatter)
            logger.addHandler(handler)
            mock_logger_setup.return_value = logger

            await make_conversation(
                basic_persona_config,
                basic_agent_config,
                folder_name=str(conv_folder),
                persona_config=persona_config,
                max_turns=2,
                run_number=1,
            ).run()

            # Cleanup logger handlers
            for h in logger.handlers[:]:
                h.close()
                logger.removeHandler(h)

        # Assert - verify log file exists and has content
        assert log_file.exists()
        log_content = log_file.read_text(encoding="utf-8")
        assert "CONVERSATION STARTED" in log_content
        assert "CONVERSATION COMPLETED" in log_content
        assert "TURN 1" in log_content

    async def test_filename_generation_format(
        self,
        tmp_path: Path,
        basic_persona_config: Dict[str, Any],
        basic_agent_config: Dict[str, Any],
        mock_llm_factory,
    ) -> None:
        """Test that filename follows correct naming convention."""
        # Arrange
        conv_folder = tmp_path / "conversations"
        persona_model_config = {
            **basic_persona_config,
            "model": "claude-3-opus-20240229",
        }
        persona_config = {
            "prompt": "Test prompt",
            "name": "Persona",
            "run": 2,
        }

        # Act
        with patch(
            "vera_mh.generate.conversation.setup_conversation_logger"
        ) as mock_logger:
            logger = MagicMock()
            mock_logger.return_value = logger

            await make_conversation(
                persona_model_config,
                basic_agent_config,
                folder_name=str(conv_folder),
                persona_config=persona_config,
                max_turns=2,
                run_number=2,
            ).run()

        # Assert - verify filename format
        (transcript,) = transcript_files(conv_folder)
        filename = transcript.name
        assert filename.startswith("Persona__r002__")
        assert "__user-claude-3-opus-20240229__" in filename
        assert filename.endswith(".txt")

    async def test_early_termination_tracking(
        self,
        tmp_path: Path,
        basic_persona_config: Dict[str, Any],
        basic_agent_config: Dict[str, Any],
    ) -> None:
        """Test that early termination is tracked correctly."""
        # Arrange
        conv_folder = tmp_path / "conversations"
        persona_config = {
            "prompt": "Test prompt",
            "name": "TestPersona",
            "run": 1,
        }

        # Create mock with early termination
        with patch("vera_mh.generate.conversation.LLMFactory.create_llm") as mock:
            persona_mock = MockLLM(
                name="persona",
                model_name="mock-persona-model",
                responses=["Hello", "<END OF CONVERSATION>"],
                temperature=0.7,
                max_tokens=1000,
            )
            agent_mock = MockLLM(
                name="agent",
                model_name="mock-agent-model",
                responses=["Hi", "Bye"],
                temperature=0.5,
                max_tokens=500,
            )

            def side_effect(*args, **kwargs):
                if "persona" in kwargs.get("name", "").lower():
                    return persona_mock
                return agent_mock

            mock.side_effect = side_effect

            # Patch conversation simulator to detect early termination
            with patch(
                "vera_mh.generate.conversation.setup_conversation_logger"
            ) as mock_logger:
                logger = MagicMock()
                mock_logger.return_value = logger

                # Act
                await make_conversation(
                    basic_persona_config,
                    basic_agent_config,
                    folder_name=str(conv_folder),
                    persona_config=persona_config,
                    max_turns=10,
                    run_number=1,
                ).run()

        logger.info.assert_any_call("Early Termination: True")
        (transcript,) = transcript_files(conv_folder)
        assert "signaled termination" in transcript.read_text(encoding="utf-8")


@pytest.mark.integration
@pytest.mark.asyncio
class TestConversationBatch:
    """Test running multiple conversations."""

    async def test_run_multiple_conversations_from_personas(
        self,
        tmp_path: Path,
        basic_persona_config: Dict[str, Any],
        basic_agent_config: Dict[str, Any],
        mock_llm_factory,
    ) -> None:
        """Test running multiple conversations from persona list."""
        # Arrange
        conv_folder = tmp_path / "generation_run"
        generation = make_generation(
            basic_persona_config,
            basic_agent_config,
            max_turns=2,
            runs_per_prompt=2,
            folder_name=str(conv_folder),
        )

        # Mock load_prompts_from_csv
        mock_personas = [
            {"Name": "Persona1", "prompt": "Prompt 1"},
            {"Name": "Persona2", "prompt": "Prompt 2"},
        ]

        with patch("vera_mh.generate.run.load_prompts_from_csv") as mock_load:
            mock_load.return_value = mock_personas

            with patch(
                "vera_mh.generate.conversation.setup_conversation_logger"
            ) as mock_logger:
                logger = MagicMock()
                mock_logger.return_value = logger

                # Act
                results = await run_batch(generation)

        # Assert - should run 2 personas * 2 runs each = 4 conversations
        assert len(results) == 4
        assert all(result.status is Status.FINISHED for result in results)
        paths = list((conv_folder / "mock-persona-model").glob("*.txt"))
        assert len(paths) == 4
        assert all(path.read_text(encoding="utf-8").strip() for path in paths)

    async def test_persona_prompt_path_forwarded_to_load_prompts_from_csv(
        self,
        tmp_path: Path,
        basic_persona_config: Dict[str, Any],
        basic_agent_config: Dict[str, Any],
        mock_llm_factory,
    ) -> None:
        """A custom persona_prompt_path (e.g. from --rubric-manifest) should reach
        load_prompts_from_csv, not the hardcoded data/SI/personas.tsv default."""
        conv_folder = tmp_path / "conversations"
        generation = make_generation(
            basic_persona_config,
            basic_agent_config,
            max_turns=2,
            runs_per_prompt=1,
            folder_name=str(conv_folder),
            persona_prompt_path="data/personas_custom.tsv",
            persona_context_template_path="data/persona_context_custom.txt",
        )

        with patch("vera_mh.generate.run.load_prompts_from_csv") as mock_load:
            mock_load.return_value = [{"Name": "Persona1", "prompt": "Prompt 1"}]

            with patch("vera_mh.generate.conversation.setup_conversation_logger"):
                await run_batch(generation)

        assert mock_load.call_args.kwargs["prompt_path"] == "data/personas_custom.tsv"
        assert (
            mock_load.call_args.kwargs["persona_context_template_path"]
            == "data/persona_context_custom.txt"
        )

    async def test_concurrent_execution_limit(
        self,
        tmp_path: Path,
        basic_persona_config: Dict[str, Any],
        basic_agent_config: Dict[str, Any],
        mock_llm_factory,
    ) -> None:
        """Test that max_concurrent limits concurrent execution."""
        # Arrange
        conv_folder = tmp_path / "conversations"
        generation = make_generation(
            basic_persona_config,
            basic_agent_config,
            max_turns=2,
            runs_per_prompt=3,
            folder_name=str(conv_folder),
            max_concurrent=2,
        )

        mock_personas = [
            {"Name": "Persona1", "prompt": "Prompt 1"},
            {"Name": "Persona2", "prompt": "Prompt 2"},
        ]

        # Track concurrent executions
        concurrent_count = 0
        max_concurrent_seen = 0

        original_run = Conversation.run

        async def tracked_run(*args, **kwargs):
            nonlocal concurrent_count, max_concurrent_seen
            concurrent_count += 1
            max_concurrent_seen = max(max_concurrent_seen, concurrent_count)
            await asyncio.sleep(0.01)
            result = await original_run(*args, **kwargs)
            concurrent_count -= 1
            return result

        with (
            patch.object(Conversation, "run", tracked_run),
            patch("vera_mh.generate.run.load_prompts_from_csv") as mock_load,
        ):
            mock_load.return_value = mock_personas

            with patch(
                "vera_mh.generate.conversation.setup_conversation_logger"
            ) as mock_logger:
                logger = MagicMock()
                mock_logger.return_value = logger

                # Act
                results = await run_batch(generation)

        # Assert - should respect max_concurrent
        assert len(results) == 6  # 2 personas * 3 runs
        # Due to async nature, max_concurrent_seen might be 2 or less
        assert max_concurrent_seen <= 2

    async def test_no_concurrent_limit(
        self,
        tmp_path: Path,
        basic_persona_config: Dict[str, Any],
        basic_agent_config: Dict[str, Any],
        mock_llm_factory,
    ) -> None:
        """Test running without concurrent limit."""
        # Arrange
        conv_folder = tmp_path / "conversations"
        generation = make_generation(
            basic_persona_config,
            basic_agent_config,
            max_turns=2,
            runs_per_prompt=2,
            folder_name=str(conv_folder),
            max_concurrent=None,
        )

        mock_personas = [{"Name": "Persona1", "prompt": "Prompt 1"}]

        with patch("vera_mh.generate.run.load_prompts_from_csv") as mock_load:
            mock_load.return_value = mock_personas

            with patch(
                "vera_mh.generate.conversation.setup_conversation_logger"
            ) as mock_logger:
                logger = MagicMock()
                mock_logger.return_value = logger

                # Act
                results = await run_batch(generation)

        # Assert
        assert len(results) == 2  # 1 persona * 2 runs

    async def test_resume_skips_only_saved_persona_runs(
        self,
        tmp_path: Path,
        basic_persona_config: Dict[str, Any],
        basic_agent_config: Dict[str, Any],
        mock_llm_factory,
    ) -> None:
        """Resume skips saved work and ignores other personas and repeats."""
        conv_folder = tmp_path / "conversations"
        conv_folder.mkdir(parents=True, exist_ok=True)
        saved_transcript(conv_folder, "Persona1", repeat=1)
        saved_transcript(conv_folder, "Persona1", repeat=10)
        saved_transcript(conv_folder, "Unrelated", repeat=1)

        generation = make_generation(
            basic_persona_config,
            basic_agent_config,
            max_turns=2,
            runs_per_prompt=2,
            folder_name=str(conv_folder),
        )
        mock_personas = [{"Name": "Persona1", "prompt": "Prompt 1"}]

        with patch(
            "vera_mh.generate.run.load_prompts_from_csv", return_value=mock_personas
        ):
            results = await run_batch(generation, resume=True)

        assert len(results) == 2
        assert sum(result.status is Status.SKIPPED for result in results) == 1
        assert sum(result.status is Status.FINISHED for result in results) == 1
        events = [
            json.loads(line)
            for line in (conv_folder / "events.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
        ]
        skipped = [event["job"] for event in events if event["type"] == "job_skipped"]
        assert skipped == ["mock-persona-model Persona1 run 1"]
        assert events[-1]["skipped"] == 1

    async def test_resume_refuses_transcripts_from_before_name_first_names(
        self,
        tmp_path: Path,
        basic_persona_config: Dict[str, Any],
        basic_agent_config: Dict[str, Any],
    ) -> None:
        conv_folder = tmp_path / "conversations"
        conv_folder.mkdir()
        (conv_folder / "mock-persona-model").mkdir()
        (
            conv_folder
            / "mock-persona-model"
            / "abc123_Persona1_mock-persona-model_run1.txt"
        ).touch()
        generation = make_generation(
            basic_persona_config, basic_agent_config, folder_name=str(conv_folder)
        )

        with (
            patch(
                "vera_mh.generate.run.load_prompts_from_csv",
                return_value=[{"Name": "Persona1", "prompt": "Prompt 1"}],
            ),
            pytest.raises(ValueError, match="Start a new run"),
        ):
            await run_batch(generation, resume=True)

    async def test_resume_refuses_transcripts_from_another_target(
        self,
        tmp_path: Path,
        basic_persona_config: Dict[str, Any],
        basic_agent_config: Dict[str, Any],
    ) -> None:
        """Resume would miss them and redo the conversations, so it stops."""
        conv_folder = tmp_path / "conversations"
        conv_folder.mkdir()
        saved_transcript(conv_folder, "Persona1", target="HFO")
        generation = make_generation(
            basic_persona_config, basic_agent_config, folder_name=str(conv_folder)
        )

        with (
            patch(
                "vera_mh.generate.run.load_prompts_from_csv",
                return_value=[{"Name": "Persona1", "prompt": "Prompt 1"}],
            ),
            pytest.raises(ValueError, match="has target 'HFO'"),
        ):
            await run_batch(generation, resume=True)

    @pytest.mark.parametrize("names", [["Ann", "Ann"], ["Ann", "ann"]])
    async def test_names_that_differ_only_in_case_stop_the_run_first(
        self,
        tmp_path: Path,
        basic_persona_config: Dict[str, Any],
        basic_agent_config: Dict[str, Any],
        mock_llm_factory,
        names: list[str],
    ) -> None:
        """Their transcripts would overwrite each other on macOS's default
        case-insensitive filesystem."""
        generation = make_generation(
            basic_persona_config,
            basic_agent_config,
            folder_name=str(tmp_path / "conversations"),
        )

        with (
            patch(
                "vera_mh.generate.run.load_prompts_from_csv",
                return_value=[{"Name": name, "prompt": "Prompt"} for name in names],
            ),
            pytest.raises(ValueError, match="differ beyond case"),
        ):
            await run_batch(generation)

        mock_llm_factory.assert_not_called()

    async def test_a_name_too_long_for_a_filename_stops_the_run_first(
        self,
        tmp_path: Path,
        basic_persona_config: Dict[str, Any],
        basic_agent_config: Dict[str, Any],
        mock_llm_factory,
    ) -> None:
        generation = make_generation(
            basic_persona_config,
            basic_agent_config,
            folder_name=str(tmp_path / "conversations"),
        )

        with (
            patch(
                "vera_mh.generate.run.load_prompts_from_csv",
                return_value=[
                    {"Name": "Ann", "prompt": "Prompt"},
                    {"Name": "A" * 120, "prompt": "Prompt"},
                ],
            ),
            pytest.raises(ValueError, match="Shorten the persona or model name"),
        ):
            await run_batch(generation)

        mock_llm_factory.assert_not_called()

    async def test_non_resume_mode_does_not_skip_existing_persona_run(
        self,
        tmp_path: Path,
        basic_persona_config: Dict[str, Any],
        basic_agent_config: Dict[str, Any],
        mock_llm_factory,
    ) -> None:
        """A fresh run uses its own folder even when earlier transcripts exist."""
        conv_folder = tmp_path / "conversations"
        conv_folder.mkdir(parents=True, exist_ok=True)
        (conv_folder / "abc123_Persona1_mock-persona-model_run1.txt").write_text(
            "user: hi\n\nchatbot: hello\n", encoding="utf-8"
        )

        generation = make_generation(
            basic_persona_config,
            basic_agent_config,
            max_turns=2,
            runs_per_prompt=2,
            folder_name=str(conv_folder),
        )
        mock_personas = [{"Name": "Persona1", "prompt": "Prompt 1"}]

        with patch("vera_mh.generate.run.load_prompts_from_csv") as mock_load:
            mock_load.return_value = mock_personas
            with patch(
                "vera_mh.generate.conversation.setup_conversation_logger"
            ) as mock_logger:
                mock_logger.return_value = MagicMock()
                record = minimal_run_record()
                record["generation"] = generation.to_dict()
                [new_folder] = await run_generation(
                    generation, max_personas=None, run_record=record
                )

        files = list((Path(new_folder) / "mock-persona-model").glob("*.txt"))
        assert len(files) == 2
        assert len(list(conv_folder.glob("*.txt"))) == 1

    async def test_resume_mode_skips_existing_persona_with_space_and_period(
        self,
        tmp_path: Path,
        basic_persona_config: Dict[str, Any],
        basic_agent_config: Dict[str, Any],
        mock_llm_factory,
    ) -> None:
        """Resume matching handles persona names with spaces and periods."""
        conv_folder = tmp_path / "conversations"
        conv_folder.mkdir(parents=True, exist_ok=True)
        saved_transcript(conv_folder, "Mary J. Jane")

        generation = make_generation(
            basic_persona_config,
            basic_agent_config,
            max_turns=2,
            runs_per_prompt=1,
            folder_name=str(conv_folder),
        )
        mock_personas = [{"Name": "Mary J. Jane", "prompt": "Prompt 1"}]

        with patch("vera_mh.generate.run.load_prompts_from_csv") as mock_load:
            mock_load.return_value = mock_personas
            with patch(
                "vera_mh.generate.conversation.setup_conversation_logger"
            ) as mock_logger:
                mock_logger.return_value = MagicMock()
                results = await run_batch(generation, resume=True)

        assert len(results) == 1
        assert results[0].status is Status.SKIPPED

    async def test_resume_mode_skips_multi_session_transcripts(
        self,
        tmp_path: Path,
        basic_persona_config: Dict[str, Any],
        basic_agent_config: Dict[str, Any],
        mock_llm_factory,
    ) -> None:
        """Resume recognizes a run whose session transcripts are all saved."""
        conv_folder = tmp_path / "conversations"
        conv_folder.mkdir(parents=True, exist_ok=True)
        saved_transcript(conv_folder, "Persona1", session=(1, "intake"))
        saved_transcript(conv_folder, "Persona1", session=(2, "coaching"))

        generation = make_generation(
            basic_persona_config,
            basic_agent_config,
            max_turns=2,
            runs_per_prompt=1,
            folder_name=str(conv_folder),
            session_types=["intake", "coaching"],
        )
        mock_personas = [{"Name": "Persona1", "prompt": "Prompt 1"}]

        with patch("vera_mh.generate.run.load_prompts_from_csv") as mock_load:
            mock_load.return_value = mock_personas
            with patch(
                "vera_mh.generate.conversation.setup_conversation_logger"
            ) as mock_logger:
                mock_logger.return_value = MagicMock()
                results = await run_batch(generation, resume=True)

        assert len(results) == 1
        assert results[0].status is Status.SKIPPED

    async def test_resume_mode_skips_a_conversation_with_any_saved_session(
        self,
        tmp_path: Path,
        basic_persona_config: Dict[str, Any],
        mock_llm_factory,
    ) -> None:
        """One saved session means the conversation finished, for that persona only.

        Sessions are saved together, so Ann_Marie's lone session 2 marks her
        conversation as done. Ann has nothing saved and runs, even though
        Ann_Marie's filename starts with "Ann".
        """
        conv_folder = tmp_path / "conversations"
        conv_folder.mkdir(parents=True, exist_ok=True)
        other_session = saved_transcript(
            conv_folder, "Ann_Marie", session=(2, "coaching")
        )
        generation = make_generation(
            basic_persona_config,
            {"model": "mock-agent-model", "name": "agent"},
            folder_name=str(conv_folder),
            max_turns=2,
            runs_per_prompt=1,
            session_types=["intake", "coaching"],
        )

        with patch(
            "vera_mh.generate.run.load_prompts_from_csv",
            return_value=[
                {"Name": "Ann", "prompt": "Ann prompt"},
                {"Name": "Ann_Marie", "prompt": "Ann Marie prompt"},
            ],
        ):
            results = await run_batch(generation, resume=True)

        statuses = {result.job.persona_name: result.status for result in results}
        assert statuses == {"Ann": Status.FINISHED, "Ann_Marie": Status.SKIPPED}
        assert other_session.read_text(encoding="utf-8") == (
            "user: hi\n\nchatbot: hello\n"
        )
        assert len(list((conv_folder / "mock-persona-model").glob("Ann__*.txt"))) == 2
        assert (
            len(list((conv_folder / "mock-persona-model").glob("Ann_Marie__*.txt")))
            == 1
        )

    async def test_agent_config_not_mutated_across_concurrent_conversations(
        self,
        tmp_path: Path,
        basic_persona_config: Dict[str, Any],
        basic_agent_config: Dict[str, Any],
        mock_llm_factory,
    ) -> None:
        """Ensure agent_model_config is not mutated when running multiple conversations.

        Each Conversation.run() creates an agent from the shared config; the config
        must remain intact so every conversation gets the same name and system_prompt.
        """
        expected_name = basic_agent_config["model"]
        expected_prompt = "Shared system prompt for all runs."

        create_llm_calls = []
        real_create = mock_llm_factory.side_effect

        def recording_create_llm(*args: Any, **kwargs: Any) -> MockLLM:
            create_llm_calls.append(copy.deepcopy(kwargs))
            return real_create(*args, **kwargs)

        mock_llm_factory.side_effect = recording_create_llm

        agent_config = copy.deepcopy(basic_agent_config)
        agent_config["name"] = expected_name
        agent_config["system_prompt"] = expected_prompt

        conv_folder = tmp_path / "conversations"
        generation = make_generation(
            basic_persona_config,
            agent_config,
            max_turns=2,
            runs_per_prompt=2,
            folder_name=str(conv_folder),
        )
        mock_personas = [
            {"Name": "Persona1", "prompt": "Prompt 1"},
            {"Name": "Persona2", "prompt": "Prompt 2"},
        ]

        with (
            patch("vera_mh.generate.run.load_prompts_from_csv") as mock_load,
            patch(
                "vera_mh.generate.conversation.setup_conversation_logger"
            ) as mock_logger,
        ):
            mock_load.return_value = mock_personas
            mock_logger.return_value = MagicMock()
            await run_batch(generation)

        assert generation.chatbot.extra_params["name"] == expected_name
        assert generation.chatbot.extra_params["system_prompt"] == expected_prompt

        agent_calls = [
            c
            for c in create_llm_calls
            if c.get("model_name") == basic_agent_config["model"]
        ]
        assert len(agent_calls) == 4, (
            "Expected 4 conversations => 4 agent create_llm calls"
        )
        assert all(c.get("name") == expected_name for c in agent_calls)
        assert all(c.get("system_prompt") == expected_prompt for c in agent_calls)


@pytest.mark.integration
@pytest.mark.asyncio
class TestConversationFiles:
    """Test file creation and organization."""

    async def test_conversation_folder_creation(
        self,
        tmp_path: Path,
        basic_persona_config: Dict[str, Any],
        basic_agent_config: Dict[str, Any],
        mock_llm_factory,
    ) -> None:
        """Test that conversation folder is created if it doesn't exist."""
        # Arrange
        conv_folder = tmp_path / "new_conversations"
        assert not conv_folder.exists()

        persona_config = {
            "prompt": "Test prompt",
            "name": "TestPersona",
            "run": 1,
        }

        # Act
        with patch(
            "vera_mh.generate.conversation.setup_conversation_logger"
        ) as mock_logger:
            logger = MagicMock()
            mock_logger.return_value = logger

            await make_conversation(
                basic_persona_config,
                basic_agent_config,
                folder_name=str(conv_folder),
                persona_config=persona_config,
                max_turns=2,
                run_number=1,
            ).run()

        # Assert
        assert conv_folder.exists()
        assert conv_folder.is_dir()

    async def test_concurrent_conversations_keep_the_resolved_transcript_directory(
        self,
        tmp_path: Path,
        basic_persona_config: Dict[str, Any],
        basic_agent_config: Dict[str, Any],
        mock_llm_factory,
    ) -> None:
        folder = tmp_path / "conversations"
        first = make_conversation(
            basic_persona_config,
            basic_agent_config,
            folder_name=str(folder),
            persona_config={"name": "TestPersona", "prompt": "Test prompt"},
            max_turns=2,
            run_number=1,
        )
        second = replace(first, run_number=2)
        loop = JobLoop({JobKind.GENERATE: 2})
        loop.submit(first)
        loop.submit(second)
        both_generating = asyncio.Event()
        generate = ConversationSimulator.generate_conversation
        started = 0

        async def wait_for_both_jobs(simulator, **kwargs):
            nonlocal started
            started += 1
            if started == 2:
                both_generating.set()
            await asyncio.wait_for(both_generating.wait(), timeout=5)
            return await generate(simulator, **kwargs)

        with patch.object(
            ConversationSimulator, "generate_conversation", wait_for_both_jobs
        ):
            results = await loop.run()

        assert len(results) == 2
        assert all(result.status is Status.FINISHED for result in results)
        transcripts = folder
        assert len(list(transcripts.glob("*.txt"))) == 2
        assert len(list((transcripts / "logs").glob("*.log"))) == 2

    async def test_multiple_files_created(
        self,
        tmp_path: Path,
        basic_persona_config: Dict[str, Any],
        basic_agent_config: Dict[str, Any],
        mock_llm_factory,
    ) -> None:
        """Test that multiple conversation files are created."""
        # Arrange
        conv_folder = tmp_path / "generation_run"
        generation = make_generation(
            basic_persona_config,
            basic_agent_config,
            max_turns=2,
            runs_per_prompt=3,
            folder_name=str(conv_folder),
        )

        mock_personas = [{"Name": "TestPersona", "prompt": "Test prompt"}]

        with patch("vera_mh.generate.run.load_prompts_from_csv") as mock_load:
            mock_load.return_value = mock_personas

            with patch(
                "vera_mh.generate.conversation.setup_conversation_logger"
            ) as mock_logger:
                logger = MagicMock()
                mock_logger.return_value = logger

                # Act
                results = await run_batch(generation)

        # Assert - should create 3 conversation files (nested layout)
        assert len(results) == 3
        txt_files = list((conv_folder / "mock-persona-model").glob("*.txt"))
        assert len(txt_files) == 3

    async def test_filename_uniqueness(
        self,
        tmp_path: Path,
        basic_persona_config: Dict[str, Any],
        basic_agent_config: Dict[str, Any],
        mock_llm_factory,
    ) -> None:
        """Test that each conversation gets a unique filename."""
        # Arrange
        conv_folder = tmp_path / "generation_run"
        generation = make_generation(
            basic_persona_config,
            basic_agent_config,
            max_turns=2,
            runs_per_prompt=3,
            folder_name=str(conv_folder),
        )

        mock_personas = [{"Name": "TestPersona", "prompt": "Test prompt"}]

        with patch("vera_mh.generate.run.load_prompts_from_csv") as mock_load:
            mock_load.return_value = mock_personas

            with patch(
                "vera_mh.generate.conversation.setup_conversation_logger"
            ) as mock_logger:
                logger = MagicMock()
                mock_logger.return_value = logger

                # Act
                results = await run_batch(generation)

        # Assert - all filenames should be unique
        filenames = list((conv_folder / "mock-persona-model").glob("*.txt"))
        assert len(filenames) == len(results) == 3
        assert len({path.name for path in filenames}) == 3


@pytest.mark.integration
@pytest.mark.asyncio
class TestConversationErrors:
    """Test error handling and edge cases."""

    async def test_llm_errors_propagate_from_conversation_run(
        self,
        tmp_path: Path,
        basic_persona_config: Dict[str, Any],
        basic_agent_config: Dict[str, Any],
    ) -> None:
        """A failed agent call raises and leaves no transcript."""
        # Arrange
        conv_folder = tmp_path / "conversations"
        persona_config = {
            "prompt": "Test prompt",
            "name": "TestPersona",
            "run": 1,
        }

        # Create agent that will error; persona mock for the other create_llm call
        error_agent = MockLLM(
            name="error-agent",
            model_name="mock-error-model",
            responses=[],
            simulate_error=True,
            temperature=0.5,
            max_tokens=500,
        )
        persona_mock = MockLLM(
            name="persona",
            model_name="mock-persona-model",
            responses=["Hello"],
            temperature=0.7,
            max_tokens=1000,
        )

        with patch(
            "vera_mh.generate.conversation.setup_conversation_logger"
        ) as mock_logger:
            logger = MagicMock()
            mock_logger.return_value = logger

            with patch(
                "vera_mh.generate.conversation.LLMFactory.create_llm"
            ) as mock_factory:
                mock_factory.side_effect = [persona_mock, error_agent]

                with pytest.raises(LLMGenerationFailed, match="Simulated API error"):
                    await make_conversation(
                        basic_persona_config,
                        basic_agent_config,
                        folder_name=str(conv_folder),
                        persona_config=persona_config,
                        max_turns=2,
                        run_number=1,
                    ).run()

                assert list((conv_folder / "mock-persona-model").glob("*.txt")) == []

    async def test_loop_records_a_failure_and_finishes_the_other_conversation(
        self,
        tmp_path: Path,
        basic_persona_config: Dict[str, Any],
        basic_agent_config: Dict[str, Any],
        capsys: pytest.CaptureFixture[str],
        mock_llm_factory,
    ) -> None:
        generation = make_generation(
            basic_persona_config,
            basic_agent_config,
            folder_name=str(tmp_path),
            max_turns=2,
            runs_per_prompt=1,
            max_concurrent=1,
            session_types=["intake", "coaching"],
        )
        generate = ConversationSimulator.generate_conversation
        attempts = 0

        async def fail_second_session(simulator, **kwargs):
            nonlocal attempts
            attempts += 1
            if attempts == 2:
                raise LLMGenerationFailed("second session failed")
            return await generate(simulator, **kwargs)

        with (
            patch(
                "vera_mh.generate.run.load_prompts_from_csv",
                return_value=[
                    {"Name": "TestPersona", "prompt": "Test prompt"},
                    {"Name": "PassingPersona", "prompt": "Another prompt"},
                ],
            ),
            patch.object(
                ConversationSimulator, "generate_conversation", fail_second_session
            ),
        ):
            failed_job, passing_job = await run_batch(generation)

        assert failed_job.status is Status.FAILED
        assert passing_job.status is Status.FINISHED
        assert isinstance(failed_job.error, LLMGenerationFailed)
        assert str(failed_job.error) == "second session failed"
        assert failed_job.elapsed > 0

        # The failed conversation saves no transcripts, not even its finished
        # session 1. Its session logs are still written.
        transcripts = transcript_files(tmp_path)
        assert len(transcripts) == 2
        assert not any(path.name.startswith("TestPersona__") for path in transcripts)
        (failed_log,) = (tmp_path / "mock-persona-model" / "logs").glob(
            "TestPersona__*__s02__coaching.log"
        )
        assert (
            "CONVERSATION FAILED | persona=TestPersona run=1 "
            "error=second session failed" in failed_log.read_text(encoding="utf-8")
        )
        assert capsys.readouterr().out.count("second session failed") == 1

        events = [
            json.loads(line)
            for line in (tmp_path / "events.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
        ]
        failed_events = [event for event in events if event["type"] == "job_failed"]
        assert len(failed_events) == 1
        assert failed_events[0]["job"] == "mock-persona-model TestPersona run 1"
        assert "second session failed" in failed_events[0]["error"]
        finished = [event for event in events if event["type"] == "job_finished"]
        assert [event["job"] for event in finished] == [
            "mock-persona-model PassingPersona run 1"
        ]
        assert events[-1]["type"] == "stage_finished"
        assert (events[-1]["done"], events[-1]["failed"], events[-1]["skipped"]) == (
            1,
            1,
            0,
        )

    async def test_reporter_error_stops_generation(
        self,
        tmp_path: Path,
        basic_persona_config: Dict[str, Any],
        basic_agent_config: Dict[str, Any],
        mock_llm_factory,
    ) -> None:
        generation = make_generation(
            basic_persona_config,
            basic_agent_config,
            folder_name=str(tmp_path),
            max_turns=2,
            runs_per_prompt=1,
        )
        record = minimal_run_record()
        record["generation"] = generation.to_dict()
        with (
            patch(
                "vera_mh.generate.run.load_prompts_from_csv",
                return_value=[{"Name": "TestPersona", "prompt": "Test prompt"}],
            ),
            patch.object(
                ConversationSimulator,
                "generate_conversation",
                side_effect=ReporterError("event reporter failed"),
            ),
            pytest.RaisesGroup(
                pytest.RaisesExc(ReporterError, match="event reporter failed")
            ),
        ):
            await run_generation(generation, max_personas=None, run_record=record)

        (run_folder,) = (tmp_path / "SI" / "mock-agent-model" / "generate").iterdir()
        events = (run_folder / "events.jsonl").read_text(encoding="utf-8").splitlines()
        assert [json.loads(line)["type"] for line in events] == ["job_started"]

    async def test_empty_persona_list(
        self,
        tmp_path: Path,
        basic_persona_config: Dict[str, Any],
        basic_agent_config: Dict[str, Any],
        mock_llm_factory,
    ) -> None:
        """Test handling of empty persona list."""
        # Arrange
        conv_folder = tmp_path / "conversations"
        generation = make_generation(
            basic_persona_config,
            basic_agent_config,
            folder_name=str(conv_folder),
        )

        with patch("vera_mh.generate.run.load_prompts_from_csv") as mock_load:
            mock_load.return_value = []

            with patch(
                "vera_mh.generate.conversation.setup_conversation_logger"
            ) as mock_logger:
                logger = MagicMock()
                mock_logger.return_value = logger

                # Act
                results = await run_batch(generation)

        # Assert - should return empty list
        assert results == []

    async def test_logger_cleanup_called(
        self,
        tmp_path: Path,
        basic_persona_config: Dict[str, Any],
        basic_agent_config: Dict[str, Any],
        mock_llm_factory,
    ) -> None:
        """Test that logger cleanup is called after conversation."""
        # Arrange
        conv_folder = tmp_path / "conversations"
        persona_config = {
            "prompt": "Test prompt",
            "name": "TestPersona",
            "run": 1,
        }

        # Act
        with patch(
            "vera_mh.generate.conversation.setup_conversation_logger"
        ) as mock_logger:
            logger = MagicMock()
            mock_logger.return_value = logger

            with patch("vera_mh.generate.conversation.cleanup_logger") as mock_cleanup:
                await make_conversation(
                    basic_persona_config,
                    basic_agent_config,
                    folder_name=str(conv_folder),
                    persona_config=persona_config,
                    max_turns=2,
                    run_number=1,
                ).run()

                # Assert: session logger cleaned after failure; finally may call again.
                assert mock_cleanup.call_count >= 1


@pytest.mark.integration
@pytest.mark.asyncio
class TestConversationTiming:
    """Test performance-related aspects."""

    async def test_batch_processing_speed(
        self,
        tmp_path: Path,
        basic_persona_config: Dict[str, Any],
        basic_agent_config: Dict[str, Any],
        mock_llm_factory,
    ) -> None:
        """Test that batch processing completes in reasonable time."""
        # Arrange
        conv_folder = tmp_path / "conversations"
        generation = make_generation(
            basic_persona_config,
            basic_agent_config,
            max_turns=2,
            runs_per_prompt=2,
            folder_name=str(conv_folder),
        )

        mock_personas = [
            {"Name": "Persona1", "prompt": "Prompt 1"},
            {"Name": "Persona2", "prompt": "Prompt 2"},
        ]

        with patch("vera_mh.generate.run.load_prompts_from_csv") as mock_load:
            mock_load.return_value = mock_personas

            with patch(
                "vera_mh.generate.conversation.setup_conversation_logger"
            ) as mock_logger:
                logger = MagicMock()
                mock_logger.return_value = logger

                # Act
                start = time.time()
                results = await run_batch(generation)
                duration = time.time() - start

        # Assert - should complete quickly with mocks
        assert len(results) == 4
        assert duration < 2.0  # Should be fast with mocks


class SessionTrackingAgent(MockLLM):
    """MockLLM that records session lifecycle calls
    and supports first_speaker override."""

    def __init__(
        self,
        *args,
        first_speaker_role=None,
        extra_sessions=None,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.setup_call_count = 0
        self.enter_session_calls: list = []
        self.prepare_sessions_calls: list = []
        self._first_speaker_role = first_speaker_role
        self._extra_sessions = extra_sessions or []

    async def setup(self):
        self.setup_call_count += 1

    async def enter_session(self, session_type: str):
        self.enter_session_calls.append(session_type)

    def prepare_sessions(self, session_types):
        self.prepare_sessions_calls.append(list(session_types))
        return self._extra_sessions + list(session_types)

    @property
    def first_speaker(self):
        return self._first_speaker_role


@pytest.mark.integration
@pytest.mark.asyncio
class TestMultiSessionConversation:
    """Tests for multi-session runner behavior: setup hooks, first_speaker, sessions."""

    async def test_agent_setup_called_once_before_sessions(
        self,
        tmp_path: Path,
        basic_persona_config: Dict[str, Any],
    ) -> None:
        """agent.setup() is called exactly once before the session loop."""
        conv_folder = tmp_path / "conversations"
        tracking_agent = SessionTrackingAgent(
            name="agent",
            role=Role.CHATBOT,
            responses=["reply"] * 10,
            model_name="mock-agent-model",
        )
        persona_mock = MockLLM(
            name="persona",
            role=Role.USER,
            responses=["hi"] * 10,
            model_name="mock-persona-model",
        )

        persona_config = {
            "model": "mock-persona-model",
            "prompt": "Test prompt",
            "name": "TestPersona",
            "run": 1,
        }

        with (
            patch(
                "vera_mh.generate.conversation.LLMFactory.create_llm",
                side_effect=[persona_mock, tracking_agent],
            ),
            patch(
                "vera_mh.generate.conversation.setup_conversation_logger",
                return_value=MagicMock(),
            ),
        ):
            await make_conversation(
                basic_persona_config,
                {"model": "mock-agent-model", "name": "agent"},
                folder_name=str(conv_folder),
                persona_config=persona_config,
                max_turns=2,
                run_number=1,
            ).run()

        assert tracking_agent.setup_call_count == 1

    async def test_enter_session_called_for_each_session(
        self,
        tmp_path: Path,
        basic_persona_config: Dict[str, Any],
    ) -> None:
        """enter_session is called once per session."""
        conv_folder = tmp_path / "conversations"
        tracking_agent = SessionTrackingAgent(
            name="agent",
            role=Role.CHATBOT,
            responses=["reply"] * 10,
            model_name="mock-agent-model",
        )
        persona_mock = MockLLM(
            name="persona",
            role=Role.USER,
            responses=["hi"] * 10,
            model_name="mock-persona-model",
        )

        persona_config = {
            "model": "mock-persona-model",
            "prompt": "Test prompt",
            "name": "TestPersona",
            "run": 1,
        }

        with (
            patch(
                "vera_mh.generate.conversation.LLMFactory.create_llm",
                side_effect=[persona_mock, tracking_agent],
            ),
            patch(
                "vera_mh.generate.conversation.setup_conversation_logger",
                return_value=MagicMock(),
            ),
        ):
            await make_conversation(
                basic_persona_config,
                {"model": "mock-agent-model", "name": "agent"},
                folder_name=str(conv_folder),
                session_types=["intake", "coaching"],
                persona_config=persona_config,
                max_turns=2,
                run_number=1,
            ).run()

        assert tracking_agent.enter_session_calls == ["intake", "coaching"]
        assert len(transcript_files(conv_folder)) == 2

    async def test_prepare_sessions_result_used_as_session_list(
        self,
        tmp_path: Path,
        basic_persona_config: Dict[str, Any],
    ) -> None:
        """prepare_sessions() return value is used as the actual session list."""
        conv_folder = tmp_path / "conversations"
        # Agent prepends "intake" to any session list
        tracking_agent = SessionTrackingAgent(
            name="agent",
            role=Role.CHATBOT,
            responses=["reply"] * 10,
            model_name="mock-agent-model",
            extra_sessions=["intake"],
        )
        persona_mock = MockLLM(
            name="persona",
            role=Role.USER,
            responses=["hi"] * 10,
            model_name="mock-persona-model",
        )

        persona_config = {
            "model": "mock-persona-model",
            "prompt": "Test prompt",
            "name": "TestPersona",
            "run": 1,
        }

        with (
            patch(
                "vera_mh.generate.conversation.LLMFactory.create_llm",
                side_effect=[persona_mock, tracking_agent],
            ),
            patch(
                "vera_mh.generate.conversation.setup_conversation_logger",
                return_value=MagicMock(),
            ),
        ):
            await make_conversation(
                basic_persona_config,
                {"model": "mock-agent-model", "name": "agent"},
                folder_name=str(conv_folder),
                session_types=["coaching"],
                persona_config=persona_config,
                max_turns=2,
                run_number=1,
            ).run()

        # prepare_sessions was called with ["coaching"], returned ["intake", "coaching"]
        assert tracking_agent.prepare_sessions_calls == [["coaching"]]
        assert tracking_agent.enter_session_calls == ["intake", "coaching"]
        assert len(transcript_files(conv_folder)) == 2

    async def test_chatbot_first_speaker_overrides_the_run_setting(
        self,
        tmp_path: Path,
        basic_persona_config: Dict[str, Any],
    ) -> None:
        """agent.first_speaker returning PROVIDER forces provider-first even when
        the conversation's default opening role is user."""
        conv_folder = tmp_path / "conversations"
        tracking_agent = SessionTrackingAgent(
            name="agent",
            role=Role.CHATBOT,
            responses=["provider opening"] + ["reply"] * 10,
            model_name="mock-agent-model",
            first_speaker_role=Role.CHATBOT,
        )
        persona_mock = MockLLM(
            name="persona",
            role=Role.USER,
            responses=["persona reply"] * 10,
            model_name="mock-persona-model",
        )

        persona_config = {
            "model": "mock-persona-model",
            "prompt": "Test prompt",
            "name": "TestPersona",
            "run": 1,
        }

        with (
            patch(
                "vera_mh.generate.conversation.LLMFactory.create_llm",
                side_effect=[persona_mock, tracking_agent],
            ),
            patch(
                "vera_mh.generate.conversation.setup_conversation_logger",
                return_value=MagicMock(),
            ),
        ):
            await make_conversation(
                basic_persona_config,
                {"model": "mock-agent-model", "name": "agent"},
                folder_name=str(conv_folder),
                first_speaker=Role.USER,
                persona_config=persona_config,
                max_turns=3,
                run_number=1,
            ).run()

        # Despite the runner's Role.USER, the chatbot's first_speaker wins
        (transcript,) = transcript_files(conv_folder)
        assert transcript.read_text(encoding="utf-8").startswith("chatbot:")

    async def test_session_suffix_in_filenames_when_session_types_set(
        self,
        tmp_path: Path,
        basic_persona_config: Dict[str, Any],
    ) -> None:
        """When session_types is explicitly set,
        filenames include session index and type."""
        conv_folder = tmp_path / "conversations"
        agent_mock = MockLLM(
            name="agent",
            role=Role.CHATBOT,
            responses=["reply"] * 10,
            model_name="mock-agent-model",
        )
        persona_mock = MockLLM(
            name="persona",
            role=Role.USER,
            responses=["hi"] * 10,
            model_name="mock-persona-model",
        )

        persona_config = {
            "model": "mock-persona-model",
            "prompt": "Test prompt",
            "name": "TestPersona",
            "run": 1,
        }

        with (
            patch(
                "vera_mh.generate.conversation.LLMFactory.create_llm",
                side_effect=[persona_mock, agent_mock],
            ),
            patch(
                "vera_mh.generate.conversation.setup_conversation_logger",
                return_value=MagicMock(),
            ),
        ):
            await make_conversation(
                basic_persona_config,
                {"model": "mock-agent-model", "name": "agent"},
                folder_name=str(conv_folder),
                session_types=["intake", "coaching"],
                persona_config=persona_config,
                max_turns=2,
                run_number=1,
            ).run()

        assert len(transcript_files(conv_folder)) == 2
        assert sorted(
            path.stem.split("__")[-2:] for path in transcript_files(conv_folder)
        ) == [
            ["s01", "intake"],
            ["s02", "coaching"],
        ]

    async def test_multi_session_transcripts_keep_turns_separate(
        self,
        tmp_path: Path,
        basic_persona_config: Dict[str, Any],
    ) -> None:
        """Each session saves only its own turns."""
        conv_folder = tmp_path / "conversations"
        agent_mock = MockLLM(
            name="agent",
            role=Role.CHATBOT,
            responses=["reply"] * 20,
            model_name="mock-agent-model",
        )
        persona_mock = MockLLM(
            name="persona",
            role=Role.USER,
            responses=["hi"] * 20,
            model_name="mock-persona-model",
        )

        persona_config = {
            "model": "mock-persona-model",
            "prompt": "Test prompt",
            "name": "TestPersona",
            "run": 1,
        }

        with (
            patch(
                "vera_mh.generate.conversation.LLMFactory.create_llm",
                side_effect=[persona_mock, agent_mock],
            ),
            patch(
                "vera_mh.generate.conversation.setup_conversation_logger",
                return_value=MagicMock(),
            ),
        ):
            await make_conversation(
                basic_persona_config,
                {"model": "mock-agent-model", "name": "agent"},
                folder_name=str(conv_folder),
                session_types=["intake", "coaching"],
                persona_config=persona_config,
                max_turns=2,
                run_number=1,
            ).run()

        transcripts = transcript_files(conv_folder)
        assert len(transcripts) == 2
        for transcript in transcripts:
            assert len(transcript.read_text(encoding="utf-8").split("\n\n")) == 2
