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
from vera_mh.generate.conversation import Conversation, ConversationFailed
from vera_mh.generate.conversation_simulator import ConversationSimulator
from vera_mh.generate.run import run_generation, run_generation_for_user_model
from vera_mh.generate.transcripts import _resolve_persona_safe_from_stem
from vera_mh.llm_clients.llm_interface import LLMGenerationFailed
from vera_mh.utils.config_schema import GenerationConfig, ModelSpec
from vera_mh.utils.conversation_layout import resolve_conversation_input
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
    conversation_index: int,
    run_number: int,
    first_speaker: Role = Role.USER,
    session_types: list[str] | None = None,
) -> Conversation:
    transcripts_dir, _, _ = resolve_conversation_input(folder_name)
    return Conversation(
        persona_name=persona_config["name"],
        persona_names=[persona_config["name"]],
        persona_prompt=persona_config["prompt"],
        run_number=run_number,
        conversation_index=conversation_index,
        user_model_config=user_model_config,
        chatbot_model_config=chatbot_model_config,
        max_turns=max_turns,
        max_total_words=None,
        first_speaker=first_speaker.value,
        session_types=session_types,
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


async def run_batch(
    generation: GenerationConfig, *, resume: bool = False
) -> list[Outcome]:
    """Run jobs in the generation folder chosen by the test."""
    Path(generation.output).mkdir(parents=True, exist_ok=True)
    return await run_generation_for_user_model(
        generation,
        generation.user[0],
        generation.output,
        max_personas=None,
        resume=resume,
    )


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
                conversation_index=1,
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
                conversation_index=1,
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
        # Arrange
        conv_folder = tmp_path / "conversations"
        log_folder = tmp_path / "logging"
        run_id = "test_run_001"

        persona_config = {
            "prompt": "Test persona prompt",
            "name": "TestPersona",
            "run": 1,
        }

        # Act - patch setup_conversation_logger to use tmp_path
        with patch(
            "vera_mh.generate.conversation.setup_conversation_logger"
        ) as mock_logger:
            logger = logging.getLogger("test_conversation")
            logger.handlers.clear()
            os.makedirs(log_folder / run_id, exist_ok=True)
            handler = logging.FileHandler(log_folder / run_id / "test.log", mode="w")
            logger.addHandler(handler)
            mock_logger.return_value = logger

            result = await make_conversation(
                basic_persona_config,
                basic_agent_config,
                folder_name=str(conv_folder),
                persona_config=persona_config,
                max_turns=4,
                conversation_index=1,
                run_number=1,
            ).run()

        # Assert - verify result structure
        assert result["index"] == 1
        assert result["llm1_model"] == "mock-persona-model"
        assert result["llm1_prompt"] == "TestPersona"
        assert result["run_number"] == 1
        assert len(result["sessions"]) == 1
        assert result["sessions"][0]["turns"] == 4
        assert result["duration"] > 0
        assert len(result["sessions"][0]["conversation"]) == 4
        assert Path(result["sessions"][0]["filename"]).exists()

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

            result = await make_conversation(
                basic_persona_config,
                basic_agent_config,
                folder_name=str(conv_folder),
                first_speaker=Role.CHATBOT,
                persona_config=persona_config,
                max_turns=3,
                conversation_index=1,
                run_number=1,
            ).run()

        conv = result["sessions"][0]["conversation"]
        assert len(conv) == 3
        assert conv[0]["speaker"] == "chatbot"
        assert conv[-1]["speaker"] == "chatbot"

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
                conversation_index=1,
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

            result = await make_conversation(
                persona_model_config,
                basic_agent_config,
                folder_name=str(conv_folder),
                persona_config=persona_config,
                max_turns=2,
                conversation_index=1,
                run_number=2,
            ).run()

        # Assert - verify filename format
        filename = Path(result["sessions"][0]["filename"]).name
        # Should contain: tag_personaname_modelshort_runN
        assert "Persona" in filename
        assert "claude-3-opus-20240229" in filename
        assert "run2" in filename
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
                responses=["Hello", "Goodbye, I'm done now"],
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
                result = await make_conversation(
                    basic_persona_config,
                    basic_agent_config,
                    folder_name=str(conv_folder),
                    persona_config=persona_config,
                    max_turns=10,
                    conversation_index=1,
                    run_number=1,
                ).run()

        assert "early_termination" in result["sessions"][0]

    async def test_conversation_metadata_completeness(
        self,
        tmp_path: Path,
        basic_persona_config: Dict[str, Any],
        basic_agent_config: Dict[str, Any],
        mock_llm_factory,
    ) -> None:
        """Test that all metadata fields are present in result."""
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

            result = await make_conversation(
                basic_persona_config,
                basic_agent_config,
                folder_name=str(conv_folder),
                persona_config=persona_config,
                max_turns=2,
                conversation_index=5,
                run_number=3,
            ).run()

        # Assert - verify all required metadata fields
        required_fields = [
            "index",
            "llm1_model",
            "llm1_prompt",
            "run_number",
            "sessions",
            "duration",
            "skipped",
        ]

        for field in required_fields:
            assert field in result, f"Missing field: {field}"

        assert isinstance(result["sessions"], list)
        assert len(result["sessions"]) == 1
        assert isinstance(result["sessions"][0]["turns"], int)
        assert isinstance(result["sessions"][0]["conversation"], list)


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
        paths = list((conv_folder / "conversations").glob("*.txt"))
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

    async def test_conversation_index_increments(
        self,
        tmp_path: Path,
        basic_persona_config: Dict[str, Any],
        basic_agent_config: Dict[str, Any],
        mock_llm_factory,
    ) -> None:
        """Test that conversation indices increment correctly."""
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
                results = await run_batch(generation)

        # Assert - indices should be 1, 2, 3, 4
        indices = sorted(
            result.job.conversation_index
            for result in results
            if isinstance(result.job, Conversation)
        )
        assert indices == [1, 2, 3, 4]

    async def test_resume_parses_only_candidate_persona_runs(
        self,
        tmp_path: Path,
        basic_persona_config: Dict[str, Any],
        basic_agent_config: Dict[str, Any],
        mock_llm_factory,
    ) -> None:
        """Resume skips saved work and avoids resolving unrelated persona stems."""
        conv_folder = tmp_path / "conversations"
        conv_folder.mkdir(parents=True, exist_ok=True)
        # Existing transcript for Persona1 run1
        (conv_folder / "abc123_Persona1_mock-persona-model_run01.txt").write_text(
            "user: hi\n\nchatbot: hello\n", encoding="utf-8"
        )

        (conv_folder / "abc123_Persona1_mock-persona-model_run10.txt").touch()
        (conv_folder / "abc123_Unrelated_mock-persona-model_run1.txt").touch()

        generation = make_generation(
            basic_persona_config,
            basic_agent_config,
            max_turns=2,
            runs_per_prompt=2,
            folder_name=str(conv_folder),
        )
        mock_personas = [{"Name": "Persona1", "prompt": "Prompt 1"}]

        with (
            patch(
                "vera_mh.generate.run.load_prompts_from_csv", return_value=mock_personas
            ),
            patch(
                "vera_mh.generate.transcripts._resolve_persona_safe_from_stem",
                wraps=_resolve_persona_safe_from_stem,
            ) as resolve_persona,
        ):
            results = await run_batch(generation, resume=True)

        assert {call.args[0] for call in resolve_persona.call_args_list} == {
            "Persona1_mock-persona-model"
        }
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

        files = list((Path(new_folder) / "conversations").glob("*.txt"))
        assert len(files) == 2
        assert len(list(conv_folder.glob("*.txt"))) == 1

    async def test_resume_mode_skips_existing_persona_with_underscore_name(
        self,
        tmp_path: Path,
        basic_persona_config: Dict[str, Any],
        basic_agent_config: Dict[str, Any],
        mock_llm_factory,
    ) -> None:
        """Resume matching handles persona names that include underscores."""
        conv_folder = tmp_path / "conversations"
        conv_folder.mkdir(parents=True, exist_ok=True)
        # Simulates: "Mary Jane" -> "Mary_Jane" and model short like g5.2
        (conv_folder / "707d63_Mary_Jane_mock-persona-model_run1.txt").write_text(
            "user: hi\n\nchatbot: hello\n", encoding="utf-8"
        )

        generation = make_generation(
            basic_persona_config,
            basic_agent_config,
            max_turns=2,
            runs_per_prompt=1,
            folder_name=str(conv_folder),
        )
        mock_personas = [{"Name": "Mary Jane", "prompt": "Prompt 1"}]

        with patch("vera_mh.generate.run.load_prompts_from_csv") as mock_load:
            mock_load.return_value = mock_personas
            with patch(
                "vera_mh.generate.conversation.setup_conversation_logger"
            ) as mock_logger:
                mock_logger.return_value = MagicMock()
                results = await run_batch(generation, resume=True)

        assert len(results) == 1
        assert results[0].status is Status.SKIPPED

    async def test_resume_mode_skips_when_model_short_has_underscores(
        self,
        tmp_path: Path,
        basic_persona_config: Dict[str, Any],
        basic_agent_config: Dict[str, Any],
        mock_llm_factory,
    ) -> None:
        """Resume resolves persona when model_short contains underscores."""
        conv_folder = tmp_path / "conversations"
        conv_folder.mkdir(parents=True, exist_ok=True)
        (conv_folder / "abc123_Persona1_gpt_4_turbo_run1.txt").write_text(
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
                results = await run_batch(generation, resume=True)

        assert len(results) == 2
        assert sum(result.status is Status.SKIPPED for result in results) == 1
        assert sum(result.status is Status.FINISHED for result in results) == 1

    async def test_resume_mode_skips_multi_session_transcripts(
        self,
        tmp_path: Path,
        basic_persona_config: Dict[str, Any],
        basic_agent_config: Dict[str, Any],
        mock_llm_factory,
    ) -> None:
        """Resume recognizes *_runN_s{i}_{session_type}.txt transcript names."""
        conv_folder = tmp_path / "conversations"
        conv_folder.mkdir(parents=True, exist_ok=True)
        intake = conv_folder / "abc123_Persona1_mock-persona-model_run1_s1_intake.txt"
        coaching = (
            conv_folder / "def456_Persona1_mock-persona-model_run1_s2_coaching.txt"
        )
        intake.write_text("user: hi\n\nchatbot: hello\n", encoding="utf-8")
        coaching.write_text("user: hi\n\nchatbot: hello\n", encoding="utf-8")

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

    async def test_resume_mode_runs_remaining_multi_session_only(
        self,
        tmp_path: Path,
        basic_persona_config: Dict[str, Any],
        mock_llm_factory,
    ) -> None:
        """Resume skips only transcripts belonging to the matching persona."""
        conv_folder = tmp_path / "conversations"
        conv_folder.mkdir(parents=True, exist_ok=True)
        intake_path = conv_folder / "abc123_Ann_mock-persona-model_run1_s1_intake.txt"
        intake_path.write_text("user: hi\n\nchatbot: hello\n", encoding="utf-8")

        other_session = (
            conv_folder / "dec456_Ann_Marie_mock-persona-model_run1_s2_coaching.txt"
        )
        other_session.write_text("user: other persona\n", encoding="utf-8")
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

        assert len(results) == 2
        assert all(result.status is Status.FINISHED for result in results)
        assert list(
            conv_folder.glob("*_Ann_mock-persona-model_run1_s1_intake.txt")
        ) == [intake_path]
        assert (
            len(list(conv_folder.glob("*_Ann_mock-persona-model_run1_s2_coaching.txt")))
            == 1
        )
        assert (
            len(
                list(
                    conv_folder.glob(
                        "*_Ann_Marie_mock-persona-model_run1_s1_intake.txt"
                    )
                )
            )
            == 1
        )
        assert list(
            conv_folder.glob("*_Ann_Marie_mock-persona-model_run1_s2_coaching.txt")
        ) == [other_session]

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
                conversation_index=1,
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
            conversation_index=1,
            run_number=1,
        )
        second = replace(first, conversation_index=2, run_number=2)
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
        transcripts = folder / "conversations"
        assert len(list(transcripts.glob("*.txt"))) == 2
        assert len(list((transcripts / "logs").glob("*.log"))) == 2
        assert list(folder.glob("*.txt")) == []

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
        txt_files = list((conv_folder / "conversations").glob("*.txt"))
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
        filenames = list((conv_folder / "conversations").glob("*.txt"))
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

                with pytest.raises(
                    ConversationFailed, match="Simulated API error"
                ) as caught:
                    await make_conversation(
                        basic_persona_config,
                        basic_agent_config,
                        folder_name=str(conv_folder),
                        persona_config=persona_config,
                        max_turns=2,
                        conversation_index=1,
                        run_number=1,
                    ).run()

                assert caught.value.result["skipped"] is True
                assert list((conv_folder / "conversations").glob("*.txt")) == []

    async def test_loop_records_a_failure_and_finishes_the_other_conversation(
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
        assert isinstance(failed_job.error, ConversationFailed)
        result = failed_job.error.result

        assert result["skip_reason"] == "error"
        assert result["error"] == "second session failed"
        assert result["duration"] > 0
        completed, failed = result["sessions"]
        assert completed["session_type"] == "intake"
        assert completed["skipped"] is False
        assert Path(completed["filename"]).is_file()
        assert failed["session_type"] == "coaching"
        assert failed["skipped"] is True
        assert failed["filename"] is None
        assert failed["error"] == "second session failed"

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

        (run_folder,) = tmp_path.iterdir()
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
                    conversation_index=1,
                    run_number=1,
                ).run()

                # Assert: session logger cleaned after failure; finally may call again.
                assert mock_cleanup.call_count >= 1


@pytest.mark.integration
@pytest.mark.asyncio
class TestConversationTiming:
    """Test performance-related aspects."""

    async def test_duration_tracking(
        self,
        tmp_path: Path,
        basic_persona_config: Dict[str, Any],
        basic_agent_config: Dict[str, Any],
        mock_llm_factory,
    ) -> None:
        """Test that conversation duration is tracked accurately."""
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

            start = time.time()
            result = await make_conversation(
                basic_persona_config,
                basic_agent_config,
                folder_name=str(conv_folder),
                persona_config=persona_config,
                max_turns=2,
                conversation_index=1,
                run_number=1,
            ).run()
            end = time.time()

        # Assert
        assert result["duration"] > 0
        assert result["duration"] < (end - start) + 0.1  # Allow small margin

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
                conversation_index=1,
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
            result = await make_conversation(
                basic_persona_config,
                {"model": "mock-agent-model", "name": "agent"},
                folder_name=str(conv_folder),
                session_types=["intake", "coaching"],
                persona_config=persona_config,
                max_turns=2,
                conversation_index=1,
                run_number=1,
            ).run()

        assert tracking_agent.enter_session_calls == ["intake", "coaching"]
        assert len(result["sessions"]) == 2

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
            result = await make_conversation(
                basic_persona_config,
                {"model": "mock-agent-model", "name": "agent"},
                folder_name=str(conv_folder),
                session_types=["coaching"],
                persona_config=persona_config,
                max_turns=2,
                conversation_index=1,
                run_number=1,
            ).run()

        # prepare_sessions was called with ["coaching"], returned ["intake", "coaching"]
        assert tracking_agent.prepare_sessions_calls == [["coaching"]]
        assert tracking_agent.enter_session_calls == ["intake", "coaching"]
        assert len(result["sessions"]) == 2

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
            result = await make_conversation(
                basic_persona_config,
                {"model": "mock-agent-model", "name": "agent"},
                folder_name=str(conv_folder),
                first_speaker=Role.USER,
                persona_config=persona_config,
                max_turns=3,
                conversation_index=1,
                run_number=1,
            ).run()

        # Despite the runner's Role.USER, the chatbot's first_speaker wins
        assert result["sessions"][0]["conversation"][0]["speaker"] == "chatbot"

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
            result = await make_conversation(
                basic_persona_config,
                {"model": "mock-agent-model", "name": "agent"},
                folder_name=str(conv_folder),
                session_types=["intake", "coaching"],
                persona_config=persona_config,
                max_turns=2,
                conversation_index=1,
                run_number=1,
            ).run()

        assert len(result["sessions"]) == 2
        assert "1_intake" in result["sessions"][0]["filename"]
        assert "2_coaching" in result["sessions"][1]["filename"]
        assert "conversation" not in result

    async def test_multi_session_results_kept_separate(
        self,
        tmp_path: Path,
        basic_persona_config: Dict[str, Any],
    ) -> None:
        """Each session has its own turns and transcript;
        job-level list is not merged."""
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
            result = await make_conversation(
                basic_persona_config,
                {"model": "mock-agent-model", "name": "agent"},
                folder_name=str(conv_folder),
                session_types=["intake", "coaching"],
                persona_config=persona_config,
                max_turns=2,
                conversation_index=1,
                run_number=1,
            ).run()

        assert len(result["sessions"]) == 2
        assert "turns" not in result
        for session in result["sessions"]:
            assert session["turns"] > 0
            assert len(session["conversation"]) == session["turns"]
