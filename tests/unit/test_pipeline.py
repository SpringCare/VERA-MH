"""`vera_mh.pipeline`: a generated conversation queues its own evaluations, and
generation fails loudly only when it produced nothing at all."""

from pathlib import Path

import pytest

from vera_mh.generate.conversation import Conversation
from vera_mh.generate.run import GenerationFailed, check_some_conversation_generated
from vera_mh.judge.evaluation import Evaluation
from vera_mh.judge.run import EvaluationPlan
from vera_mh.pipeline import JudgedConversation
from vera_mh.utils.naming import TranscriptName, transcript_filename
from vera_mh.workers.events import JobKind
from vera_mh.workers.job import Outcome, Status


def _conversation(transcripts_dir: Path) -> Conversation:
    return Conversation(
        persona_name="Ann",
        persona_prompt="Play Ann.",
        run_number=1,
        user_model_config={"model": "mock-user"},
        chatbot_model_config={"model": "mock-chatbot"},
        max_turns=2,
        max_total_words=None,
        first_speaker="chatbot",
        session_types=["intake", "coaching"],
        target="SI",
        run_id="run",
        transcripts_dir=str(transcripts_dir),
        resume=False,
    )


def _plan(output_folder: Path) -> EvaluationPlan:
    return EvaluationPlan(
        judge_models={"judge-a": 2, "judge-b": 1},
        output_folder=str(output_folder),
        rubric_file="rubric.tsv",
        rubric_prompt_beginning_file="beginning.txt",
        question_prompt_file="question.txt",
        extra_params={},
    )


def _save_session(folder: Path, index: int, session_type: str) -> Path:
    name = TranscriptName(
        "Ann", 1, "mock-chatbot", "mock-user", "SI", "run", index, session_type
    )
    path = folder / transcript_filename(name)
    path.touch()
    return path


def test_a_saved_conversation_queues_one_evaluation_per_transcript_and_judge(
    tmp_path: Path,
) -> None:
    transcripts = tmp_path / "conversations"
    transcripts.mkdir()
    # Saved out of order on purpose: evaluations follow the session order.
    coaching = _save_session(transcripts, 2, "coaching")
    intake = _save_session(transcripts, 1, "intake")
    job = JudgedConversation(
        conversation=_conversation(transcripts), plan=_plan(tmp_path / "eval")
    )

    follow_ups = job.follow_ups()

    assert all(isinstance(evaluation, Evaluation) for evaluation in follow_ups)
    assert [
        (Path(e.conversation_path), e.judge_model, e.judge_instance)
        for e in follow_ups
        if isinstance(e, Evaluation)
    ] == [
        (intake, "judge-a", 1),
        (intake, "judge-a", 2),
        (intake, "judge-b", 1),
        (coaching, "judge-a", 1),
        (coaching, "judge-a", 2),
        (coaching, "judge-b", 1),
    ]
    # It runs and reports as the conversation it wraps.
    assert job.kind == JobKind.GENERATE
    assert job.label == "mock-user Ann run 1"


def test_an_unsaved_conversation_queues_nothing(tmp_path: Path) -> None:
    job = JudgedConversation(
        conversation=_conversation(tmp_path / "conversations"),
        plan=_plan(tmp_path / "eval"),
    )
    assert job.follow_ups() == []


def _outcomes(tmp_path: Path, *statuses: Status) -> list[Outcome]:
    job = _conversation(tmp_path)
    return [Outcome(job, status) for status in statuses]


def test_generation_fails_when_every_conversation_failed(tmp_path: Path) -> None:
    with pytest.raises(GenerationFailed, match="all 2 failed"):
        check_some_conversation_generated(
            _outcomes(tmp_path, Status.FAILED, Status.FAILED), str(tmp_path)
        )


@pytest.mark.parametrize(
    "statuses",
    [
        (Status.FAILED, Status.FINISHED),  # partial: judge what exists
        (Status.SKIPPED, Status.SKIPPED),  # resumed with everything saved
        (),  # no jobs at all
    ],
)
def test_generation_succeeds_when_anything_was_generated_or_saved(
    tmp_path: Path, statuses: tuple[Status, ...]
) -> None:
    check_some_conversation_generated(_outcomes(tmp_path, *statuses), str(tmp_path))
