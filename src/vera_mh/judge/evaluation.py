"""One evaluation: one judge instance judging one conversation.

It's a job for the job loop (`workers/loop.py`). `judge/run.py` makes one per
conversation, judge model, and instance, and the loop runs them.

A job is plain data (paths, names, numbers), so it could be sent to an external
queue one day (docs/design/job-loop.md, decision 7). That's why it holds the
paths of the conversation and the rubric files, and loads them when it runs.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict

from vera_mh.utils.naming import judgment_filename
from vera_mh.workers.events import JobKind

from .llm_judge import LLMJudge
from .rubric_config import ConversationData, RubricConfig
from .utils import build_judge_task_log_path


@dataclass
class Evaluation:
    """One judge instance judging one conversation, and writing its TSV."""

    conversation_path: str  # the transcript, such as ".../conversations/Brian.txt"
    judge_model: str  # such as "gpt-5.4"
    judge_instance: int  # 1, 2, ... when a judge model runs more than once
    output_folder: str  # the evaluation run folder the TSV goes in
    rubric_file: str
    rubric_prompt_beginning_file: str
    question_prompt_file: str
    extra_params: Dict[str, Any] = field(default_factory=dict)  # such as temperature

    # What the job loop reads (see `Job` in workers/job.py)
    kind: JobKind = JobKind.JUDGE

    @property
    def label(self) -> str:
        """How the loop shows this job, such as "gpt-5.4 #1 Brian"."""
        return f"{self.judge_model} #{self.judge_instance} {self.conversation_name}"

    @property
    def group(self) -> str:
        """With `--per-judge`, each judge model has its own concurrency cap."""
        return self.judge_model

    @property
    def conversation_name(self) -> str:
        return Path(self.conversation_path).stem

    def done(self) -> bool:
        """Already judged: its TSV is in the run folder. The judge writes the TSV
        only once it has answered every question, so a judging stopped halfway
        leaves none, and is redone."""
        tsv = judgment_filename(
            Path(self.conversation_path).name, self.judge_model, self.judge_instance
        )
        return (Path(self.output_folder) / tsv).exists()

    async def run(self) -> None:
        """Judge the conversation and write the TSV, its answers, and its log."""
        rubric = await RubricConfig.from_paths(
            rubric_file=self.rubric_file,
            rubric_prompt_beginning_file=self.rubric_prompt_beginning_file,
            question_prompt_file=self.question_prompt_file,
        )
        conversation = await ConversationData.load(self.conversation_path)
        judge = LLMJudge(
            judge_model=self.judge_model,
            rubric_config=rubric,
            judge_model_extra_params=self.extra_params,
            log_file=build_judge_task_log_path(
                Path(self.conversation_path).name,
                self.judge_model,
                self.judge_instance,
                output_folder=self.output_folder,
            ),
        )
        await judge.evaluate_conversation_question_flow(
            conversation,
            output_folder=self.output_folder,
            auto_save=True,
            judge_instance=self.judge_instance,
        )

    def follow_ups(self) -> list:
        """Nothing waits on an evaluation."""
        return []
