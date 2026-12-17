"""Generate and judge on one job loop, so judging starts as conversations finish.

`vera pipeline` used to generate every conversation, then judge them all. Here
both stages share one loop (`run_stages` in `vera_mh/run.py`): as soon as a
conversation's transcripts are saved, its evaluations join the queue, under
judging's own cap, while other conversations are still being generated.

Generation and judging never import each other (an import-linter contract in
pyproject.toml enforces it), so the link between them lives here: each
`Conversation` job is wrapped in a `JudgedConversation`, whose follow-ups are
that conversation's evaluations.

Example: two personas, one judge model with two instances. Brian's
conversation finishes first, so its two evaluations start while Abigail's
conversation is still running:

    generate  Brian run 1       done
    judge     Brian  judge i1   started   <- before Abigail is done
    judge     Brian  judge i2   started
    generate  Abigail run 1     done
    judge     Abigail judge i1  started
    ...
"""

from __future__ import annotations

from dataclasses import dataclass

from vera_mh.generate.conversation import Conversation
from vera_mh.generate.run import GenerationStage
from vera_mh.judge.run import EvaluationPlan, JudgingStage
from vera_mh.run import run_stages
from vera_mh.workers.events import JobKind
from vera_mh.workers.job import Job, Outcome


@dataclass(kw_only=True)
class JudgedConversation:
    """A `Conversation` job whose follow-ups are its evaluations.

    It runs, skips, and reports exactly like the conversation it wraps. Only
    `follow_ups` differs: once the conversation is saved (this run, or already
    on disk when resuming), it returns one evaluation per transcript, judge
    model, and instance. The loop calls `follow_ups` only after a job succeeds
    or is skipped, and a conversation saves its transcripts only when every
    session succeeds, so a failed conversation queues nothing to judge.
    """

    conversation: Conversation
    plan: EvaluationPlan  # how to judge each of its transcripts

    @property
    def kind(self) -> JobKind:
        return self.conversation.kind

    @property
    def label(self) -> str:
        return self.conversation.label

    @property
    def group(self) -> str:
        return self.conversation.group

    def done(self) -> bool:
        return self.conversation.done()

    async def run(self) -> None:
        await self.conversation.run()

    def follow_ups(self) -> list[Job]:
        """Evaluations for every transcript this conversation saved."""
        return [
            evaluation
            for transcript in self.conversation.transcript_paths()
            for evaluation in self.plan.evaluations_for(transcript)
        ]


@dataclass(kw_only=True)
class JudgedGenerationStage:
    """The generation stage of a pipeline: its conversations, each wrapped so
    it queues its own evaluations when it finishes.

    Same kind, cap, and folder as the `GenerationStage` it comes from. Like
    that stage, it has nothing to do once every job has ended.
    """

    max_concurrent: int | None  # conversations running at once; None: no limit
    folder: str  # the generation run folder, which holds its events.jsonl
    conversations: list[JudgedConversation]
    kind: JobKind = JobKind.GENERATE
    cap_per_group: bool = False

    def jobs(self) -> list[Job]:
        return list(self.conversations)

    def finish(self, outcomes: list[Outcome]) -> None:
        """Nothing to do: transcripts are already saved by their jobs."""


async def generate_and_judge(
    generation: GenerationStage, judging: JudgingStage
) -> list[Outcome]:
    """Run generation and judging on one loop, then finish both stages.

    `judging` must come from `prepare_judging(..., transcripts_ready=False)`:
    its folder and record exist, but it has no evaluations yet. Each
    conversation adds its own as it finishes. After the loop drains,
    `judging.finish` writes `results.csv` from every evaluation on disk.

    Returns every job's outcome, generation and judging alike.
    """
    judged_generation = JudgedGenerationStage(
        max_concurrent=generation.max_concurrent,
        folder=generation.folder,
        conversations=[
            JudgedConversation(conversation=conversation, plan=judging.plan)
            for conversation in generation.conversations
        ],
    )
    return await run_stages([judged_generation, judging])
