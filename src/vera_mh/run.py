"""Run the stages of one `vera` run on a single job loop.

The pipeline is the complete case: generate, then judge, then score. `vera
generate` and `vera judge` are the same run with fewer stages. Whatever the
stages, one function owns the run's one `JobLoop` (`workers/loop.py`): it asks
each stage for its first jobs, runs them all under the caps the stages set, and
then lets each stage finish (judging writes `results.csv`, say). The CLI never
calls the loop; stages never create one.

`vera generate` runs one `GenerationStage` per user model, one after another,
and `vera judge` runs one `JudgingStage`. `vera pipeline` still runs them in
sequence; submitting both stages to a single loop comes next. See
docs/design/job-loop.md.
"""

from __future__ import annotations

from pathlib import Path
from typing import Protocol, Sequence

from vera_mh.utils.debug import is_debug
from vera_mh.utils.naming import EVENTS_FILE
from vera_mh.workers.events import JobKind, Reporter
from vera_mh.workers.job import Job, Outcome
from vera_mh.workers.loop import JobLoop
from vera_mh.workers.reporters import EventsFileReporter, PlainLineReporter


class Stage(Protocol):
    """One stage of a run, such as judging: its jobs, and what it does once
    they're all done.

    Judging, for example, with `-j gpt-5.4:2 --max-concurrent 10 --per-judge`
    over 100 conversations:

        kind            JobKind.JUDGE
        max_concurrent  10, applied to each judge model (cap_per_group=True)
        folder          ".../evaluations/j_gpt-5.4x2_..."
        jobs()          200 LLMJudge jobs: 100 conversations x 2 instances
        finish()        writes results.csv and answers.tsv from the TSVs
    """

    kind: JobKind  # its jobs' kind, whose cap it sets; also names the stage
    max_concurrent: int | None  # that cap, such as 10; None or 0 is no limit
    cap_per_group: bool  # True: the cap applies to each judge model on its own
    folder: str  # where the stage writes, and its `events.jsonl`

    def jobs(self) -> list[Job]:
        """The stage's first jobs. Their follow-ups come from the jobs."""
        ...

    def finish(self, outcomes: list[Outcome]) -> None:
        """Run once every job of the run has ended, such as writing
        `results.csv` from the evaluations on disk."""
        ...


async def run_stages(stages: Sequence[Stage]) -> list[Outcome]:
    """Run every stage's jobs on one loop, then finish each stage, in order.

    Returns every job's outcome, from all stages.
    """
    # One stage per kind: a kind has one cap, so two stages of the same kind
    # would fight over it, and the last one would win.
    kinds = [stage.kind for stage in stages]
    if len(set(kinds)) < len(kinds):
        raise ValueError(f"Two stages have the same job kind: {'+'.join(kinds)}")

    reporters: list[Reporter] = [PlainLineReporter(verbose=is_debug())]
    # One `events.jsonl` per folder, holding the events of the stages that
    # write there: the generation folder gets generation events, and the
    # evaluation folder judging events. Two stages sharing a folder share one
    # file, so no event is written twice.
    kinds_by_folder: dict[Path, set[JobKind]] = {}
    for stage in stages:
        kinds_by_folder.setdefault(Path(stage.folder), set()).add(stage.kind)
    reporters += [
        EventsFileReporter(folder / EVENTS_FILE, kinds=kinds)
        for folder, kinds in kinds_by_folder.items()
    ]
    loop = JobLoop(
        {stage.kind: stage.max_concurrent for stage in stages},
        cap_per_group={stage.kind for stage in stages if stage.cap_per_group},
        reporters=reporters,
        stage="+".join(stage.kind for stage in stages),
    )
    for stage in stages:
        for job in stage.jobs():
            loop.submit(job)
    outcomes = await loop.run()
    for stage in stages:
        stage.finish(outcomes)
    return outcomes
