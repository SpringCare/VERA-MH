"""`run_stages`: one loop runs every stage's jobs, under the caps the stages
set, and each stage finishes once all of them have ended."""

from __future__ import annotations

import asyncio
import json
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import pytest

from vera_mh.run import run_stages
from vera_mh.workers.events import JobKind
from vera_mh.workers.job import Job, Outcome


@dataclass
class Job_:
    """A job that records how many of its kind (and group) run at once."""

    label: str
    kind: JobKind
    running: Counter
    peak: Counter
    group: str = ""
    next_jobs: list[Job] = field(default_factory=list)

    def done(self) -> bool:
        return False

    async def run(self) -> None:
        keys = [self.kind, f"{self.kind} {self.group}"]
        for key in keys:
            self.running[key] += 1
            self.peak[key] = max(self.peak[key], self.running[key])
        await asyncio.sleep(0.02)
        for key in keys:
            self.running[key] -= 1

    def follow_ups(self) -> list[Job]:
        return list(self.next_jobs)


@dataclass
class FakeStage:
    kind: JobKind
    folder: str
    first_jobs: list[Job]
    max_concurrent: int | None = None
    cap_per_group: bool = False
    finished_with: list[list[Outcome]] = field(default_factory=list)

    def jobs(self) -> list[Job]:
        return list(self.first_jobs)

    def finish(self, outcomes: list[Outcome]) -> None:
        self.finished_with.append(outcomes)


def _jobs(kind: JobKind, count: int, running, peak, groups=("",)) -> list[Job]:
    return [
        Job_(f"{kind} {i}", kind, running, peak, group=groups[i % len(groups)])
        for i in range(count)
    ]


async def test_every_stage_runs_on_one_loop_under_its_own_cap(tmp_path: Path):
    running, peak = Counter(), Counter()
    generate = FakeStage(
        JobKind.GENERATE,
        str(tmp_path),
        _jobs(JobKind.GENERATE, 4, running, peak),
        max_concurrent=1,
    )
    judge = FakeStage(
        JobKind.JUDGE,
        str(tmp_path),
        _jobs(JobKind.JUDGE, 4, running, peak),
        max_concurrent=2,
    )

    outcomes = await run_stages([generate, judge])

    assert len(outcomes) == 8
    assert peak["generate"] == 1
    assert peak["judge"] == 2


async def test_a_stage_can_cap_each_group_on_its_own(tmp_path: Path):
    running, peak = Counter(), Counter()
    judge = FakeStage(
        JobKind.JUDGE,
        str(tmp_path),
        _jobs(JobKind.JUDGE, 6, running, peak, groups=("a", "b")),
        max_concurrent=1,
        cap_per_group=True,
    )

    await run_stages([judge])

    assert peak["judge a"] == 1
    assert peak["judge b"] == 1
    assert peak["judge"] == 2


async def test_each_stage_finishes_once_after_every_job_including_follow_ups(
    tmp_path: Path,
):
    """A stage with no first jobs of its own still caps and finishes the jobs
    another stage hands on, as judging will for generation's conversations."""
    running, peak = Counter(), Counter()
    evaluations = _jobs(JobKind.JUDGE, 3, running, peak)
    session = Job_("session", JobKind.GENERATE, running, peak, next_jobs=evaluations)
    generate = FakeStage(JobKind.GENERATE, str(tmp_path), [session])
    judge = FakeStage(JobKind.JUDGE, str(tmp_path), [], max_concurrent=1)

    await run_stages([generate, judge])

    assert peak["judge"] == 1
    for stage in (generate, judge):
        (outcomes,) = stage.finished_with
        assert len(outcomes) == 4


async def test_events_go_to_the_terminal_and_each_stage_folder(tmp_path: Path, capsys):
    running, peak = Counter(), Counter()
    judge = FakeStage(
        JobKind.JUDGE,
        str(tmp_path),
        _jobs(JobKind.JUDGE, 2, running, peak),
    )

    await run_stages([judge])

    events = [
        json.loads(line)
        for line in (tmp_path / "events.jsonl").read_text().splitlines()
    ]
    assert [e["type"] for e in events].count("job_finished") == 2
    assert events[-1]["type"] == "stage_finished"
    assert events[-1]["stage"] == "judge"
    assert "judge finished: 2 done, 0 failed, 0 skipped" in capsys.readouterr().out


async def test_stages_sharing_a_folder_write_each_event_to_it_once(tmp_path: Path):
    running, peak = Counter(), Counter()
    generate = FakeStage(
        JobKind.GENERATE, str(tmp_path), _jobs(JobKind.GENERATE, 1, running, peak)
    )
    judge = FakeStage(
        JobKind.JUDGE, str(tmp_path), _jobs(JobKind.JUDGE, 1, running, peak)
    )

    await run_stages([generate, judge])

    lines = (tmp_path / "events.jsonl").read_text().splitlines()
    types = [json.loads(line)["type"] for line in lines]
    assert types.count("job_finished") == 2
    assert types.count("stage_finished") == 1


async def test_two_stages_of_the_same_kind_are_refused(tmp_path: Path):
    judge_a = FakeStage(JobKind.JUDGE, str(tmp_path), [])
    judge_b = FakeStage(JobKind.JUDGE, str(tmp_path), [])

    with pytest.raises(ValueError, match="same job kind: judge\\+judge"):
        await run_stages([judge_a, judge_b])


# What we want: generation and judging, faked, as `vera run` will run them.
# Each session writes a conversation and hands it to judging, which writes one
# evaluation per conversation; judging then writes results.csv from them.


@dataclass
class FakeSession:
    """Generation's job: write one conversation, then hand it to judging."""

    label: str  # the persona, such as "Brian"
    conversations: Path
    evaluations: Path
    kind: JobKind = JobKind.GENERATE
    group: str = ""

    @property
    def conversation(self) -> Path:
        return self.conversations / f"{self.label}.txt"

    def done(self) -> bool:
        return self.conversation.exists()

    async def run(self) -> None:
        await asyncio.sleep(0.01)
        self.conversation.write_text(f"user: hi, I'm {self.label}\n")

    def follow_ups(self) -> list[Job]:
        return [FakeEvaluation(self.conversation, self.evaluations)]


@dataclass
class FakeEvaluation:
    """Judging's job: judge one conversation, writing its evaluation."""

    conversation: Path
    evaluations: Path
    kind: JobKind = JobKind.JUDGE
    group: str = ""
    label: str = field(init=False)  # the persona, from the conversation's name

    def __post_init__(self) -> None:
        self.label = self.conversation.stem

    @property
    def evaluation(self) -> Path:
        return self.evaluations / f"{self.conversation.stem}.tsv"

    def done(self) -> bool:
        return self.evaluation.exists()

    async def run(self) -> None:
        await asyncio.sleep(0.01)
        self.conversation.read_text()  # the conversation must exist by now
        self.evaluation.write_text(f"{self.conversation.stem}\tBest Practice\n")

    def follow_ups(self) -> list[Job]:
        return []


@dataclass
class FakeGenerate:
    """Generation: one session per persona."""

    personas: list[str]
    folder: str  # the conversations
    evaluations: Path  # where each conversation's evaluation goes
    kind: JobKind = JobKind.GENERATE
    max_concurrent: int | None = 2
    cap_per_group: bool = False

    def jobs(self) -> list[Job]:
        return [
            FakeSession(persona, Path(self.folder), self.evaluations)
            for persona in self.personas
        ]

    def finish(self, outcomes: list[Outcome]) -> None:
        pass


@dataclass
class FakeJudge:
    """Judging: one evaluation per conversation it's given, then results.csv.
    In a pipeline it's given none: generation's sessions hand them on."""

    conversations: list[Path]
    folder: str  # the evaluations, and results.csv
    kind: JobKind = JobKind.JUDGE
    max_concurrent: int | None = 2
    cap_per_group: bool = False

    def jobs(self) -> list[Job]:
        return [FakeEvaluation(c, Path(self.folder)) for c in self.conversations]

    def finish(self, outcomes: list[Outcome]) -> None:
        tsvs = sorted(Path(self.folder).glob("*.tsv"))
        rows = [tsv.read_text().replace("\t", ",") for tsv in tsvs]
        (Path(self.folder) / "results.csv").write_text("".join(rows))


def _folders(tmp_path: Path) -> tuple[Path, Path]:
    conversations = tmp_path / "conversations"
    evaluations = tmp_path / "evaluations"
    conversations.mkdir()
    evaluations.mkdir()
    return conversations, evaluations


async def test_two_conversations_are_generated_then_judged(tmp_path: Path):
    conversations, evaluations = _folders(tmp_path)
    generate = FakeGenerate(["Brian", "Ana"], str(conversations), evaluations)
    judge = FakeJudge(conversations=[], folder=str(evaluations))

    await run_stages([generate, judge])

    # Generation wrote both conversations...
    assert (conversations / "Brian.txt").exists()
    assert (conversations / "Ana.txt").exists()
    # ...judging evaluated each one...
    assert (evaluations / "Brian.tsv").exists()
    assert (evaluations / "Ana.tsv").exists()
    # ...and wrote the results.
    assert (evaluations / "results.csv").read_text() == (
        "Ana,Best Practice\nBrian,Best Practice\n"
    )


async def test_each_stage_folder_gets_the_runs_events(tmp_path: Path):
    conversations, evaluations = _folders(tmp_path)
    generate = FakeGenerate(["Brian"], str(conversations), evaluations)
    judge = FakeJudge([], str(evaluations))

    await run_stages([generate, judge])

    for folder in (conversations, evaluations):
        last = (folder / "events.jsonl").read_text().splitlines()[-1]
        assert json.loads(last)["stage"] == "generate+judge"


async def test_judging_alone_judges_the_conversations_on_disk(tmp_path: Path):
    conversations, evaluations = _folders(tmp_path)
    for persona in ("Brian", "Ana"):
        (conversations / f"{persona}.txt").write_text("user: hi\n")
    judge = FakeJudge(sorted(conversations.glob("*.txt")), str(evaluations))

    outcomes = await run_stages([judge])

    assert [o.job.kind for o in outcomes] == ["judge", "judge"]
    assert (evaluations / "results.csv").read_text() == (
        "Ana,Best Practice\nBrian,Best Practice\n"
    )


async def test_resuming_a_pipeline_redoes_nothing_and_finishes_the_rest(
    tmp_path: Path,
):
    """Brian's conversation and evaluation exist, Ana's conversation only."""
    conversations, evaluations = _folders(tmp_path)
    (conversations / "Brian.txt").write_text("user: hi\n")
    (evaluations / "Brian.tsv").write_text("Brian\tBest Practice\n")
    (conversations / "Ana.txt").write_text("user: hi\n")
    generate = FakeGenerate(["Brian", "Ana", "Kai"], str(conversations), evaluations)
    judge = FakeJudge([], str(evaluations))

    outcomes = await run_stages([generate, judge])

    # Ana's evaluation, and Kai's session and evaluation
    ran = sorted(o.job.label for o in outcomes if o.status == "finished")
    assert ran == ["Ana", "Kai", "Kai"]
    assert (evaluations / "results.csv").read_text().count("\n") == 3
