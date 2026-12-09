"""The job loop: skipping, concurrency caps, follow-ups, failures, and events."""

from __future__ import annotations

import asyncio
import json
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path

import pytest

from vera_mh.workers.events import Event, EventType, JobKind
from vera_mh.workers.job import Job, Outcome, report
from vera_mh.workers.loop import JobLoop, ReporterError

UNLIMITED: dict[JobKind, int | None] = {JobKind.GENERATE: None, JobKind.JUDGE: None}


async def run_jobs(jobs, max_concurrent, **settings) -> list[Outcome]:
    """Load `jobs` into a fresh loop, as a stage does, and run it."""
    loop = JobLoop(max_concurrent, **settings)
    for job in jobs:
        loop.submit(job)
    return await loop.run()


class Tracker:
    """What the fake jobs did: the order things happened in, and how many jobs
    of each kind ran at once."""

    def __init__(self) -> None:
        self.log: list[str] = []
        self.running: Counter[str] = Counter()
        self.peak: Counter[str] = Counter()

    def started(self, key: str) -> None:
        self.running[key] += 1
        self.peak[key] = max(self.peak[key], self.running[key])


@dataclass
class FakeJob:
    label: str
    tracker: Tracker
    kind: JobKind = JobKind.GENERATE
    is_done: bool = False
    # run() raises this when set.
    error: type[Exception] | None = None
    next_jobs: list[FakeJob] = field(default_factory=list)
    # How long run() takes, so jobs overlap.
    seconds: float = 0.0
    runs: int = 0
    # Which group's cap the job takes, for a kind in `cap_per_group`.
    group: str = ""

    def done(self) -> bool:
        return self.is_done

    async def run(self) -> None:
        self.runs += 1
        self.tracker.log.append(f"start {self.label}")
        keys = [self.kind, f"{self.kind} {self.group}"] if self.group else [self.kind]
        for key in keys:
            self.tracker.started(key)
        try:
            await asyncio.sleep(self.seconds)
            if self.error is not None:
                raise self.error(f"{self.label} failed")
        finally:
            for key in keys:
                self.tracker.running[key] -= 1
            self.tracker.log.append(f"end {self.label}")

    def follow_ups(self) -> list[Job]:
        return list(self.next_jobs)


class ListReporter:
    def __init__(self) -> None:
        self.events: list[Event] = []

    def emit(self, event: Event) -> None:
        self.events.append(event)

    def types(self, label: str) -> list[str]:
        return [event.type for event in self.events if event.job == label]


def statuses(outcomes) -> dict[str, str]:
    return {outcome.job.label: outcome.status for outcome in outcomes}


async def test_a_done_job_is_skipped_and_not_run() -> None:
    tracker = Tracker()
    done = FakeJob("done", tracker, is_done=True)
    todo = FakeJob("todo", tracker)

    outcomes = await run_jobs([done, todo], UNLIMITED)

    assert statuses(outcomes) == {"done": "skipped", "todo": "finished"}
    assert done.runs == 0
    assert todo.runs == 1


async def test_completion_snapshot_applies_only_to_initial_jobs() -> None:
    tracker = Tracker()
    saved_follow_up = FakeJob("saved follow-up", tracker, is_done=True)
    missing_follow_up = FakeJob("missing follow-up", tracker)
    complete = FakeJob(
        "complete", tracker, next_jobs=[saved_follow_up, missing_follow_up]
    )
    incomplete = FakeJob("incomplete", tracker, is_done=True)

    loop = JobLoop(UNLIMITED)
    loop.submit(complete)
    loop.submit(incomplete)

    outcomes = await loop.run(is_initial_job_done=lambda job: job is complete)

    assert statuses(outcomes) == {
        "complete": "skipped",
        "incomplete": "finished",
        "saved follow-up": "skipped",
        "missing follow-up": "finished",
    }


async def test_each_kind_has_its_own_cap() -> None:
    tracker = Tracker()
    sessions = [FakeJob(f"s{i}", tracker, seconds=0.02) for i in range(6)]
    evaluations = [
        FakeJob(f"e{i}", tracker, kind=JobKind.JUDGE, seconds=0.02) for i in range(6)
    ]

    outcomes = await run_jobs(
        [*sessions, *evaluations], {JobKind.GENERATE: 2, JobKind.JUDGE: 3}
    )

    assert all(outcome.status == "finished" for outcome in outcomes)
    assert tracker.peak == Counter({"generate": 2, "judge": 3})


async def test_a_cap_per_group_holds_for_each_group_and_groups_run_together() -> None:
    """With `cap_per_group`, each judge model gets the whole cap (`--per-judge`)."""
    tracker = Tracker()
    jobs = [
        FakeJob(f"{model}{i}", tracker, kind=JobKind.JUDGE, group=model, seconds=0.02)
        for model in ("a", "b")
        for i in range(4)
    ]

    await run_jobs(jobs, {JobKind.JUDGE: 2}, cap_per_group={JobKind.JUDGE})

    assert tracker.peak["judge a"] == 2
    assert tracker.peak["judge b"] == 2
    assert tracker.peak["judge"] == 4


async def test_without_cap_per_group_groups_share_the_cap() -> None:
    tracker = Tracker()
    jobs = [
        FakeJob(f"{model}{i}", tracker, kind=JobKind.JUDGE, group=model, seconds=0.02)
        for model in ("a", "b")
        for i in range(4)
    ]

    await run_jobs(jobs, {JobKind.JUDGE: 2})

    assert tracker.peak["judge"] == 2


async def test_a_cap_per_group_leaves_other_kinds_capped_in_total() -> None:
    tracker = Tracker()
    sessions = [FakeJob(f"s{i}", tracker, seconds=0.02) for i in range(4)]
    evaluations = [
        FakeJob(f"e{i}", tracker, kind=JobKind.JUDGE, group=str(i % 2), seconds=0.02)
        for i in range(4)
    ]

    await run_jobs(
        [*sessions, *evaluations],
        {JobKind.GENERATE: 1, JobKind.JUDGE: 1},
        cap_per_group={JobKind.JUDGE},
    )

    assert tracker.peak["generate"] == 1
    assert tracker.peak["judge"] == 2


async def test_a_failure_is_an_outcome_and_the_job_is_not_run_again() -> None:
    """The loop never retries: LLM calls retry themselves, and a failed job is
    rerun later with --into."""
    tracker = Tracker()
    bad = FakeJob("bad", tracker, error=ValueError)
    good = FakeJob("good", tracker)

    outcomes = await run_jobs([bad, good], UNLIMITED)

    assert statuses(outcomes) == {"bad": "failed", "good": "finished"}
    failed = next(outcome for outcome in outcomes if outcome.status == "failed")
    assert isinstance(failed.error, ValueError)
    assert bad.runs == 1


async def test_a_failed_job_reports_how_long_it_ran() -> None:
    (outcome,) = await run_jobs(
        [FakeJob("slow", Tracker(), error=ValueError, seconds=0.05)], UNLIMITED
    )

    assert outcome.status == "failed"
    assert outcome.elapsed >= 0.05


@pytest.mark.parametrize(
    "broken_on",
    [EventType.JOB_STARTED, EventType.TURN_STARTED, EventType.JOB_FINISHED],
)
async def test_a_reporter_error_stops_the_run_instead_of_vanishing(
    broken_on: EventType,
) -> None:
    """A job's own errors are outcomes; a broken reporter is a bug, so the
    run stops and shows it, whichever event it broke on, rather than record a
    failed job and silently lose its follow-ups."""

    class Broken:
        def emit(self, event: Event) -> None:
            if event.type == broken_on:
                raise RuntimeError("reporter broke")

    @dataclass
    class Talker:
        label: str
        kind: JobKind = JobKind.GENERATE
        group: str = ""

        def done(self) -> bool:
            return False

        async def run(self) -> None:
            report(EventType.TURN_STARTED, turn=1, speaker="user")

        def follow_ups(self) -> list[Job]:
            return [FakeJob("child", Tracker())]

    # The TaskGroup in `run()` raises the error inside an ExceptionGroup.
    with pytest.raises(ExceptionGroup) as raised:
        await run_jobs([Talker("parent")], UNLIMITED, reporters=[Broken()])
    assert raised.group_contains(ReporterError, match="reporter broke")


async def test_follow_ups_run_after_their_parent() -> None:
    tracker = Tracker()
    child = FakeJob("child", tracker, kind=JobKind.JUDGE)
    parent = FakeJob("parent", tracker, next_jobs=[child])

    outcomes = await run_jobs([parent], UNLIMITED)

    assert statuses(outcomes) == {"parent": "finished", "child": "finished"}
    assert tracker.log == ["start parent", "end parent", "start child", "end child"]


async def test_follow_ups_dont_run_when_their_parent_fails() -> None:
    tracker = Tracker()
    child = FakeJob("child", tracker)
    parent = FakeJob("parent", tracker, error=RuntimeError, next_jobs=[child])

    outcomes = await run_jobs([parent], UNLIMITED)

    assert statuses(outcomes) == {"parent": "failed"}
    assert child.runs == 0


async def test_a_skipped_job_hands_on_its_follow_ups_each_checked_for_done() -> None:
    """Resume: sessions 1 and 2 are on disk, session 3 isn't, and after the
    last session come the evaluations. Only the missing work runs."""
    tracker = Tracker()
    evaluation = FakeJob("evaluation", tracker, kind=JobKind.JUDGE)
    session_3 = FakeJob("session 3", tracker, next_jobs=[evaluation])
    session_2 = FakeJob("session 2", tracker, is_done=True, next_jobs=[session_3])
    session_1 = FakeJob("session 1", tracker, is_done=True, next_jobs=[session_2])

    outcomes = await run_jobs([session_1], UNLIMITED)

    assert statuses(outcomes) == {
        "session 1": "skipped",
        "session 2": "skipped",
        "session 3": "finished",
        "evaluation": "finished",
    }
    assert session_1.runs == session_2.runs == 0


@pytest.mark.parametrize("unlimited", [None, 0])
async def test_follow_ups_of_an_unlimited_kind_all_run_at_once(unlimited) -> None:
    """One job hands on five follow-ups. With no cap they must all run at
    once, even though the stage loaded a single job."""
    tracker = Tracker()
    evaluations = [
        FakeJob(f"e{i}", tracker, kind=JobKind.JUDGE, seconds=0.05) for i in range(5)
    ]
    session = FakeJob("session", tracker, next_jobs=evaluations)

    await run_jobs([session], {JobKind.GENERATE: unlimited, JobKind.JUDGE: unlimited})

    assert tracker.peak["judge"] == 5


@pytest.mark.parametrize("unlimited", [None, 0])
async def test_none_and_zero_both_mean_no_limit(unlimited) -> None:
    tracker = Tracker()
    jobs = [FakeJob(f"s{i}", tracker, seconds=0.05) for i in range(4)]

    await run_jobs(jobs, {JobKind.GENERATE: unlimited})

    assert tracker.peak["generate"] == 4


async def test_done_or_follow_ups_raising_counts_the_job_as_failed() -> None:
    class BrokenDone(FakeJob):
        def done(self) -> bool:
            raise OSError("disk gone")

    class BrokenFollowUps(FakeJob):
        def follow_ups(self) -> list[Job]:
            raise OSError("disk gone")

    tracker = Tracker()
    outcomes = await run_jobs(
        [BrokenDone("done", tracker), BrokenFollowUps("follow-ups", tracker)],
        UNLIMITED,
    )

    assert statuses(outcomes) == {"done": "failed", "follow-ups": "failed"}
    assert len(outcomes) == 2  # one outcome per job, even when run() succeeded


# ------------------------------------------------------------------------ events


async def test_the_loop_reports_each_job_and_the_stage() -> None:
    tracker = Tracker()
    reporter = ListReporter()
    jobs = [
        FakeJob("ok", tracker),
        FakeJob("bad", tracker, error=ValueError),
        FakeJob("done", tracker, is_done=True),
    ]

    await run_jobs(jobs, UNLIMITED, reporters=[reporter], stage="generate")

    assert reporter.types("ok") == [EventType.JOB_STARTED, EventType.JOB_FINISHED]
    assert reporter.types("bad") == [EventType.JOB_STARTED, EventType.JOB_FAILED]
    assert reporter.types("done") == [EventType.JOB_SKIPPED]
    stage = reporter.events[-1]
    assert stage.type == EventType.STAGE_FINISHED
    assert stage.data == {"stage": "generate", "done": 1, "failed": 1, "skipped": 1}


async def test_a_job_reports_from_inside_its_run() -> None:
    @dataclass
    class Talker:
        label: str
        kind: JobKind = JobKind.GENERATE
        group: str = ""

        def done(self) -> bool:
            return False

        async def run(self) -> None:
            report(EventType.TURN_STARTED, turn=1, speaker="user")

        def follow_ups(self) -> list[Job]:
            return []

    reporter = ListReporter()

    await run_jobs([Talker("a"), Talker("b")], UNLIMITED, reporters=[reporter])

    turns = [event for event in reporter.events if event.type == EventType.TURN_STARTED]
    assert {event.job for event in turns} == {"a", "b"}
    assert all(event.kind == "generate" for event in turns)
    assert turns[0].data == {"turn": 1, "speaker": "user"}


async def test_every_event_goes_to_each_reporter() -> None:
    first, second = ListReporter(), ListReporter()

    await run_jobs([FakeJob("ok", Tracker())], UNLIMITED, reporters=[first, second])

    assert first.events == second.events != []


def test_report_outside_a_job_does_nothing() -> None:
    report(EventType.TURN_STARTED, turn=1, speaker="user")


# --------------------------------------------------------- jobs stay serializable


@dataclass
class SampleSession:
    """What a real job looks like: JSON-safe fields, plus the three methods."""

    label: str
    persona: str
    repeat: int
    session: int
    run_dir: str
    kind: JobKind = JobKind.GENERATE
    group: str = ""

    def output(self) -> Path:
        name = f"{self.persona}_run{self.repeat}_session{self.session}.txt"
        return Path(self.run_dir) / name

    def done(self) -> bool:
        return self.output().exists()

    async def run(self) -> None:
        self.output().write_text("user: hi\n", encoding="utf-8")

    def follow_ups(self) -> list[Job]:
        return []


async def test_a_job_survives_a_json_round_trip_and_runs(tmp_path: Path) -> None:
    job = SampleSession("gpt-5.2 Brian", "Brian", 1, 2, str(tmp_path))

    copy = SampleSession(**json.loads(json.dumps(asdict(job))))

    assert copy == job
    (outcome,) = await run_jobs([copy], UNLIMITED)
    assert outcome.status == "finished"
    assert job.done()
