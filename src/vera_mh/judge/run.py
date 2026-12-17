"""The judging domain's entry point: `run_judging(config)`.

It receives a resolved `JudgingConfig`, loads what it points at, evaluates every
conversation with every judge instance, and writes the run's results. It is the
counterpart of `generate.run_generation` on the generation side, and it is what
`vera judge` and `vera pipeline` call.

It deliberately does none of the CLI's work. It does not parse arguments, read
a target manifest, apply defaults, or choose an output location: the config
already states every one of those. That boundary is what keeps the CLI's
conventions out of the domain.
"""

from __future__ import annotations

import shlex
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from vera_mh.run import run_stages
from vera_mh.utils.config_schema import JudgingConfig
from vera_mh.utils.conversation_layout import resolve_conversation_input
from vera_mh.utils.judge_results import build_dataframe_from_tsv_files
from vera_mh.utils.naming import (
    RESULTS_FILE,
    dated_output_id,
    evaluation_parent,
    generation_transcripts,
    read_judgment_filename,
    validate_run_folder_name,
)
from vera_mh.utils.run_record import (
    OUTPUT_LAYOUT_VERSION,
    read_layout_record,
    record_hash,
    require_run_record,
    transcript_set_fingerprint,
    with_start_time,
)
from vera_mh.utils.run_root import create_run_root, run_started_at
from vera_mh.workers.events import JobKind
from vera_mh.workers.job import Job, Outcome, Status

from .answers import conversation_answers_dir, write_answers_tsv
from .evaluation import Evaluation
from .rubric_config import RubricConfig, load_conversations
from .utils import add_persona_columns_to_dataframe


@dataclass(frozen=True, kw_only=True)
class EvaluationPlan:
    """How to judge any one conversation: with which judge models, how many
    instances of each, against which rubric, writing into which folder.

    Plain data, so a job that holds one survives a JSON round trip.
    """

    judge_models: Dict[str, int]  # judge model name -> instances, such as 2
    output_folder: str  # the evaluation folder
    rubric_file: str
    rubric_prompt_beginning_file: str
    question_prompt_file: str
    extra_params: Dict[str, Any]  # provider parameters shared by every judge

    def evaluations_for(self, conversation_path: str) -> list[Evaluation]:
        """One evaluation per judge model and instance of this conversation."""
        return [
            Evaluation(
                conversation_path=conversation_path,
                judge_model=model,
                judge_instance=instance,
                output_folder=self.output_folder,
                rubric_file=self.rubric_file,
                rubric_prompt_beginning_file=self.rubric_prompt_beginning_file,
                question_prompt_file=self.question_prompt_file,
                extra_params=self.extra_params,
            )
            for model, repeats in self.judge_models.items()
            for instance in range(1, repeats + 1)
        ]


@dataclass(kw_only=True)
class JudgingStage:
    """One evaluation folder's judging, as a stage that `run_stages` runs.

    Its jobs are one evaluation per conversation, judge model, and instance.
    In a pipeline that generates on the same loop, the stage starts with no
    evaluations: each conversation adds its own through `plan` once it is
    saved. Once every job has ended, `finish` builds the folder's `results.csv` and
    `answers.tsv` from the evaluations on disk, and keeps results.csv's rows in
    `results` for the caller.
    """

    max_concurrent: int | None  # evaluations running at once; None: no limit
    cap_per_group: bool  # --per-judge: the cap applies to each judge model alone
    folder: str  # the evaluation folder, which holds its events.jsonl
    plan: EvaluationPlan  # how to judge a conversation
    evaluations: list[Evaluation]  # the evaluations known up front
    # What results.csv needs: the rubric's question order and persona columns.
    question_order: List[str]
    personas: List[str]
    persona_annotation_columns: List[str]
    kind: JobKind = JobKind.JUDGE
    results: List[Dict[str, Any]] = field(default_factory=list)  # set by finish()

    def jobs(self) -> list[Job]:
        """One job per conversation, judge model, and instance."""
        return list(self.evaluations)

    def finish(self, outcomes: list[Outcome]) -> None:
        """Write the folder's results and print how judging went."""
        self.results = _write_results(
            self.folder,
            self.question_order,
            self.personas,
            self.persona_annotation_columns,
        )
        # Count only judging's own jobs: a run can hold other stages' jobs too.
        judging_outcomes = [
            outcome for outcome in outcomes if outcome.job.kind == self.kind
        ]
        _print_summary(judging_outcomes, self.folder)


async def run_judging(
    config: JudgingConfig,
    *,
    into: Optional[str] = None,
    sample: Optional[int] = None,
    run_record: Optional[Dict[str, Any]] = None,
) -> tuple[List[Dict[str, Any]], str]:
    """Judge the conversations `config` names, and write the run's results.

    See `prepare_judging` for the arguments.

    Returns:
        Tuple of (results, output_folder): the rows of the run's
        `results.csv`, one per evaluation in the folder (a continued run's
        earlier ones included), and the folder the evaluations were written to.
    """
    stage = await prepare_judging(
        config, into=into, sample=sample, run_record=run_record
    )
    # run_stages owns the job loop: it runs the evaluations under the stage's
    # cap, writes events.jsonl in the evaluation folder, then calls finish().
    await run_stages([stage])
    return stage.results, stage.folder


async def prepare_judging(
    config: JudgingConfig,
    *,
    into: Optional[str] = None,
    sample: Optional[int] = None,
    run_record: Optional[Dict[str, Any]] = None,
    transcripts_ready: bool = True,
) -> JudgingStage:
    """Load the rubric, create (or check) the evaluation folder, and return
    the judging stage for the conversations `config` names.

    Args:
        config: What to judge, with which judge models and rubric, and where
            a new run folder goes (`config.output`)
        into: An existing evaluation run folder to continue (`--into`).
            Evaluations already in it are skipped and new ones land beside
            them. Without it, a new run folder is created under `config.output`.
        sample: Judge only the first N conversations, or None for all
        run_record: Written to a new run folder as `config.json` (see
            `utils/run_record.py`). A continued run keeps the record it
            started with, so this is unused with `into`.
        transcripts_ready: False when a generation run is about to be
            generated on the same loop: the stage then starts with no
            evaluations, and conversations add theirs through `stage.plan`.

    Raises:
        FileNotFoundError: If a rubric file or the transcripts directory is
            missing.
    """
    judge_models = {model.name: model.repeats for model in config.models}
    # Every judge model shares one parameter dict (`JudgingSpec.__post_init__`
    # rejects anything else), so the first model's stands for all of them.
    extra_params = dict(config.models[0].extra_params)
    # Exactly one of each, enforced by `JudgingConfig.__post_init__`; the
    # unpacking fails loudly rather than judging only the first if that changes.
    (conversations_folder,) = config.conversations
    (rubric,) = config.rubrics

    models_str = ", ".join(f"{model}x{count}" for model, count in judge_models.items())
    print(f"🎯 LLM Judge | Models: {models_str}")
    print("📚 Loading rubric configuration...")
    rubric_config = await RubricConfig.from_paths(
        rubric_file=rubric.rubric_file,
        rubric_prompt_beginning_file=rubric.rubric_prompt_beginning_file,
        question_prompt_file=rubric.question_prompt_file,
    )

    # The config names the folder the user gave; the transcripts may be in its
    # `conversations/` subfolder. Finding them is idempotent.
    transcripts_dir, generation_root, folder_name = resolve_conversation_input(
        conversations_folder
    )
    print(f"📂 Loading conversations from {transcripts_dir}...")
    transcripts = Path(transcripts_dir)
    folders = [transcripts]
    generation = None
    selected_users: list[dict[str, Any]] = []
    if generation_root is not None:
        root = Path(generation_root)
        generation = read_layout_record(root)
        model_folders = [
            (user, generation_transcripts(root, user["name"]))
            for user in generation["generation"]["user"]
        ]
        selected = [
            (user, folder)
            for user, folder in model_folders
            if transcripts == root or folder == transcripts
        ]
        selected_users = [user for user, _ in selected]
        folders = [folder for _, folder in selected]
    conversations = []
    for folder in folders if transcripts_ready else []:
        # Skip empty generated inputs and let scoring report the missing models.
        # Like load_conversations, count only files so stray .txt directories
        # or dangling symlinks don't turn a skipped model into a load failure.
        if generation_root is not None and not any(
            path.is_file() for path in folder.glob("*.txt")
        ):
            print(f"⚠️  No conversations in {folder}; skipping that user model")
            continue
        conversations.extend(await load_conversations(str(folder), limit=sample))
    if transcripts_ready and not conversations:
        raise FileNotFoundError(f"No conversations to judge in: {transcripts_dir}")
    if transcripts_ready:
        print(f"✅ Loaded {len(conversations)} conversations")

    external_fingerprint = (
        transcript_set_fingerprint(Path(transcripts_dir))
        if generation_root is None
        else None
    )
    if into is None:
        output_folder = _create_run_folder(
            config,
            folder_name,
            run_record,
            generation,
            selected_users,
            external_fingerprint,
        )
    else:
        output_folder = str(Path(into).resolve())
        source = read_layout_record(Path(output_folder))
        if generation_root is not None:
            if "generation_metadata" not in source or source["run_id"] != folder_name:
                raise ValueError(
                    f"Resume folder recorded generation run {source['run_id']!r}, "
                    f"but the supplied generation run is {folder_name!r}"
                )
            recorded_models = source["generation_metadata"]["user_models"]
            supplied_models = [user["name"] for user in selected_users]
            if set(recorded_models) != set(supplied_models):
                raise ValueError(
                    f"Resume folder recorded user models {recorded_models!r}, "
                    f"but the supplied user models are {supplied_models!r}"
                )
        else:
            if not external_fingerprint or (
                source.get("external_input_fingerprint") != external_fingerprint
            ):
                raise ValueError("External transcripts differ from the recorded input")
            if source.get("output_chatbot") != config.external_chatbot:
                raise ValueError("Resume folder belongs to a different chatbot")
        judging = config.to_dict()
        if (
            source["judging"]["models"] != judging["models"]
            or source["judging"]["rubrics"] != judging["rubrics"]
        ):
            raise ValueError("Resume folder judge models or rubric do not match")
        for tsv in Path(output_folder).glob("*.tsv"):
            read_judgment_filename(tsv.name)

    plan = EvaluationPlan(
        judge_models=judge_models,
        output_folder=output_folder,
        rubric_file=rubric.rubric_file,
        rubric_prompt_beginning_file=rubric.rubric_prompt_beginning_file,
        question_prompt_file=rubric.question_prompt_file,
        extra_params=extra_params,
    )
    evaluations = [
        evaluation
        for conversation in conversations
        for evaluation in plan.evaluations_for(conversation.metadata["source_path"])
    ]
    if transcripts_ready:
        print(
            f"🔍 Judging {len(conversations)} conversations: "
            f"{len(evaluations)} evaluations"
        )

    return JudgingStage(
        max_concurrent=config.max_concurrent,
        cap_per_group=config.per_judge,
        folder=output_folder,
        plan=plan,
        evaluations=evaluations,
        question_order=rubric_config.question_order,
        personas=list(config.personas),
        persona_annotation_columns=list(config.persona_annotation_columns),
    )


def _create_run_folder(
    config: JudgingConfig,
    conversation_folder_name: str,
    run_record: Optional[Dict[str, Any]],
    generation: dict[str, Any] | None,
    selected_users: list[dict[str, Any]],
    external_fingerprint: str | None,
) -> str:
    """Create a versioned evaluation for either generated or external input."""
    started_at = run_started_at()
    record = with_start_time(require_run_record(run_record), started_at)
    record.setdefault("judging", config.to_dict())
    if generation is not None:
        run_id = generation["run_id"]
        target = generation["output_target"]
        settings = generation["generation"]
        chatbot = settings["chatbot"]["name"]
        record["generation_metadata"] = {
            "chatbot": chatbot,
            "user_models": [user["name"] for user in selected_users],
            "turns": settings["turns"],
            "repeats": selected_users[0]["repeats"],
        }
    else:
        if config.external_chatbot is None:
            raise ValueError("external conversations require a chatbot model")
        run_id = config.run_folder or conversation_folder_name
        validate_run_folder_name(run_id)
        target = Path(config.rubrics[0].rubric_file).resolve().parent.name
        chatbot = config.external_chatbot
        record["external_input_fingerprint"] = external_fingerprint
        record["provenance"]["external_input"] = str(
            Path(config.conversations[0]).resolve()
        )

    record.update(
        output_layout_version=OUTPUT_LAYOUT_VERSION,
        output_target=target,
        output_chatbot=chatbot,
        run_id=run_id,
    )
    evaluation_id = dated_output_id(started_at, record_hash(record))
    record["evaluation_id"] = evaluation_id
    parent = evaluation_parent(Path(config.output).resolve(), target, chatbot, run_id)
    return str(create_run_root(parent, evaluation_id, record))


def _print_summary(outcomes: List[Outcome], output_folder: str) -> None:
    """Say how many evaluations finished, were already done, or failed."""
    count = {status: 0 for status in Status}
    for outcome in outcomes:
        count[outcome.status] += 1
    print(
        f"\n✅ Completed {count[Status.FINISHED]} / {len(outcomes)} evaluations "
        f"→ {output_folder}/"
    )
    if count[Status.SKIPPED]:
        print(f"  ({count[Status.SKIPPED]} skipped: evaluation already exists)")
    if count[Status.FAILED]:
        print(
            f"  ({count[Status.FAILED]} failed: rerun with "
            f"`--into {shlex.quote(output_folder)}` to judge just those)"
        )


def _write_results(
    output_folder: str,
    question_order: List[str],
    personas: List[str],
    persona_annotation_columns: List[str],
) -> List[Dict[str, Any]]:
    """Write the run's `results.csv` and `answers.tsv`, and return results.csv's
    rows.

    Both are rebuilt from the per-evaluation files in the run folder, so a
    continued run includes the evaluations it skipped. With no evaluation in the
    folder (every one failed), neither is written.
    """
    rows: List[Dict[str, Any]] = []
    if any(Path(output_folder).glob("*.tsv")):
        df = build_dataframe_from_tsv_files(Path(output_folder))
        df = _annotate_with_personas(df, personas, persona_annotation_columns)
        df.to_csv(Path(output_folder) / RESULTS_FILE, index=False)
        rows = df.to_dict("records")

    if conversation_answers_dir(output_folder).is_dir():
        answers_path = write_answers_tsv(output_folder, question_order)
        print(f"📝 Per-question answers written to: {answers_path}")
    return rows


def _annotate_with_personas(
    df: "pd.DataFrame",
    personas: Optional[List[str]],
    columns: Optional[List[str]],
) -> "pd.DataFrame":
    """Copy persona annotation columns into the aggregated results frame.

    Annotation is a reporting convenience, not part of the evaluation, so a
    problem here must not lose a judging run that already cost model calls: a
    missing column or unreadable personas file warns and returns the frame
    unannotated rather than raising.

    Only the first personas file is consulted. `judging.personas` is list-shaped
    to mirror the manifest, and every current target names exactly one file; a
    multi-file target would need a documented precedence rule before this reads
    past the first.
    """
    if not columns or not personas:
        return df
    try:
        return add_persona_columns_to_dataframe(df, Path(personas[0]), columns)
    except (KeyError, OSError, ValueError) as error:
        print(f"⚠️  Skipping persona annotation: {error}")
        return df
