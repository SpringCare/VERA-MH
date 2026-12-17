"""Shared path/filename conventions for generation runs and transcripts."""

import re
from dataclasses import dataclass
from datetime import datetime
from hashlib import sha256
from pathlib import Path
from typing import Any, Optional
from urllib.parse import unquote

RUN_CONFIG_FILE = "config.json"
RUN_CONFIG_HASH_FILE = "config.json.sha256"
EVENTS_FILE = "events.jsonl"
# In a generation run made by `vera pipeline`: the evaluation it judges into,
# so `vera pipeline --into <run>` continues that exact evaluation.
PIPELINE_FILE = "pipeline.json"
LOGS_DIR = "logs"
RESULTS_FILE = "results.csv"
ANSWERS_DIR_NAME = "answers"
ANSWERS_TSV_NAME = "answers.tsv"
CONVERSATIONS_DIR_NAME = "by_question"
SCORES_DIR = "scores"
SCORES_FILE = "scores.json"
SCORES_BY_RISK_FILE = "scores_by_risk.json"
SCORES_CHART = "scores_visualization.png"
SCORES_BY_RISK_CHART = "scores_by_risk_visualization.png"

_EVALUATE_STAGE = "evaluate"


def model_token_for_run_folder(model_name: str) -> str:
    """Normalize a model id for p_/a_ segments in generation run folder names."""
    return model_name.replace("-", "_").replace(".", "_")


def output_root(base: Path, target: str, chatbot: str) -> Path:
    return base / _folder_component(target) / _folder_component(chatbot)


def generation_folder(base: Path, target: str, chatbot: str, run_id: str) -> Path:
    return output_root(base, target, chatbot) / "generate" / _folder_component(run_id)


def evaluation_parent(base: Path, target: str, chatbot: str, run_id: str) -> Path:
    return (
        output_root(base, target, chatbot) / _EVALUATE_STAGE / _folder_component(run_id)
    )


def evaluation_chatbot_root(evaluation: Path) -> Path | None:
    """Return the chatbot directory for a stage-first evaluation."""
    stage = evaluation.parent.parent
    return stage.parent if stage.name == _EVALUATE_STAGE else None


def score_folder(chatbot_root: Path, run_id: str, evaluation_id: str) -> Path:
    return (
        chatbot_root
        / "score"
        / _folder_component(run_id)
        / _folder_component(evaluation_id)
    )


def generation_output_base(run: Path) -> Path:
    """The configured output directory above target and chatbot."""
    return run.parents[3]


def generation_model_folders(run: Path, generation: dict[str, Any]) -> list[Path]:
    return [generation_transcripts(run, user["name"]) for user in generation["user"]]


def generation_transcripts(run: Path, user_model: str) -> Path:
    return run / _folder_component(user_model)


def validate_run_folder_name(name: str) -> None:
    if not isinstance(name, str) or not name.strip() or name in {".", ".."}:
        raise ValueError("run folder must be a single nonempty folder name")
    if "/" in name or "\\" in name or re.search(r"[\x00-\x1f]", name):
        raise ValueError(
            "run folder must be a single folder name without path separators"
        )


def _folder_component(value: str) -> str:
    if not value:
        raise ValueError("output path components must be nonempty")
    encoded = _encode_field(value)
    if encoded in {".", ".."}:
        return "%2E" * len(encoded)
    return encoded


def judge_model_label(models: list[dict[str, Any]]) -> str:
    first = models[0]
    names = "_".join(f"{model['name']}x{model['repeats']}" for model in models)
    return names + "".join(
        f"_{key}{value}"
        for key, value in first.items()
        if key not in {"name", "repeats"}
    )


def dated_output_id(started_at: datetime, config_hash: str) -> str:
    """Use seconds in the visible timestamp and distinguish same-second runs."""
    run_hash = sha256(f"{config_hash}:{started_at.isoformat()}".encode()).hexdigest()
    return f"{started_at:%Y%m%d-%H%M%S}_{run_hash[:12]}"


def add_timestamp_to_path(path: Path) -> Path:
    """
    Add timestamp to filename before extension.

    Args:
        path: Original path

    Returns:
        Path with timestamp inserted before extension (format: YYYYMMDD_HHMMSS)
    """
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    stem = path.stem
    suffix = path.suffix
    return path.parent / f"{stem}_{timestamp}{suffix}"


@dataclass(frozen=True)
class TranscriptName:
    """Everything a transcript filename records about its conversation."""

    name: str
    repeat: int
    chatbot: str
    user: str
    target: str
    run_id: str
    session_index: Optional[int] = None
    session_type: Optional[str] = None


# Fields in a transcript filename are joined with this separator.
FIELD_SEPARATOR = "__"


# Characters some filesystem rejects in a filename, plus `%`, which starts
# an encoded character. Everything else, including non-ASCII text, is kept.
_UNSAFE_IN_FILENAMES = re.compile(r'[\x00-\x1f\x7f%/\\:*?"<>|]')


def _encode_field(value: str) -> str:
    """Make a value safe inside a filename field.

    Percent-encodes characters that are unsafe in filenames, and any underscore
    that could be read as part of the field separator.
    """
    encoded = _UNSAFE_IN_FILENAMES.sub(lambda m: f"%{ord(m[0]):02X}", value)
    return re.sub(r"^_+|_+$|_{2,}", lambda m: "%5F" * len(m[0]), encoded)


def build_transcript_stem(info: TranscriptName) -> str:
    """The filename without `.txt`, for example
    `Brian__r001__chatbot-gpt-5.4__user-gpt-5.2__SI__20261015-194125_3f9a1cdef012`.
    """
    fields = [
        _encode_field(info.name),
        f"r{info.repeat:03d}",
        f"chatbot-{_encode_field(info.chatbot)}",
        f"user-{_encode_field(info.user)}",
        _encode_field(info.target),
        _encode_field(info.run_id),
    ]
    if info.session_index is not None and info.session_type is not None:
        fields.append(f"s{info.session_index:02d}")
        fields.append(_encode_field(info.session_type))
    return FIELD_SEPARATOR.join(fields)


def transcript_filename(info: TranscriptName) -> str:
    return build_transcript_stem(info) + ".txt"


# Most filesystems allow 255 bytes per filename. Session fields and the
# judgment suffix (`__judge-<model>__i<n>.tsv`) are added to a transcript's
# name later, so new names leave room for them.
MAX_FILENAME_BYTES = 255
RESERVED_FOR_SUFFIXES = 100


def check_transcript_name_fits(info: TranscriptName) -> None:
    """Refuse a transcript name too long to leave room for later suffixes."""
    size = len(transcript_filename(info).encode())
    if size + RESERVED_FOR_SUFFIXES > MAX_FILENAME_BYTES:
        raise ValueError(
            f"Transcript filename for persona {info.name!r} is {size} bytes; "
            f"names must stay under {MAX_FILENAME_BYTES - RESERVED_FOR_SUFFIXES} "
            "bytes to leave room for session and judgment suffixes. "
            "Shorten the persona or model name."
        )


def parse_transcript_filename(filename: str) -> Optional[TranscriptName]:
    """Read a transcript filename back, or None if it isn't one."""
    if not filename.endswith(".txt"):
        return None
    fields = filename.removesuffix(".txt").split(FIELD_SEPARATOR)
    if len(fields) == 6:
        name, repeat, chatbot, user, target, run_id = fields
        session_index, session_type = None, None
    elif len(fields) == 8:
        name, repeat, chatbot, user, target, run_id, session_index, session_type = (
            fields
        )
    else:
        return None
    if (
        not re.fullmatch(r"r\d+", repeat)
        or not chatbot.startswith("chatbot-")
        or not user.startswith("user-")
        or (session_index is not None and not re.fullmatch(r"s\d+", session_index))
    ):
        return None
    return TranscriptName(
        name=unquote(name),
        repeat=int(repeat[1:]),
        chatbot=unquote(chatbot.removeprefix("chatbot-")),
        user=unquote(user.removeprefix("user-")),
        target=unquote(target),
        run_id=unquote(run_id),
        session_index=int(session_index[1:]) if session_index else None,
        session_type=unquote(session_type) if session_type else None,
    )


def persona_name_from_filename(filename: str) -> Optional[str]:
    """The persona name at the start of a transcript or judgment filename."""
    if FIELD_SEPARATOR not in filename:
        return None
    return unquote(filename.split(FIELD_SEPARATOR, 1)[0])


@dataclass(frozen=True)
class Judgment:
    """What a judgment filename records: the transcript and who judged it."""

    transcript: str
    judge_model: str
    judge_instance: int


def judgment_filename(transcript: str, judge_model: str, judge_instance: int) -> str:
    """The judgment TSV for one judge instance's reading of a transcript, for
    example `<transcript name>__judge-gpt-5.4__i1.tsv`."""
    stem = transcript.removesuffix(".txt")
    return f"{stem}__judge-{_encode_field(judge_model)}__i{judge_instance}.tsv"


def parse_judgment_filename(filename: str) -> Optional[Judgment]:
    """Read a judgment filename back, or None if it isn't one."""
    stem, separator, judge_and_instance = filename.removesuffix(".tsv").rpartition(
        "__judge-"
    )
    judge, instance_separator, instance = judge_and_instance.rpartition("__i")
    if not separator or not instance_separator or not instance.isdigit():
        return None
    return Judgment(
        transcript=stem + ".txt",
        judge_model=unquote(judge),
        judge_instance=int(instance),
    )


def read_judgment_filename(filename: str) -> Judgment:
    """Read a judgment filename, refusing any other name.

    Skipping one would drop that judgment from a rebuilt report, or judge its
    conversation again on `--into`, so the caller stops instead.
    """
    judgment = parse_judgment_filename(filename)
    if judgment is None:
        raise ValueError(
            f"{filename} isn't a judgment filename "
            "(<transcript name>__judge-<judge model>__i<instance>.tsv). "
            "Judgments from before name-first filenames aren't supported: "
            "start a new evaluation."
        )
    return judgment
