"""Shared path/filename conventions for generation runs and transcripts."""

import re
from dataclasses import dataclass
from datetime import datetime
from hashlib import sha256
from pathlib import Path
from typing import Any, Dict, NamedTuple, Optional
from urllib.parse import quote, unquote


def model_token_for_run_folder(model_name: str) -> str:
    """Normalize a model id for p_/a_ segments in generation run folder names."""
    return model_name.replace("-", "_").replace(".", "_")


def build_generation_run_folder_name(
    persona_model: str,
    agent_model: str,
    max_turns: int,
    runs_per_prompt: int,
    timestamp: str,
) -> str:
    """
    Basename only (no parent path):
    p_{persona}__a_{agent}__t{turns}__r{runs}__{timestamp}
    """
    p = model_token_for_run_folder(persona_model)
    a = model_token_for_run_folder(agent_model)
    return f"p_{p}__a_{a}__t{max_turns}__r{runs_per_prompt}__{timestamp}"


def parse_generation_run_folder_name(folder_name: str) -> Dict[str, Any]:
    """
    Parse a generation run folder basename:
      p_{persona}__a_{agent}__t{turns}__r{runs}__{timestamp}
    """
    pattern = (
        r"^p_(?P<persona>.+)__a_(?P<agent>.+)__t(?P<turns>\d+)__r(?P<runs>\d+)__"
        r"(?P<timestamp>\d{8}_\d{6})$"
    )
    match = re.match(pattern, folder_name)
    if not match:
        raise ValueError(
            "Resume mode requires --output to be a run folder with format "
            "'p_{persona}__a_{agent}__t{turns}__r{runs}__{timestamp}'."
        )
    return {
        "persona": match.group("persona"),
        "agent": match.group("agent"),
        "turns": int(match.group("turns")),
        "runs": int(match.group("runs")),
        "timestamp": match.group("timestamp"),
    }


def is_generation_run_folder_basename(name: str) -> bool:
    """True if basename looks like a generation run folder (p_*__a_*...)."""
    return name.startswith("p_") and "__a_" in name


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


def transcript_run_id(run_folder_name: str) -> str:
    """The run ID written into transcript filenames.

    Until generation moves to the stage-first folders, it comes from the run
    folder name: its timestamp plus the first 12 hex characters of a SHA-256
    of the whole name, so two folders started in the same second still differ.
    A folder with another name, such as one picked for a test, is used as is.
    """
    timestamp = re.search(r"__(\d{8})_(\d{6})$", run_folder_name)
    if timestamp is None:
        return run_folder_name
    digest = sha256(run_folder_name.encode()).hexdigest()[:12]
    return f"{timestamp[1]}-{timestamp[2]}_{digest}"


def _encode_field(value: str) -> str:
    """Make a value safe inside a filename field.

    Percent-encodes path separators, `%`, and other unsafe characters, and any
    underscore that could be read as part of the field separator.
    """
    encoded = quote(value, safe=" -.,'()+@")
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


class Judgment(NamedTuple):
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
