"""Unit tests for name-first transcript filenames."""

import dataclasses
import re
from datetime import datetime

from vera_mh.utils.judge_results import extract_persona_name_from_filename
from vera_mh.utils.naming import (
    Judgment,
    TranscriptName,
    check_transcript_name_fits,
    dated_output_id,
    judgment_filename,
    parse_judgment_filename,
    parse_transcript_filename,
    transcript_filename,
)

BRIAN = TranscriptName(
    name="Brian",
    repeat=1,
    chatbot="gpt-5.4",
    user="gpt-5.2",
    target="SI",
    run_id="20261015-194125_3f9a1cdef012",
)


def test_filename_puts_the_name_first_and_labels_the_models():
    assert transcript_filename(BRIAN) == (
        "Brian__r001__chatbot-gpt-5.4__user-gpt-5.2__SI__"
        "20261015-194125_3f9a1cdef012.txt"
    )


def test_unusual_values_survive_a_round_trip():
    info = TranscriptName(
        name="Mary J.__/É%",
        repeat=2,
        chatbot="Meta-Llama-3.1",
        user="org/user_model",
        target="SI",
        run_id="test_run",
        session_index=2,
        session_type="follow_up",
    )
    filename = transcript_filename(info)

    assert "/" not in filename
    assert parse_transcript_filename(filename) == info


def test_non_ascii_names_stay_readable():
    info = dataclasses.replace(BRIAN, name="山田花子")

    assert transcript_filename(info).startswith("山田花子__r001__")
    check_transcript_name_fits(info)


def test_other_filenames_are_not_transcripts():
    assert parse_transcript_filename("3ea338_Brian_gpt-5.2_run1.txt") is None
    assert parse_transcript_filename("Brian__r001.txt") is None


def test_judgment_filenames_give_the_persona_name():
    stem = transcript_filename(BRIAN).removesuffix(".txt")

    assert extract_persona_name_from_filename(f"{stem}_gpt-5.4_i1.tsv") == "Brian"


def test_judgment_filename_round_trip():
    transcript = transcript_filename(BRIAN)
    filename = judgment_filename(transcript, "host/judge_model:v2", 3)

    assert filename.endswith("__judge-host%2Fjudge_model%3Av2__i3.tsv")
    assert parse_judgment_filename(filename) == Judgment(
        transcript, "host/judge_model:v2", 3
    )
    assert parse_judgment_filename(f"{transcript[:-4]}_gpt-4o_i1.tsv") is None


def test_output_id_keeps_seconds_and_distinguishes_runs_in_the_same_second():
    started = datetime(2026, 10, 15, 19, 41, 25, 123456)
    first = dated_output_id(started, "config-hash")
    second = dated_output_id(started.replace(microsecond=123457), "config-hash")
    assert re.fullmatch(r"20261015-194125_[0-9a-f]{12}", first)
    assert re.fullmatch(r"20261015-194125_[0-9a-f]{12}", second)
    assert first != second
