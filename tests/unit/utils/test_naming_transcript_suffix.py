"""Unit tests for transcript run suffix parsing."""

import re

from utils.naming import TRANSCRIPT_RUN_SUFFIX_RE


def _match(suffix: str) -> re.Match[str] | None:
    return TRANSCRIPT_RUN_SUFFIX_RE.search(suffix)


class TestTranscriptRunSuffixRe:
    def test_single_session_suffix(self) -> None:
        m = _match("Persona1_mock-model_run1.txt")
        assert m is not None
        assert m.group("run") == "1"
        assert m.group("session_index") is None
        assert m.group("session_type") is None

    def test_multi_session_suffix(self) -> None:
        m = _match("Persona1_mock-model_run1_s1_intake.txt")
        assert m is not None
        assert m.group("run") == "1"
        assert m.group("session_index") == "1"
        assert m.group("session_type") == "intake"

    def test_multi_session_with_workflow_in_stem(self) -> None:
        m = _match("Persona1_mock-model_workflow_run1_s2_coaching.txt")
        assert m is not None
        assert m.group("run") == "1"
        assert m.group("session_index") == "2"
        assert m.group("session_type") == "coaching"


def test_name_first_transcript_and_judgment_preserve_original_identity():
    from judge.score_utils import (
        extract_conversation_filename_from_tsv,
        parse_judge_metadata_from_evaluation_tsv_filename,
    )
    from judge.utils import extract_persona_name_from_filename
    from utils.naming import (
        TranscriptName,
        build_transcript_stem,
        judge_evaluation_tsv_filename,
        parse_transcript_filename,
        transcript_filename,
    )

    info = TranscriptName(
        "Mary J.__/É",
        2,
        "gpt-5.4",
        "org/user_model",
        "SI",
        "20261015-194125_3f9a1c",
        session_index=2,
        session_type="follow_up",
    )
    filename = transcript_filename(build_transcript_stem(info))
    evaluation = judge_evaluation_tsv_filename(filename, "host/judge_model:v2", 3)
    assert "/" not in filename
    assert parse_transcript_filename(filename) == info
    assert extract_conversation_filename_from_tsv(evaluation) == filename
    assert extract_persona_name_from_filename(evaluation) == info.name
    assert parse_judge_metadata_from_evaluation_tsv_filename(evaluation) == (
        "host/judge_model:v2",
        3,
    )
