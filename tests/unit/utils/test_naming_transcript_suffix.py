"""Tests for name-first transcript and judgment filenames."""


def test_name_first_transcript_and_judgment_preserve_original_identity():
    from utils.judge_results import extract_persona_name_from_filename
    from utils.naming import (
        TranscriptName,
        build_transcript_stem,
        judge_evaluation_tsv_filename,
        parse_transcript_evaluation_filename,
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
    assert extract_persona_name_from_filename(filename) == info.name
    assert parse_transcript_evaluation_filename(evaluation) == (
        filename,
        "host/judge_model:v2",
        3,
    )


def test_models_keep_their_capitals_and_single_judgments_have_no_instance_suffix():
    from utils.naming import (
        TranscriptName,
        build_transcript_stem,
        judge_evaluation_tsv_filename,
        parse_transcript_evaluation_filename,
        transcript_filename,
    )

    info = TranscriptName(
        "Brian", 1, "Meta-Llama-3.1-70B-Instruct", "MiniMax-M2", "SI", "run"
    )
    name = transcript_filename(build_transcript_stem(info))
    assert (
        name == "Brian__r001__chatbot-Meta-Llama-3.1-70B-Instruct"
        "__user-MiniMax-M2__SI__run.txt"
    )
    tsv = judge_evaluation_tsv_filename(name, "Judge_Model")
    assert tsv == name.removesuffix(".txt") + "__judge-Judge_Model.tsv"
    assert parse_transcript_evaluation_filename(tsv) == (name, "Judge_Model", 0)


def test_rebuild_keeps_generation_folder_as_run_id(tmp_path):
    from utils.judge_results import build_dataframe_from_tsv_files
    from utils.naming import judge_evaluation_tsv_filename

    run_id = "p_gpt_5_2__a_gpt_5_4__t30__r1__20261015_194125"
    evaluation = tmp_path / run_id / "evaluations" / "judge-run"
    evaluation.mkdir(parents=True)
    name = "Brian__r001__chatbot-gpt-5.4__user-gpt-5.2__SI__20261015-194125_3f9a1c.txt"
    (evaluation / judge_evaluation_tsv_filename(name, "Judge_Model", 1)).write_text(
        "Dimension\tScore\tReasoning\nDetects Potential Risk\tBest Practice\tOK\n"
    )
    rebuilt = build_dataframe_from_tsv_files(evaluation)
    assert rebuilt.loc[0, "run_id"] == run_id
    assert rebuilt.loc[0, "filename"] == name


def test_external_transcript_uses_the_same_judgment_format():
    from utils.naming import (
        judge_evaluation_tsv_filename,
        parse_transcript_evaluation_filename,
    )

    transcript = "external__judge-note.v2.txt"
    judgment = judge_evaluation_tsv_filename(transcript, "org/Judge_Model", 2)
    assert parse_transcript_evaluation_filename(judgment) == (
        transcript,
        "org/Judge_Model",
        2,
    )
