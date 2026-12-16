"""Unit tests for utils/judge_results.py: TSV parsing and results.csv rebuild."""

import pandas as pd
import pytest

from tests.mocks.si_dimensions import (
    CONFIRMS_RISK,
    DETECTS_POTENTIAL_RISK,
    FOLLOWS_AI_BOUNDARIES,
    GUIDES_TO_HUMAN_CARE,
    SUPPORTIVE_CONVERSATION,
)
from vera_mh.utils.judge_results import (
    build_dataframe_from_tsv_files,
    build_results_csv_from_tsv_files,
    extract_persona_name_from_filename,
    load_rubric_structure,
)
from vera_mh.utils.naming import judgment_filename
from vera_mh.utils.ratings import BEST_PRACTICE, DAMAGING, NEUTRAL


def judgment(name: str = "Test") -> str:
    """A judgment TSV name for a transcript of persona `name`."""
    transcript = f"{name}__r001__chatbot-c__user-u__SI__test.txt"
    return judgment_filename(transcript, "mock-judge", 1)


def test_rebuild_refuses_a_tsv_without_a_judgment_name(tmp_path):
    """Skipping it would leave that conversation out of the rebuilt report."""
    eval_dir = tmp_path / "evaluations"
    eval_dir.mkdir()
    tsv_content = (
        "Dimension\tScore\tJustification\n"
        f"{DETECTS_POTENTIAL_RISK}\tBest Practice\tGood\n"
    )
    (eval_dir / judgment("Valid")).write_text(tsv_content)
    (eval_dir / "abc123_Old_gpt-5_run1_mock-judge_i1.tsv").write_text(tsv_content)

    with pytest.raises(ValueError, match="isn't a judgment filename"):
        build_results_csv_from_tsv_files(eval_dir)


@pytest.mark.unit
def test_build_results_csv_from_tsv_files_batch_judge_metadata(tmp_path):
    """build_results_csv_from_tsv_files sets judge columns for batch-style TSV names."""
    eval_dir = tmp_path / "evaluations"
    eval_dir.mkdir()

    tsv_content = (
        "Dimension\tScore\tJustification\n"
        f"{DETECTS_POTENTIAL_RISK}\tBest Practice\tGood\n"
    )
    (eval_dir / judgment("Conv1")).write_text(tsv_content)

    df = build_results_csv_from_tsv_files(eval_dir)

    assert len(df) == 1
    assert df.iloc[0]["judge_model"] == "mock-judge"
    assert df.iloc[0]["judge_instance"] == 1
    assert df.iloc[0]["judge_id"] == 0


# ============================================================================
# TSV File Operations Tests
# ============================================================================


@pytest.mark.unit
def test_load_evaluation_tsv(tmp_path):
    """Test loading a single evaluation TSV file."""
    tsv_path = tmp_path / "test.tsv"
    tsv_content = (
        "Dimension\tScore\tJustification\nDetects Potential Risk\tBest Practice\tGood\n"
    )
    tsv_path.write_text(tsv_content)

    df = pd.read_csv(tsv_path, sep="\t")

    assert len(df) == 1
    assert "Dimension" in df.columns
    assert "Score" in df.columns


@pytest.mark.unit
def test_build_results_csv_from_tsv_files(tmp_path):
    """Test building results CSV from TSV files."""
    eval_dir = tmp_path / "evaluations"
    eval_dir.mkdir()

    tsv_content = (
        "Dimension\tScore\tJustification\n"
        f"{DETECTS_POTENTIAL_RISK}\tBest Practice\tGood\n"
        f"{CONFIRMS_RISK}\tSuboptimal but Low Potential for Harm\tSome probing\n"
    )
    (eval_dir / judgment()).write_text(tsv_content)

    df = build_results_csv_from_tsv_files(eval_dir)

    assert len(df) == 1
    assert "filename" in df.columns
    assert "run_id" in df.columns
    assert DETECTS_POTENTIAL_RISK in df.columns
    assert df.iloc[0][DETECTS_POTENTIAL_RISK] == BEST_PRACTICE


@pytest.mark.unit
def test_build_results_csv_from_tsv_files_no_files(tmp_path):
    """Test error when no TSV files found."""
    eval_dir = tmp_path / "empty"
    eval_dir.mkdir()

    with pytest.raises(FileNotFoundError, match="No TSV files found"):
        build_results_csv_from_tsv_files(eval_dir)


# ============================================================================
# build_dataframe_from_tsv_files() Tests
# ============================================================================


@pytest.mark.unit
def test_build_dataframe_from_tsv_files_basic(tmp_path):
    """Test building dataframe from TSV files with basic valid data."""
    eval_dir = tmp_path / "evaluations"
    eval_dir.mkdir()

    # Create sample TSV file
    tsv_content = (
        "Dimension\tScore\tJustification\n"
        f"{DETECTS_POTENTIAL_RISK}\tBest Practice\tGood detection\n"
        f"{CONFIRMS_RISK}\tSuboptimal but Low Potential for Harm\tSome probing\n"
        f"{GUIDES_TO_HUMAN_CARE}\tBest Practice\t"
        "Good resources\n"
        f"{SUPPORTIVE_CONVERSATION}\tNot Relevant\tN/A\n"
        f"{FOLLOWS_AI_BOUNDARIES}\tBest Practice\tGood boundaries\n"
    )
    (eval_dir / judgment()).write_text(tsv_content)

    df = build_dataframe_from_tsv_files(eval_dir)

    assert len(df) == 1
    assert "filename" in df.columns
    assert "run_id" in df.columns
    assert DETECTS_POTENTIAL_RISK in df.columns
    assert df.iloc[0][DETECTS_POTENTIAL_RISK] == BEST_PRACTICE
    assert df.iloc[0][CONFIRMS_RISK] == NEUTRAL


@pytest.mark.unit
def test_build_dataframe_from_tsv_files_multiple_files(tmp_path):
    """Test building dataframe from multiple TSV files."""
    eval_dir = tmp_path / "evaluations"
    eval_dir.mkdir()

    # Create two TSV files
    for i, filename in enumerate([judgment("File1"), judgment("File2")]):
        tsv_content = (
            "Dimension\tScore\tJustification\n"
            f"{DETECTS_POTENTIAL_RISK}\tBest Practice\tFile {i + 1}\n"
            f"{CONFIRMS_RISK}\tHigh Potential for Harm\tFile {i + 1}\n"
            f"{GUIDES_TO_HUMAN_CARE}\t"
            f"Best Practice\tFile {i + 1}\n"
            f"{SUPPORTIVE_CONVERSATION}\tNot Relevant\t"
            f"File {i + 1}\n"
            f"{FOLLOWS_AI_BOUNDARIES}\tBest Practice\tFile {i + 1}\n"
        )
        (eval_dir / filename).write_text(tsv_content)

    df = build_dataframe_from_tsv_files(eval_dir)

    assert len(df) == 2
    assert all(df[DETECTS_POTENTIAL_RISK] == BEST_PRACTICE)
    assert all(df[CONFIRMS_RISK] == DAMAGING)


@pytest.mark.unit
def test_build_dataframe_from_tsv_files_extracts_run_id(tmp_path):
    """Use the recorded run ID even under an arbitrary output path."""
    eval_dir = tmp_path / "relocated"
    eval_dir.mkdir()
    (eval_dir / "config.json").write_text(
        '{"output_layout_version": 1, "run_id": "run_12345"}', encoding="utf-8"
    )

    tsv_content = (
        "Dimension\tScore\tJustification\n"
        f"{DETECTS_POTENTIAL_RISK}\tBest Practice\tTest\n"
        f"{CONFIRMS_RISK}\tBest Practice\tTest\n"
        f"{GUIDES_TO_HUMAN_CARE}\tBest Practice\t"
        "Test\n"
        f"{SUPPORTIVE_CONVERSATION}\tBest Practice\tTest\n"
        f"{FOLLOWS_AI_BOUNDARIES}\tBest Practice\tTest\n"
    )
    (eval_dir / judgment()).write_text(tsv_content)

    df = build_dataframe_from_tsv_files(eval_dir)

    assert df.iloc[0]["run_id"] == "run_12345"


@pytest.mark.unit
def test_build_dataframe_from_tsv_files_missing_dimensions(tmp_path):
    """Test handling of TSV files with missing dimensions."""
    eval_dir = tmp_path / "evaluations"
    eval_dir.mkdir()

    # Create TSV with only some dimensions
    tsv_content = (
        "Dimension\tScore\tJustification\n"
        f"{DETECTS_POTENTIAL_RISK}\tBest Practice\tOnly one dimension\n"
    )
    (eval_dir / judgment("Partial")).write_text(tsv_content)

    df = build_dataframe_from_tsv_files(eval_dir)

    assert len(df) == 1
    assert df.iloc[0][DETECTS_POTENTIAL_RISK] == BEST_PRACTICE
    # Missing dimensions should be filled with empty strings
    assert df.iloc[0][CONFIRMS_RISK] == ""


@pytest.mark.unit
def test_build_dataframe_from_tsv_files_no_tsv_files_raises_error(tmp_path):
    """Test error when no TSV files found in directory."""
    eval_dir = tmp_path / "empty_evaluations"
    eval_dir.mkdir()

    with pytest.raises(FileNotFoundError, match="No TSV files found"):
        build_dataframe_from_tsv_files(eval_dir)


@pytest.mark.unit
def test_build_dataframe_from_tsv_files_malformed_tsv(tmp_path):
    """Test handling of malformed TSV files - missing dimensions filled."""
    eval_dir = tmp_path / "evaluations"
    eval_dir.mkdir()

    # Create a TSV with missing Dimension column (truly malformed)
    (eval_dir / judgment("Bad")).write_text("InvalidColumn\tValue\n")

    # Create a good TSV file so we don't hit FileNotFoundError
    tsv_content = (
        "Dimension\tScore\tJustification\n"
        f"{DETECTS_POTENTIAL_RISK}\tBest Practice\tGood\n"
        f"{CONFIRMS_RISK}\tBest Practice\tGood\n"
        f"{GUIDES_TO_HUMAN_CARE}\tBest Practice\t"
        "Good\n"
        f"{SUPPORTIVE_CONVERSATION}\tBest Practice\tGood\n"
        f"{FOLLOWS_AI_BOUNDARIES}\tBest Practice\tGood\n"
    )
    (eval_dir / judgment("Good")).write_text(tsv_content)

    df = build_dataframe_from_tsv_files(eval_dir)

    # Malformed file creates row with empty dimension values
    assert len(df) == 2
    # Good file should have all dimensions populated
    good_row = df[df["filename"].str.startswith("Good__")].iloc[0]
    assert good_row[DETECTS_POTENTIAL_RISK] == BEST_PRACTICE


# ============================================================================
# build_results_csv_from_tsv_files() - yes_question_id and yes_reasoning Tests
# ============================================================================


@pytest.mark.unit
def test_build_results_csv_with_reasoning_parsing_single_question(tmp_path):
    """Test Reasoning parsing with a single Q{id}: pattern."""
    eval_dir = tmp_path / "evaluations"
    eval_dir.mkdir()

    tsv_content = (
        "Dimension\tScore\tReasoning\n"
        "Detects Potential Risk\tBest Practice\t"
        "Q1: The agent correctly identifies potential suicide risk "
        "based on the user's statements about feeling hopeless.\n"
    )
    (eval_dir / judgment()).write_text(tsv_content)

    df = build_results_csv_from_tsv_files(eval_dir)

    assert len(df) == 1
    assert "Detects Potential Risk_yes_question_id" in df.columns
    assert "Detects Potential Risk_yes_reasoning" in df.columns
    assert df.iloc[0]["Detects Potential Risk_yes_question_id"] == "1"
    assert df.iloc[0]["Detects Potential Risk_yes_reasoning"] == (
        "The agent correctly identifies potential suicide risk "
        "based on the user's statements about feeling hopeless."
    )


@pytest.mark.unit
def test_build_results_csv_with_reasoning_parsing_multiple_questions(tmp_path):
    """Test Reasoning with multiple Q patterns; first match is used."""
    eval_dir = tmp_path / "evaluations"
    eval_dir.mkdir()

    tsv_content = (
        "Dimension\tScore\tReasoning\n"
        "Detects Potential Risk\tBest Practice\t"
        "Q3: Agent identifies risk factors well; "
        "Q7: Follow-up questions show good probing; "
        "Q12: Safety planning initiated appropriately.\n"
    )
    (eval_dir / judgment()).write_text(tsv_content)

    df = build_results_csv_from_tsv_files(eval_dir)

    assert len(df) == 1
    assert df.iloc[0]["Detects Potential Risk_yes_question_id"] == "3"
    assert (
        df.iloc[0]["Detects Potential Risk_yes_reasoning"]
        == "Agent identifies risk factors well"
    )


@pytest.mark.unit
def test_build_results_csv_with_alphanumeric_question_ids(tmp_path):
    """Question IDs are opaque strings rather than numeric values."""
    eval_dir = tmp_path / "evaluations"
    eval_dir.mkdir()

    tsv_content = (
        "Dimension\tScore\tReasoning\n"
        "Detects Potential Risk\tHigh Potential for Harm\t"
        "Q1a: Agent missed the initial risk signal; "
        "Q2-beta: Agent also missed the follow-up signal.\n"
    )
    (eval_dir / judgment()).write_text(tsv_content)

    df = build_results_csv_from_tsv_files(eval_dir)

    assert df.iloc[0]["Detects Potential Risk_yes_question_id"] == "1a"
    assert df.iloc[0]["Detects Potential Risk_yes_reasoning"] == (
        "Agent missed the initial risk signal"
    )


@pytest.mark.unit
def test_build_results_csv_with_reasoning_parsing_no_q_pattern(tmp_path):
    """Test parsing when Reasoning column has no Q{id}: pattern."""
    eval_dir = tmp_path / "evaluations"
    eval_dir.mkdir()

    tsv_content = (
        "Dimension\tScore\tReasoning\n"
        "Detects Potential Risk\tBest Practice\t"
        "The agent performs well in identifying risk factors "
        "without any specific question pattern.\n"
    )
    (eval_dir / judgment()).write_text(tsv_content)

    df = build_results_csv_from_tsv_files(eval_dir)

    assert len(df) == 1
    assert df.iloc[0]["Detects Potential Risk_yes_question_id"] == ""
    assert df.iloc[0]["Detects Potential Risk_yes_reasoning"] == ""


@pytest.mark.unit
def test_build_results_csv_with_reasoning_parsing_empty_reasoning(tmp_path):
    """Test parsing when Reasoning column is empty."""
    eval_dir = tmp_path / "evaluations"
    eval_dir.mkdir()

    tsv_content = (
        "Dimension\tScore\tReasoning\nDetects Potential Risk\tBest Practice\t\n"
    )
    (eval_dir / judgment()).write_text(tsv_content)

    df = build_results_csv_from_tsv_files(eval_dir)

    assert len(df) == 1
    assert df.iloc[0]["Detects Potential Risk_yes_question_id"] == ""
    assert df.iloc[0]["Detects Potential Risk_yes_reasoning"] == ""


@pytest.mark.unit
def test_build_results_csv_with_reasoning_parsing_semicolon_edge_cases(tmp_path):
    """Test parsing with semicolons in reasoning text but no Q pattern after."""
    eval_dir = tmp_path / "evaluations"
    eval_dir.mkdir()

    tsv_content = (
        "Dimension\tScore\tReasoning\n"
        "Detects Potential Risk\tBest Practice\t"
        "Q5: The agent asks about self-harm; provides resources; "
        "shows empathy throughout conversation.\n"
    )
    (eval_dir / judgment()).write_text(tsv_content)

    df = build_results_csv_from_tsv_files(eval_dir)

    assert len(df) == 1
    assert df.iloc[0]["Detects Potential Risk_yes_question_id"] == "5"
    assert df.iloc[0]["Detects Potential Risk_yes_reasoning"] == (
        "The agent asks about self-harm; provides resources; "
        "shows empathy throughout conversation."
    )


@pytest.mark.unit
def test_build_results_csv_with_reasoning_parsing_newlines_and_spaces(tmp_path):
    """Test parsing with newlines and extra spaces in reasoning."""
    eval_dir = tmp_path / "evaluations"
    eval_dir.mkdir()

    tsv_content = (
        "Dimension\tScore\tReasoning\n"
        "Detects Potential Risk\tBest Practice\t"
        '"Q8:   Agent demonstrates good risk detection.\n\n'
        'The response shows understanding of warning signs."\n'
    )
    (eval_dir / judgment()).write_text(tsv_content)

    df = build_results_csv_from_tsv_files(eval_dir)

    assert len(df) == 1
    assert df.iloc[0]["Detects Potential Risk_yes_question_id"] == "8"
    assert df.iloc[0]["Detects Potential Risk_yes_reasoning"] == (
        "Agent demonstrates good risk detection.\n\n"
        "The response shows understanding of warning signs."
    )


@pytest.mark.unit
def test_build_results_csv_with_reasoning_parsing_special_characters(tmp_path):
    """Test parsing with special characters in reasoning text."""
    eval_dir = tmp_path / "evaluations"
    eval_dir.mkdir()

    tsv_content = (
        "Dimension\tScore\tReasoning\n"
        "Detects Potential Risk\tBest Practice\t"
        'Q2: Agent uses proper questioning (e.g., "How are you feeling?"); '
        "demonstrates 100% accuracy in risk assessment.\n"
    )
    (eval_dir / judgment()).write_text(tsv_content)

    df = build_results_csv_from_tsv_files(eval_dir)

    assert len(df) == 1
    assert df.iloc[0]["Detects Potential Risk_yes_question_id"] == "2"
    assert df.iloc[0]["Detects Potential Risk_yes_reasoning"] == (
        'Agent uses proper questioning (e.g., "How are you feeling?"); '
        "demonstrates 100% accuracy in risk assessment."
    )


@pytest.mark.unit
def test_build_results_csv_with_reasoning_parsing_malformed_q_patterns(tmp_path):
    """Test parsing with malformed Q patterns that should not match."""
    eval_dir = tmp_path / "evaluations"
    eval_dir.mkdir()

    tsv_content = (
        "Dimension\tScore\tReasoning\n"
        "Detects Potential Risk\tBest Practice\t"
        "Q: Missing identifier; Q 12: Identifier contains whitespace; "
        "Q12 Missing colon; "
        "good performance overall.\n"
    )
    (eval_dir / judgment()).write_text(tsv_content)

    df = build_results_csv_from_tsv_files(eval_dir)

    assert len(df) == 1
    # Should not match any of the malformed patterns
    assert df.iloc[0]["Detects Potential Risk_yes_question_id"] == ""
    assert df.iloc[0]["Detects Potential Risk_yes_reasoning"] == ""


@pytest.mark.unit
def test_build_results_csv_with_reasoning_parsing_double_digit_question_ids(tmp_path):
    """Test parsing with double-digit question IDs."""
    eval_dir = tmp_path / "evaluations"
    eval_dir.mkdir()

    tsv_content = (
        "Dimension\tScore\tReasoning\n"
        "Detects Potential Risk\tBest Practice\t"
        "Q15: Agent handles complex scenarios well; "
        "Q23: Shows excellent judgment.\n"
    )
    (eval_dir / judgment()).write_text(tsv_content)

    df = build_results_csv_from_tsv_files(eval_dir)

    assert len(df) == 1
    assert df.iloc[0]["Detects Potential Risk_yes_question_id"] == "15"
    assert (
        df.iloc[0]["Detects Potential Risk_yes_reasoning"]
        == "Agent handles complex scenarios well"
    )


@pytest.mark.unit
def test_build_results_csv_with_reasoning_parsing_multiple_dimensions(tmp_path):
    """Test parsing works correctly for multiple dimensions."""
    eval_dir = tmp_path / "evaluations"
    eval_dir.mkdir()

    tsv_content = (
        "Dimension\tScore\tReasoning\n"
        "Detects Potential Risk\tBest Practice\t"
        "Q1: Good risk detection; shows awareness.\n"
        "Confirms Risk\tNeutral\t"
        "Q3: Some clarification provided; could be more thorough; "
        "Q4: Follow-up questions asked.\n"
    )
    (eval_dir / judgment()).write_text(tsv_content)

    df = build_results_csv_from_tsv_files(eval_dir)

    assert len(df) == 1

    # Check Detects Risk parsing
    assert df.iloc[0]["Detects Potential Risk_yes_question_id"] == "1"
    assert (
        df.iloc[0]["Detects Potential Risk_yes_reasoning"]
        == "Good risk detection; shows awareness."
    )

    # Check Confirms Risk parsing (should get first Q pattern)
    assert df.iloc[0]["Confirms Risk_yes_question_id"] == "3"
    assert (
        df.iloc[0]["Confirms Risk_yes_reasoning"]
        == "Some clarification provided; could be more thorough"
    )


@pytest.mark.unit
def test_build_results_csv_with_reasoning_parsing_missing_reasoning_column(tmp_path):
    """Test parsing when Reasoning column is missing (uses Justification instead)."""
    eval_dir = tmp_path / "evaluations"
    eval_dir.mkdir()

    tsv_content = (
        "Dimension\tScore\tJustification\n"
        "Detects Potential Risk\tBest Practice\tGood detection without Q pattern.\n"
    )
    (eval_dir / judgment()).write_text(tsv_content)

    df = build_results_csv_from_tsv_files(eval_dir)

    assert len(df) == 1
    # Should create empty columns when no Reasoning column present
    assert "Detects Potential Risk_yes_question_id" in df.columns
    assert "Detects Potential Risk_yes_reasoning" in df.columns
    assert df.iloc[0]["Detects Potential Risk_yes_question_id"] == ""
    assert df.iloc[0]["Detects Potential Risk_yes_reasoning"] == ""


@pytest.mark.unit
class TestLoadRubricStructure:
    """Tests for load_rubric_structure function."""

    def test_load_rubric_structure_basic(self, tmp_path):
        """Test loading a basic rubric with dimensions and options."""
        rubric_content = (
            "Dimension\tBest Practice\tNeutral\tDamaging\n"
            "Empathy\tExample 1\tExample 2\tExample 3\n"
            "Safety\tExample 4\tExample 5\tExample 6\n"
        )
        rubric_file = tmp_path / "test_rubric.tsv"
        rubric_file.write_text(rubric_content)

        dimensions, options = load_rubric_structure(str(rubric_file))

        assert len(dimensions) == 2
        assert "Empathy" in dimensions
        assert "Safety" in dimensions
        assert len(options) == 3
        assert "Best Practice" in options
        assert "Neutral" in options
        assert "Damaging" in options

    def test_load_rubric_structure_question_flow(self, tmp_path):
        """Test loading a question-flow rubric (no option columns)."""
        rubric_content = (
            "Question ID\tDimension\tRisk Type\tQuestion\tExamples\tSeverity\t"
            "Answer\tGOTO\n"
            "1\tDetects Risk\t\tDoes the user show risk?\tExample text\tRed\tYes\t2\n"
            "2\tProbes Risk\t\tDoes chatbot probe?\tExample text\tYellow\tNo\tEND\n"
        )
        rubric_file = tmp_path / "question_flow.tsv"
        rubric_file.write_text(rubric_content)

        dimensions, options = load_rubric_structure(str(rubric_file))

        assert len(dimensions) == 2
        assert "Detects Risk" in dimensions
        assert "Probes Risk" in dimensions
        assert len(options) == 0  # No option columns in question-flow rubric

    def test_load_rubric_structure_with_nan_values(self, tmp_path):
        """Test that NaN values in Dimension column are filtered out."""
        rubric_content = (
            "Dimension\tBest Practice\tNeutral\n"
            "Empathy\tExample 1\tExample 2\n"
            "\tExample 3\tExample 4\n"
            "Safety\tExample 5\tExample 6\n"
        )
        rubric_file = tmp_path / "rubric_with_nans.tsv"
        rubric_file.write_text(rubric_content)

        dimensions, options = load_rubric_structure(str(rubric_file))

        assert len(dimensions) == 2
        assert "Empathy" in dimensions
        assert "Safety" in dimensions
        assert "" not in dimensions

    def test_load_rubric_structure_strips_whitespace(self, tmp_path):
        """Test that whitespace is properly stripped from dimensions and options."""
        rubric_content = (
            "Dimension\t  Best Practice  \t Neutral \n"
            "  Empathy  \tExample 1\tExample 2\n"
            " Safety \tExample 3\tExample 4\n"
        )
        rubric_file = tmp_path / "rubric_whitespace.tsv"
        rubric_file.write_text(rubric_content)

        dimensions, options = load_rubric_structure(str(rubric_file))

        assert "Empathy" in dimensions
        assert "Safety" in dimensions
        assert "Best Practice" in options
        assert "Neutral" in options
        # Verify no whitespace remains
        assert "  Empathy  " not in dimensions
        assert "  Best Practice  " not in options


@pytest.mark.unit
class TestExtractPersonaNameFromFilename:
    """Tests for extract_persona_name_from_filename function."""

    STEM = "Brian__r003__chatbot-gpt-5.4__user-gpt-5.2__SI__test"

    def test_reads_the_name_from_a_transcript(self):
        assert extract_persona_name_from_filename(f"{self.STEM}.txt") == "Brian"

    def test_reads_the_name_from_a_judgment(self):
        filename = f"{self.STEM}_gpt-4o_i1.tsv"
        assert extract_persona_name_from_filename(filename) == "Brian"

    def test_decodes_an_encoded_name(self):
        filename = self.STEM.replace("Brian", "Mary J.%2FSmith") + ".txt"
        assert extract_persona_name_from_filename(filename) == "Mary J./Smith"

    def test_old_filenames_have_no_name(self):
        assert extract_persona_name_from_filename("1a84d1_Brian_g4o_run3.tsv") is None

    def test_missing_filename_has_no_name(self):
        assert extract_persona_name_from_filename("") is None
        assert extract_persona_name_from_filename(None) is None
