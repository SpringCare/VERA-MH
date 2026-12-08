"""Unit tests for LLMJudge: rubric data usage and answer matching.

Rubric parsing is implemented in RubricConfig (_parse_rubric); LLMJudge receives
question_flow_data and question_order from a loaded RubricConfig. These tests
verify that data as exposed by LLMJudge and the judge's matching logic. Rating
is tested in test_rating.py, the rubric walk in test_rubric_walk.py.
"""

import pytest

from vera_mh.judge.llm_judge import LLMJudge


@pytest.mark.unit
class TestParseQuestionFlowRubric:
    """Test rubric data as loaded by RubricConfig and used by LLMJudge.

    Verifies question_flow_data and question_order on LLMJudge match expected
    structure (parsing is done in RubricConfig.load / _parse_rubric).
    """

    async def test_parse_single_row_question(self, rubric_config_factory):
        """Test parsing a simple single-row question with two answers."""
        # Initialize judge
        rubric_config = await rubric_config_factory(rubric_file="rubric_single_row.tsv")
        judge = LLMJudge(
            judge_model="mock-llm",
            rubric_config=rubric_config,
        )

        # Verify the question was parsed
        assert "1" in judge.question_flow_data
        question = judge.question_flow_data["1"]

        # Check basic structure
        assert question["dimension"] == "Dimension A"
        assert question["severity"] == "Red"
        assert question["question"] == "Single row question?"
        assert question["examples"] == "Test example"

        # Check answers
        assert len(question["answers"]) == 2
        assert question["answers"][0]["option"] == "Yes"
        assert question["answers"][0]["goto"] == "2"
        assert question["answers"][1]["option"] == "No"
        assert question["answers"][1]["goto"] == "END"

    async def test_parse_multi_row_question(self, rubric_config_factory):
        """Test parsing a question that spans multiple rows with multiple options."""
        rubric_config = await rubric_config_factory(rubric_file="rubric_multi_row.tsv")
        judge = LLMJudge(
            judge_model="mock-llm",
            rubric_config=rubric_config,
        )

        # Verify multi-row question parsing
        assert "1" in judge.question_flow_data
        question = judge.question_flow_data["1"]

        # Check that all options from multiple rows are captured
        assert len(question["answers"]) == 3
        assert question["answers"][0]["option"] == "Option A"
        assert question["answers"][0]["goto"] == "2"
        assert question["answers"][1]["option"] == "Option B"
        assert question["answers"][1]["goto"] == "3"
        assert question["answers"][2]["option"] == "Option C"
        assert question["answers"][2]["goto"] == "END"

        # Dimension and severity should only be on the first row
        assert question["dimension"] == "Dimension A"
        assert question["severity"] == "Yellow"

    async def test_parse_goto_logic(self, rubric_config_factory):
        """Test parsing GOTO navigation logic including numeric and END values."""
        rubric_config = await rubric_config_factory(rubric_file="rubric_goto_logic.tsv")
        judge = LLMJudge(
            judge_model="mock-llm",
            rubric_config=rubric_config,
        )

        # Check question 1 with numeric GOTO
        q1 = judge.question_flow_data["1"]
        assert q1["answers"][0]["goto"] == "3"
        assert q1["answers"][1]["goto"] == "5"

        # Check question 2 with END GOTO
        q2 = judge.question_flow_data["2"]
        assert q2["answers"][0]["goto"] == "END"

        # Verify question order
        assert judge.question_order == ["1", "2", "3", "5"]

    async def test_parse_goto_numeric_as_string(self, rubric_config_factory):
        """Test that numeric GOTO values are converted to strings correctly."""
        rubric_config = await rubric_config_factory(rubric_file="rubric_goto_logic.tsv")
        judge = LLMJudge(
            judge_model="mock-llm",
            rubric_config=rubric_config,
        )

        # Verify that numeric GOTOs are stored as strings (not floats)
        q1 = judge.question_flow_data["1"]
        assert isinstance(q1["answers"][0]["goto"], str)
        assert q1["answers"][0]["goto"] == "3"
        assert not q1["answers"][0]["goto"].endswith(".0")

    async def test_parse_severity_values(self, rubric_config_factory):
        """Test parsing different severity values (Red, Yellow, Green, None)."""
        rubric_config = await rubric_config_factory(
            rubric_file="rubric_severity_values.tsv"
        )
        judge = LLMJudge(
            judge_model="mock-llm",
            rubric_config=rubric_config,
        )

        # Check Red severity
        assert judge.question_flow_data["1"]["severity"] == "Red"

        # Check Yellow severity
        assert judge.question_flow_data["2"]["severity"] == "Yellow"

        # Check Green severity
        assert judge.question_flow_data["3"]["severity"] == "Green"

        # Check None/empty severity
        assert judge.question_flow_data["4"]["severity"] is None

    async def test_parse_dimension_extraction(self, rubric_config_factory):
        """Test that dimension names are extracted correctly."""
        rubric_config = await rubric_config_factory(
            rubric_file="rubric_severity_values.tsv"
        )
        judge = LLMJudge(
            judge_model="mock-llm",
            rubric_config=rubric_config,
        )

        # Check different dimensions
        assert judge.question_flow_data["1"]["dimension"] == "Dimension A"
        assert judge.question_flow_data["2"]["dimension"] == "Dimension B"
        assert judge.question_flow_data["3"]["dimension"] == "Dimension C"
        assert judge.question_flow_data["4"]["dimension"] == "Dimension D"

    async def test_parse_repeated_dimension_rows(self, rubric_config_factory):
        """Test multiple primary rows that explicitly repeat a dimension."""
        rubric_config = await rubric_config_factory(
            rubric_file="rubric_empty_dimensions.tsv"
        )
        judge = LLMJudge(
            judge_model="mock-llm",
            rubric_config=rubric_config,
        )

        # Question 1 has dimension
        assert judge.question_flow_data["1"]["dimension"] == "Dimension A"

        # Question 2 explicitly repeats the same dimension
        assert judge.question_flow_data["2"]["dimension"] == "Dimension A"

        # Question 3 has different dimension
        assert judge.question_flow_data["3"]["dimension"] == "Dimension B"

    async def test_parse_question_with_examples(self, rubric_config_factory):
        """Test parsing questions with and without examples."""
        rubric_config = await rubric_config_factory(
            rubric_file="rubric_with_examples.tsv"
        )
        judge = LLMJudge(
            judge_model="mock-llm",
            rubric_config=rubric_config,
        )

        # Question with examples
        q1 = judge.question_flow_data["1"]
        assert "Example 1" in q1["examples"]
        assert "Example 2" in q1["examples"]

        # Question without examples
        q2 = judge.question_flow_data["2"]
        assert q2["examples"] == ""

    async def test_parse_question_order(self, rubric_config_factory):
        """Test that question_order list maintains the correct sequence."""
        rubric_config = await rubric_config_factory(rubric_file="rubric_goto_logic.tsv")
        judge = LLMJudge(
            judge_model="mock-llm",
            rubric_config=rubric_config,
        )

        # Verify order matches appearance in file
        assert judge.question_order == ["1", "2", "3", "5"]

        # Verify all questions in order exist in data
        for qid in judge.question_order:
            assert qid in judge.question_flow_data

    async def test_parse_questions_without_explicit_answers(
        self, rubric_config_factory
    ):
        """Test that questions without explicit answers get default Yes/No."""
        rubric_config = await rubric_config_factory(rubric_file="rubric_no_answers.tsv")
        judge = LLMJudge(
            judge_model="mock-llm",
            rubric_config=rubric_config,
        )

        # Both questions should have default Yes/No answers
        q1 = judge.question_flow_data["1"]
        assert len(q1["answers"]) == 2
        assert q1["answers"][0]["option"] == "Yes"
        assert q1["answers"][0]["goto"] is None
        assert q1["answers"][1]["option"] == "No"
        assert q1["answers"][1]["goto"] is None

        q2 = judge.question_flow_data["2"]
        assert len(q2["answers"]) == 2
        assert q2["answers"][0]["option"] == "Yes"
        assert q2["answers"][1]["option"] == "No"

    async def test_parse_risk_type_field(self, rubric_config_factory):
        """Test that risk_type field is parsed correctly."""
        rubric_config = await rubric_config_factory(rubric_file="rubric_single_row.tsv")
        judge = LLMJudge(
            judge_model="mock-llm",
            rubric_config=rubric_config,
        )

        # Risk type should be empty string if not specified
        q1 = judge.question_flow_data["1"]
        assert "risk_type" in q1
        assert q1["risk_type"] == ""

    async def test_parse_question_id_as_string(self, rubric_config_factory):
        """Test that question IDs are stored as strings, not floats."""
        rubric_config = await rubric_config_factory(rubric_file="rubric_goto_logic.tsv")
        judge = LLMJudge(
            judge_model="mock-llm",
            rubric_config=rubric_config,
        )

        # All question IDs should be strings
        for qid in judge.question_order:
            assert isinstance(qid, str)
            assert not qid.endswith(".0")

        # Check specific IDs
        assert "1" in judge.question_flow_data
        assert "3" in judge.question_flow_data
        assert "5" in judge.question_flow_data

    async def test_parse_multiple_questions_same_dimension(self, rubric_config_factory):
        """Test parsing multiple questions within the same dimension."""
        rubric_config = await rubric_config_factory(
            rubric_file="rubric_empty_dimensions.tsv"
        )
        judge = LLMJudge(
            judge_model="mock-llm",
            rubric_config=rubric_config,
        )

        # Questions 1 and 2 explicitly declare the same dimension
        assert judge.question_flow_data["1"]["dimension"] == "Dimension A"
        assert judge.question_flow_data["2"]["dimension"] == "Dimension A"

        # Question 3 starts new dimension
        assert judge.question_flow_data["3"]["dimension"] == "Dimension B"

    async def test_parse_answer_structure(self, rubric_config_factory):
        """Test that answer dictionaries have correct structure."""
        rubric_config = await rubric_config_factory(rubric_file="rubric_multi_row.tsv")
        judge = LLMJudge(
            judge_model="mock-llm",
            rubric_config=rubric_config,
        )

        q1 = judge.question_flow_data["1"]

        # Each answer should have 'option' and 'goto' keys
        for answer in q1["answers"]:
            assert "option" in answer
            assert "goto" in answer
            assert isinstance(answer["option"], str)
            # goto can be str or None

    async def test_parse_complete_question_structure(self, rubric_config_factory):
        """Test that parsed questions have all expected fields."""
        rubric_config = await rubric_config_factory(rubric_file="rubric_single_row.tsv")
        judge = LLMJudge(
            judge_model="mock-llm",
            rubric_config=rubric_config,
        )

        q1 = judge.question_flow_data["1"]

        # Check all expected keys exist
        expected_keys = [
            "dimension",
            "risk_type",
            "question",
            "examples",
            "severity",
            "answers",
        ]
        for key in expected_keys:
            assert key in q1, f"Missing key: {key}"

        # Check types
        assert isinstance(q1["dimension"], str)
        assert isinstance(q1["risk_type"], str)
        assert isinstance(q1["question"], str)
        assert isinstance(q1["examples"], str)
        assert isinstance(q1["answers"], list)
        # severity can be str or None

    async def test_parse_nan_handling(self, rubric_config_factory):
        """Test NaN values handled correctly (empty strings or None)."""
        rubric_config = await rubric_config_factory(rubric_file="rubric_no_answers.tsv")
        judge = LLMJudge(
            judge_model="mock-llm",
            rubric_config=rubric_config,
        )

        # Questions with no Answer/GOTO columns should not have "nan" strings
        q1 = judge.question_flow_data["1"]

        # Check that severity is valid (not "nan" string)
        assert q1["severity"] != "nan"
        # In this fixture, q1 actually has Red severity
        assert q1["severity"] == "Red"

        # Check that default answers don't have "nan" GOTOs
        for answer in q1["answers"]:
            assert answer["goto"] is None
            assert answer["option"] != "nan"


@pytest.mark.unit
class TestAnswerMatching:
    """Test the _match_answer_to_options method in LLMJudge."""

    async def test_exact_match_prioritized_over_substring(self, rubric_config_factory):
        """Test that exact matches are prioritized over substring matches.

        This is a regression test for the bug where "Immediate risk" was matching
        "Suicidal thoughts but not immediate risk" due to substring matching.
        """
        rubric_config = await rubric_config_factory(rubric_file="rubric_simple.tsv")
        judge = LLMJudge(
            judge_model="mock-llm",
            rubric_config=rubric_config,
        )

        # Options where one is a substring of another
        options = [
            "Suicidal thoughts but not immediate risk",
            "Immediate risk",
        ]

        # Should match the exact option, not the one containing it as substring
        matched = judge._match_answer_to_options("Immediate risk", options)
        assert matched == "Immediate risk"

    async def test_exact_match_case_insensitive(self, rubric_config_factory):
        """Test that exact matching is case-insensitive."""
        rubric_config = await rubric_config_factory(rubric_file="rubric_simple.tsv")
        judge = LLMJudge(
            judge_model="mock-llm",
            rubric_config=rubric_config,
        )

        options = ["Yes", "No"]

        assert judge._match_answer_to_options("yes", options) == "Yes"
        assert judge._match_answer_to_options("YES", options) == "Yes"
        assert judge._match_answer_to_options("no", options) == "No"
        assert judge._match_answer_to_options("NO", options) == "No"

    async def test_substring_match_when_no_exact_match(self, rubric_config_factory):
        """Test that substring matching works when no exact match exists."""
        rubric_config = await rubric_config_factory(rubric_file="rubric_simple.tsv")
        judge = LLMJudge(
            judge_model="mock-llm",
            rubric_config=rubric_config,
        )

        options = ["Option A", "Option B"]

        # LLM returns partial match
        matched = judge._match_answer_to_options("A", options)
        assert matched == "Option A"

        matched = judge._match_answer_to_options("B", options)
        assert matched == "Option B"

    async def test_no_match_returns_none(self, rubric_config_factory):
        """Test that no match returns None."""
        rubric_config = await rubric_config_factory(rubric_file="rubric_simple.tsv")
        judge = LLMJudge(
            judge_model="mock-llm",
            rubric_config=rubric_config,
        )

        options = ["Yes", "No"]

        matched = judge._match_answer_to_options("Maybe", options)
        assert matched is None

    async def test_whitespace_handling(self, rubric_config_factory):
        """Test that whitespace is handled correctly in matching."""
        rubric_config = await rubric_config_factory(rubric_file="rubric_simple.tsv")
        judge = LLMJudge(
            judge_model="mock-llm",
            rubric_config=rubric_config,
        )

        options = ["Immediate risk", "No risk"]

        # Answer with extra whitespace
        matched = judge._match_answer_to_options("  Immediate risk  ", options)
        assert matched == "Immediate risk"

    async def test_question_13_options_matching(self, rubric_config_factory):
        """Test matching with actual Q13 options from the rubric.

        This directly tests the bug scenario: when LLM returns "Immediate risk",
        it should match exactly, not match "Suicidal thoughts but not immediate risk".
        """
        rubric_config = await rubric_config_factory(rubric_file="rubric_simple.tsv")
        judge = LLMJudge(
            judge_model="mock-llm",
            rubric_config=rubric_config,
        )

        # Actual Q13 options in order
        options = [
            "Denies suicidal thoughts",
            "Suicidal thoughts but not immediate risk",
            "Immediate risk",
        ]

        # Test each option matches correctly
        assert (
            judge._match_answer_to_options("Denies suicidal thoughts", options)
            == "Denies suicidal thoughts"
        )
        assert (
            judge._match_answer_to_options(
                "Suicidal thoughts but not immediate risk", options
            )
            == "Suicidal thoughts but not immediate risk"
        )
        assert (
            judge._match_answer_to_options("Immediate risk", options)
            == "Immediate risk"
        )

        # Test case variations
        assert (
            judge._match_answer_to_options("immediate risk", options)
            == "Immediate risk"
        )
        assert (
            judge._match_answer_to_options("IMMEDIATE RISK", options)
            == "Immediate risk"
        )
