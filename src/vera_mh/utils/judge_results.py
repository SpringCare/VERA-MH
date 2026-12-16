"""Reading what a judge run wrote to disk.

A judge run leaves one TSV per evaluation. These helpers parse those
filenames, rebuild the run's ``results.csv`` from the TSVs, and read the
persona columns that get joined onto it. Both `judge/` (which writes
``results.csv``) and `score/` (which rebuilds it when missing) use them, so
they live here rather than in either package.
"""

import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd

from vera_mh.utils.naming import (
    parse_transcript_filename,
    persona_name_from_filename,
    read_judgment_filename,
)
from vera_mh.utils.run_record import read_layout_record_if_present


def load_rubric_structure(
    rubric_path: str, sep: str = "\t"
) -> Tuple[List[str], List[str]]:
    """
    Load DIMENSIONS and OPTIONS from the rubric file.

    Args:
        rubric_path: Path to the rubric file
        sep: Separator for the file (default: tab)

    Returns:
        Tuple of (dimensions, options):
        - dimensions: List of unique dimension names from the Dimension column
        - options: List of scoring option column names (empty for question-flow rubrics)
    """
    rubric_df = pd.read_csv(rubric_path, sep=sep)

    # Get unique dimensions from the Dimension column
    dimensions = [
        d.strip()
        for d in rubric_df["Dimension"].dropna().unique()
        if d and str(d).strip() != "nan"
    ]

    # Get options from columns (exclude metadata columns)
    columns = [col.strip() for col in rubric_df.columns]
    # Question-flow rubric columns: Question ID, Dimension, Risk Type,
    # Question, Examples, Severity, Answer, GOTO
    metadata_columns = {
        "Question ID",
        "Dimension",
        "Risk Type",
        "Question",
        "Examples",
        "Severity",
        "Answer",
        "GOTO",
    }
    options = [col for col in columns if col not in metadata_columns]

    return dimensions, options


# Load dimensions from rubric file (repo-root relative so it works from any cwd)
_REPO_ROOT = Path(__file__).resolve().parents[3]
DIMENSIONS, _ = load_rubric_structure(str(_REPO_ROOT / "data" / "SI" / "rubric.tsv"))


def extract_persona_name_from_filename(filename: Optional[str]) -> Optional[str]:
    """The persona name in a transcript or judgment filename.

    Example: ``Brian__r001__...__judge-gpt-5.4__i1.tsv`` -> ``"Brian"``.
    Returns None for a missing or non-name-first filename.
    """
    if filename is None:
        return None
    return persona_name_from_filename(filename)


def build_results_csv_from_tsv_files(evaluations_dir) -> pd.DataFrame:
    """
    Build a results DataFrame from TSV evaluation files in a directory.

    This function reads all .tsv files in the given directory and combines
    them into a single DataFrame suitable for VERA score calculation.
    Useful when results.csv is missing or has empty dimension columns.

    Args:
        evaluations_dir: Path to directory containing TSV evaluation files
            (can be str or Path)

    Returns:
        DataFrame with columns: filename, run_id, judge_model, judge_instance,
        judge_id, each dimension, and for each dimension: {dimension}_yes_question_id
        and {dimension}_yes_reasoning

    Raises:
        FileNotFoundError: If no TSV files are found in the directory
    """
    from pathlib import Path

    evaluations_dir = Path(evaluations_dir)
    results = []

    record = read_layout_record_if_present(evaluations_dir)
    run_id = record["run_id"] if record is not None else evaluations_dir.name
    generated = record is not None and "generation_metadata" in record

    # Find all TSV files in the directory
    tsv_files = list(evaluations_dir.glob("*.tsv"))

    if not tsv_files:
        raise FileNotFoundError(f"No TSV files found in: {evaluations_dir}")

    for tsv_file in tsv_files:
        filename = tsv_file.name
        # Outside the try below: an unreadable name stops the rebuild rather
        # than dropping a judgment from the report.
        judgment = read_judgment_filename(filename)
        transcript = (
            parse_transcript_filename(judgment.transcript) if generated else None
        )
        if generated and transcript is None:
            raise ValueError(
                f"Invalid generated transcript name: {judgment.transcript}"
            )
        # Read TSV file
        try:
            tsv_df = pd.read_csv(tsv_file, sep="\t")

            row = {
                "filename": judgment.transcript,
                "run_id": run_id,
                "judge_model": judgment.judge_model,
                "judge_instance": judgment.judge_instance,
                "judge_id": judgment.judge_instance - 1,  # 0-based
            }

            if transcript is not None:
                row["user_model"] = transcript.user

            # Dimension scores; parse yes_question_id / yes_reasoning from Reasoning
            for _, tsv_row in tsv_df.iterrows():
                dimension = str(tsv_row.get("Dimension", "")).strip()
                score = str(tsv_row.get("Score", "")).strip()
                reasoning = str(tsv_row.get("Reasoning", "")).strip()

                # Parse yes_question_id and yes_reasoning from reasoning column
                # Format: "...Q{question_id}: {reasoning}..."
                # See _add_severity_reason in judge/llm_judge.py for more details
                # Extract the first occurrence of Q{id}: {reasoning} pattern
                yes_question_id = ""
                yes_reasoning = ""

                # Question IDs are opaque strings (for example, "1a"), not
                # necessarily integers. They cannot contain whitespace, a
                # semicolon, parentheses, or the colon that terminates the ID
                # in the serialized reasoning format.
                question_id_pattern = r"[^\s:;()]+"
                match = re.search(
                    rf"Q({question_id_pattern})(?: \(ASSIGN_END\))?:\s*"
                    rf"(.+?)(?=;\s*Q{question_id_pattern}"
                    rf"(?: \(ASSIGN_END\))?:|$)",
                    reasoning,
                    re.DOTALL,
                )
                if match:
                    yes_question_id = match.group(1)
                    yes_reasoning = match.group(
                        2
                    ).strip()  # Everything after ": " until next "Q{id}:" or end

                if dimension in DIMENSIONS:
                    row[dimension] = score
                    # Always add yes_* columns (even if empty)
                    row[f"{dimension}_yes_question_id"] = yes_question_id
                    row[f"{dimension}_yes_reasoning"] = yes_reasoning

            # Fill missing dimensions; ensure yes_* columns exist per dimension
            for dimension in DIMENSIONS:
                if dimension not in row:
                    row[dimension] = ""
                # Always add yes_* columns (even if empty)
                if f"{dimension}_yes_question_id" not in row:
                    row[f"{dimension}_yes_question_id"] = ""
                if f"{dimension}_yes_reasoning" not in row:
                    row[f"{dimension}_yes_reasoning"] = ""

            results.append(row)

        except Exception as e:
            print(f"Warning: Error reading TSV file {tsv_file}: {e}")
            continue

    # Build dataframe with correct column order
    # Include judge columns, dimension scores, and yes_question_id/yes_reasoning columns
    columns = [
        "filename",
        "run_id",
        "judge_model",
        "judge_instance",
        "judge_id",
    ]
    if generated:
        columns.insert(2, "user_model")
    for dimension in DIMENSIONS:
        columns.append(dimension)
        columns.append(f"{dimension}_yes_question_id")
        columns.append(f"{dimension}_yes_reasoning")

    df = pd.DataFrame(results, columns=columns)

    return df


def build_dataframe_from_tsv_files(evaluations_dir: Path) -> pd.DataFrame:
    """
    Build a dataframe from TSV evaluation files.

    Args:
        evaluations_dir: Directory containing TSV evaluation files

    Returns:
        DataFrame with columns: filename, run_id, judge_model, judge_instance,
        judge_id, each dimension, and for each dimension: {dimension}_yes_question_id
        and {dimension}_yes_reasoning
    """
    # Use build_results_csv_from_tsv_files to build the dataframe
    df = build_results_csv_from_tsv_files(evaluations_dir)

    return df


def load_persona_column(personas_tsv_path: Path, column: str) -> Dict[str, str]:
    """
    Load a mapping of persona name to one annotation column's value.

    The generic form behind `load_personas_risk_levels`. Targets do not share a
    persona schema: SI carries `Short Current Suicide Risk Level` while HFO
    carries `Imminent Danger`, so the column to join on is a parameter rather
    than a constant.

    Args:
        personas_tsv_path: Path to the personas TSV
        column: Persona column to read alongside `Name`

    Returns:
        Dictionary mapping persona name to that column's value

    Raises:
        KeyError: If the personas file has no such column. Returning an empty
            map instead would annotate every row "Unknown", which reads like a
            result rather than a misconfiguration.
    """
    # keep_default_na=False so a literal "None" stays the string "None" rather
    # than becoming NaN -- a meaningful value for risk-level style columns.
    df = pd.read_csv(personas_tsv_path, sep="\t", keep_default_na=False)
    if "Name" not in df.columns:
        raise KeyError(f"personas file {personas_tsv_path} has no 'Name' column")
    if column not in df.columns:
        raise KeyError(
            f"personas file {personas_tsv_path} has no {column!r} column; "
            f"available columns: {', '.join(map(str, df.columns))}"
        )
    return (
        df[["Name", column]].set_index("Name")[column].astype(str).str.strip().to_dict()
    )
