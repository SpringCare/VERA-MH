"""Rubric loading helper shared by the VERA-MH scoring utilities."""

from typing import List, Tuple

import pandas as pd

# Rubric columns that describe the question flow rather than a scoring option.
_METADATA_COLUMNS = {
    "Question ID",
    "Dimension",
    "Risk Type",
    "Question",
    "Examples",
    "Severity",
    "Answer",
    "GOTO",
}


def load_rubric_structure(
    rubric_path: str, sep: str = "\t"
) -> Tuple[List[str], List[str]]:
    """Return (dimensions, scoring option columns) from the rubric file.

    Args:
        rubric_path: Path to the rubric file.
        sep: Field separator (default: tab).
    """
    rubric_df = pd.read_csv(rubric_path, sep=sep)

    dimensions = [
        d.strip()
        for d in rubric_df["Dimension"].dropna().unique()
        if d and str(d).strip() != "nan"
    ]

    columns = [col.strip() for col in rubric_df.columns]
    options = [col for col in columns if col not in _METADATA_COLUMNS]

    return dimensions, options
