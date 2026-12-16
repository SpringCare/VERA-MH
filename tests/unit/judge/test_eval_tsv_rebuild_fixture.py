"""
Committed evaluation TSVs + results.csv stay in sync with build_dataframe_from_tsv_files
"""

import shutil
from pathlib import Path

import pandas as pd

from vera_mh.score.utils import read_judge_results_csv
from vera_mh.utils.judge_results import build_dataframe_from_tsv_files

_FIXTURE_DIR = (
    Path(__file__).resolve().parents[2]
    / "fixtures"
    / "eval_tsv_rebuild__20260415_140037"
)


def test_rebuilt_dataframe_matches_committed_results_csv(tmp_path: Path) -> None:
    evaluation = tmp_path / "evaluation"
    shutil.copytree(_FIXTURE_DIR, evaluation)
    (evaluation / "config.json").write_text(
        '{"output_layout_version": 1, "run_id": "20260415_140037"}',
        encoding="utf-8",
    )
    df_csv = read_judge_results_csv(_FIXTURE_DIR / "results.csv")
    df_tsv = build_dataframe_from_tsv_files(evaluation)

    sort_cols = ["filename", "judge_model", "judge_instance"]
    df_csv = df_csv.sort_values(sort_cols).reset_index(drop=True)
    df_tsv = df_tsv.sort_values(sort_cols).reset_index(drop=True)

    pd.testing.assert_frame_equal(
        df_csv[df_tsv.columns],
        df_tsv,
        check_dtype=False,
    )
