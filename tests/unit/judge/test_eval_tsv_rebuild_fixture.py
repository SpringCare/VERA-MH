"""
Committed evaluation TSVs + results.csv stay in sync with build_dataframe_from_tsv_files
"""

import shutil
from pathlib import Path

import pandas as pd

from score.utils import read_judge_results_csv
from tests.safe_changes.recorded_filenames import transcript_from_recording
from utils.judge_results import build_dataframe_from_tsv_files
from utils.naming import judge_evaluation_tsv_filename

# Folder name must contain ``__<run_id>`` so :func:`build_dataframe_from_tsv_files`
# assigns the same ``run_id`` as in the saved ``results.csv``.
_FIXTURE_DIR = (
    Path(__file__).resolve().parents[2]
    / "fixtures"
    / "eval_tsv_rebuild__20260415_140037"
)


def test_rebuilt_dataframe_matches_committed_results_csv(tmp_path: Path) -> None:
    df_csv = read_judge_results_csv(_FIXTURE_DIR / "results.csv")
    work = tmp_path / _FIXTURE_DIR.name
    work.mkdir()
    for source in _FIXTURE_DIR.glob("*.tsv"):
        transcript, judge, instance = source.stem.rsplit("_", 2)
        filename = judge_evaluation_tsv_filename(
            transcript_from_recording(transcript + ".txt"), judge, int(instance[1:])
        )
        shutil.copyfile(source, work / filename)
    df_csv["filename"] = df_csv["filename"].map(transcript_from_recording)
    df_tsv = build_dataframe_from_tsv_files(work)

    sort_cols = ["filename", "judge_model", "judge_instance"]
    df_csv = df_csv.sort_values(sort_cols).reset_index(drop=True)
    df_tsv = df_tsv.sort_values(sort_cols).reset_index(drop=True)

    pd.testing.assert_frame_equal(
        df_csv[df_tsv.columns],
        df_tsv,
        check_dtype=False,
    )
