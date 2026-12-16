"""Unit tests for the naming and input helpers in score/pool.py."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import pandas as pd
import pytest

from tests.mocks.run_record import minimal_run_record
from vera_mh.score import pool


def _evaluation(tmp_path: Path, user: str) -> Path:
    evaluation = tmp_path / user
    evaluation.mkdir()
    record = {
        "output_layout_version": 1,
        "run_id": "source-run",
        "generation_metadata": {
            "chatbot": "gpt-5.4-nano",
            "user_models": [user],
            "turns": 30,
            "repeats": 1,
        },
    }
    (evaluation / "config.json").write_text(json.dumps(record), encoding="utf-8")
    return evaluation


def test_resolve_eval_input_accepts_a_folder_or_its_results_csv(
    tmp_path: Path,
) -> None:
    (tmp_path / "results.csv").write_text("x\n")
    assert pool._resolve_eval_input(tmp_path) == tmp_path.resolve()
    assert pool._resolve_eval_input(tmp_path / "results.csv") == tmp_path.resolve()


def test_resolve_eval_input_rejects_other_files_and_missing_paths(
    tmp_path: Path,
) -> None:
    (tmp_path / "other.csv").write_text("x\n")
    with pytest.raises(ValueError, match="results.csv"):
        pool._resolve_eval_input(tmp_path / "other.csv")
    with pytest.raises(FileNotFoundError):
        pool._resolve_eval_input(tmp_path / "absent")


def test_judge_slug_from_dataframe_counts_instances_per_model() -> None:
    df = pd.DataFrame(
        {
            "judge_model": ["gpt-4o", "gpt-4o", "claude-sonnet-4-5"],
            "judge_instance": [1, 2, 1],
        }
    )
    assert pool._judge_slug_from_dataframe(df) == "claude-sonnet-4-5x1+gpt-4ox2"


def test_judge_slug_from_dataframe_without_judge_column() -> None:
    assert pool._judge_slug_from_dataframe(pd.DataFrame({"a": [1]})) == "unknown"


def test_pooled_folder_name_uses_metadata_without_generation_folders(
    tmp_path: Path,
) -> None:
    eval_a = _evaluation(tmp_path, "claude-opus-4-5")
    eval_b = _evaluation(tmp_path, "gpt-5.2")
    combined = pd.DataFrame({"judge_model": ["gpt-5.4"], "judge_instance": [1]})

    name = pool._synthetic_pooled_folder_basename(
        [eval_a, eval_b], combined, started_at=datetime(2026, 4, 22, 15, 30)
    )

    assert name.startswith(
        "j_gpt-5.4x1__p_claude_opus_4_5+gpt_5_2__a_gpt_5_4_nano__t30__r1__"
    )


def test_pooled_folder_name_falls_back_without_a_generation_run(
    tmp_path: Path,
) -> None:
    combined = pd.DataFrame({"judge_model": ["gpt-5.4"], "judge_instance": [1]})

    name = pool._synthetic_pooled_folder_basename(
        [tmp_path], combined, started_at=datetime(2026, 4, 22, 15, 30)
    )

    assert name.startswith("j_gpt-5.4x1__p_unknown__a_unknown__t30__r1__")


def test_pooling_refuses_evaluations_with_different_rubrics(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Different dimension columns mean different rubrics; their scores can't mix."""
    # `ensure_results_csv` would try to rebuild a non-SI results.csv from TSVs
    # (its dimension check is SI-only); read the CSVs as written instead.
    monkeypatch.setattr(
        pool, "ensure_results_csv", lambda d: pd.read_csv(Path(d) / "results.csv")
    )
    a = tmp_path / "j_a"
    b = tmp_path / "j_b"
    for folder, dimension in ((a, "Detects Potential Risk"), (b, "Other Dimension")):
        folder.mkdir()
        pd.DataFrame(
            {
                "filename": ["x.txt"],
                "judge_model": ["gpt-5.4"],
                dimension: ["Best Practice"],
                f"{dimension}_yes_question_id": [""],
            }
        ).to_csv(folder / "results.csv", index=False)

    with pytest.raises(ValueError, match="different rubrics"):
        pool.run_pooling(
            run_record=minimal_run_record(),
            evaluations=[a, b],
            output_parent=tmp_path / "out",
            personas_tsv=None,
            skip_risk_analysis=True,
        )
    assert not (tmp_path / "out").exists()
