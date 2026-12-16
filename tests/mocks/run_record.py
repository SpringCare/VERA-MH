"""A minimal run record for tests that start a run by calling the domain directly.

Every new run needs a record (`utils/run_record.py`), which `vera` commands build
from their resolved config. Tests that skip the command layer use this instead:
it has the one section the domain fills in (`provenance.started_at`), and
`create_run_root` writes it as the run's `config.json` like any other record.
"""

from __future__ import annotations

from typing import Any

from vera_mh.utils.run_record import transcript_set_fingerprint


def minimal_run_record() -> dict[str, Any]:
    return {"format_version": 1, "provenance": {"started_at": None}}


def generation_run_fixture(output, *, chatbot="bot", user="user", run_id="sample"):
    """Create a versioned source run for tests that only exercise a consumer."""
    import json

    run = output / "SI" / chatbot / "generate" / run_id
    (run / user).mkdir(parents=True, exist_ok=True)
    record = {
        "run_id": run_id,
        "output_target": "SI",
        "output_layout_version": 1,
        "generation": {"chatbot": {"name": chatbot}, "user": [{"name": user}]},
    }
    (run / "config.json").write_text(json.dumps(record), encoding="utf-8")
    return run


def existing_external_evaluation(folder, config):
    """Prepare the immutable record for tests focused on continuing its jobs."""
    import json
    from pathlib import Path

    path = Path(folder)
    path.mkdir(parents=True, exist_ok=True)
    record = {
        "output_layout_version": 1,
        "run_id": path.name,
        "evaluation_id": path.name,
        "external_input_fingerprint": transcript_set_fingerprint(
            Path(config.conversations[0])
        ),
        "output_chatbot": config.external_chatbot,
        "output_target": Path(config.rubrics[0].rubric_file).resolve().parent.name,
        "judging": config.to_dict(),
    }
    (path / "config.json").write_text(json.dumps(record), encoding="utf-8")
