"""Tests for the versioned conversation layout."""

import json

import pytest

from tests.mocks.run_record import generation_run_fixture
from vera_mh.utils.conversation_layout import resolve_conversation_input


def test_resolve_run_root_and_model_folder(tmp_path):
    run = generation_run_fixture(tmp_path)
    expected = str(run / "user"), str(run), "sample"
    assert resolve_conversation_input(str(run)) == expected
    assert resolve_conversation_input(str(run / "user")) == expected


def test_reject_old_generation_layout(tmp_path):
    run = tmp_path / "p_user__a_bot__t5__r1__20261015_194125"
    run.mkdir()
    (run / "config.json").write_text('{"generation": {}}', encoding="utf-8")
    with pytest.raises(ValueError, match="unsupported output layout"):
        resolve_conversation_input(str(run))


@pytest.mark.parametrize("version", [None, 23])
def test_reject_unsupported_layout_versions(tmp_path, version):
    run = generation_run_fixture(tmp_path)
    path = run / "config.json"
    content = json.loads(path.read_text())
    content["output_layout_version"] = version
    path.write_text(json.dumps(content))
    with pytest.raises(ValueError, match="unsupported output layout version"):
        resolve_conversation_input(str(run))


def test_external_folder_is_not_a_generation_run(tmp_path):
    assert resolve_conversation_input(str(tmp_path)) == (
        str(tmp_path),
        None,
        tmp_path.name,
    )
