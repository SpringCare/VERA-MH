from unittest.mock import Mock, patch

import pytest

from scripts.check_public_signatures import (
    approval_command,
    approved_by,
    changed_signatures,
    check,
    merge_snapshot,
)

BASE = "a" * 40
HEAD = "b" * 40
MERGED = "c" * 40
SOURCE = "async def run_generation(*, turns: int = 30) -> None:\n    pass\n"


@pytest.mark.parametrize(
    ("proposed", "expected"),
    [
        (SOURCE.replace("pass", "return None"), []),
        (SOURCE.replace("turns: int", "turns:\n        int"), []),
        (
            SOURCE.replace("turns: int = 30", "turns: int = 30, target=None"),
            ["run_generation"],
        ),
        (SOURCE.replace("*, ", ""), ["run_generation"]),
        (SOURCE.replace("= 30", "= 42"), ["run_generation"]),
        (SOURCE.replace("-> None", "-> int"), ["run_generation"]),
        (SOURCE.removeprefix("async "), ["run_generation"]),
        ("", ["run_generation"]),
    ],
)
def test_signature_comparison(proposed, expected):
    def read(path, sha):
        if path == "generate/run.py":
            return SOURCE if sha == BASE else proposed
        return ""

    assert changed_signatures(read, BASE, MERGED) == [
        f"generate/run.py:{name}" for name in expected
    ]


def comment(login="reviewer", *, kind="User", command=None, edited=False, app=None):
    return {
        "user": {"login": login, "type": kind},
        "body": command if command is not None else approval_command(BASE, HEAD),
        "created_at": "2026-12-11T00:00:00Z",
        "updated_at": "2026-12-11T00:00:01Z" if edited else "2026-12-11T00:00:00Z",
        "performed_via_github_app": app,
    }


@pytest.mark.parametrize(
    ("proposal", "role", "expected"),
    [
        (comment(), "maintain", "reviewer"),
        (comment(), "admin", "reviewer"),
        (comment(), "write", None),
        (comment("AUTHOR"), "admin", None),
        (comment(kind="Bot"), "maintain", None),
        (comment(app={"id": 123}), "maintain", None),
        (comment(edited=True), "maintain", None),
        (comment(command=approval_command("d" * 40, HEAD)), "maintain", None),
        (comment(command=approval_command(BASE, "d" * 40)), "maintain", None),
    ],
)
def test_exception_requires_maintainer_and_exact_revision(proposal, role, expected):
    assert (
        approved_by([proposal], lambda _: role, author="author", base=BASE, head=HEAD)
        == expected
    )


def test_merge_snapshot_uses_parents_of_the_current_test_merge():
    github = Mock()
    pr = {
        "state": "open",
        "mergeable": True,
        "merge_commit_sha": MERGED,
        "base": {"sha": BASE},
        "head": {"sha": HEAD},
        "user": {"login": "author"},
    }
    github.api.side_effect = [
        pr,
        {"parents": [{"sha": BASE}, {"sha": "d" * 40}]},
        pr,
        {"parents": [{"sha": BASE}, {"sha": HEAD}]},
    ]
    with patch("scripts.check_public_signatures.time.sleep"):
        assert merge_snapshot(github, 369) == (BASE, HEAD, MERGED, "author")


def test_merge_snapshot_accepts_synthetic_base_that_contains_the_parent_branch():
    github = Mock()
    stacked_base = "d" * 40
    github.api.side_effect = [
        {
            "state": "open",
            "mergeable": True,
            "merge_commit_sha": MERGED,
            "base": {"sha": BASE},
            "head": {"sha": HEAD},
            "user": {"login": "author"},
        },
        {"parents": [{"sha": stacked_base}, {"sha": HEAD}]},
        {"status": "ahead"},
    ]
    assert merge_snapshot(github, 369) == (stacked_base, HEAD, MERGED, "author")
    assert github.api.call_args.args == (
        f"/compare/{BASE}...{stacked_base}?per_page=1",
    )


@pytest.mark.parametrize(
    ("role", "exit_code", "status"),
    [("write", 1, "failure"), ("maintain", 0, "success")],
)
def test_check_reports_only_on_the_stacked_pr_merge_commit(role, exit_code, status):
    github = Mock()
    github.comments.return_value = [comment()]
    github.role.return_value = role
    github.source.side_effect = lambda path, sha: (
        (SOURCE if sha == BASE else SOURCE.replace("= 30", "= 42"))
        if path == "generate/run.py"
        else ""
    )
    with patch(
        "scripts.check_public_signatures.merge_snapshot",
        return_value=(BASE, HEAD, MERGED, "author"),
    ):
        assert check(github, 369) == exit_code
    assert [call.args[:2] for call in github.status.call_args_list] == [
        (MERGED, "pending"),
        (MERGED, status),
    ]
