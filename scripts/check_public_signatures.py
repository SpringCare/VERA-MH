"""Check public Python signatures without importing pull-request code."""

import ast
import base64
import json
import os
import time
from collections.abc import Callable, Iterable
from urllib.error import HTTPError
from urllib.parse import quote
from urllib.request import Request, urlopen

PROTECTED = {
    "generate/run.py": ("run_generation", "run_for_user_models"),
    "judge/run.py": ("run_judging",),
    "score/run.py": ("run_scoring",),
    "score/pool.py": ("run_pooling",),
    "vera.py": ("main",),
}
STATUS = "public-signatures"


def signatures(source: str, names: tuple[str, ...]) -> dict[str, list[tuple]]:
    found: dict[str, list[tuple]] = {name: [] for name in names}
    for node in ast.parse(source).body:
        if (
            isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            and node.name in found
        ):
            found[node.name].append(
                (
                    isinstance(node, ast.AsyncFunctionDef),
                    ast.dump(node.args),
                    ast.dump(node.returns) if node.returns is not None else None,
                    tuple(ast.dump(param) for param in node.type_params),
                )
            )
    return found


def changed_signatures(
    read: Callable[[str, str], str], base: str, merged: str
) -> list[str]:
    changed = []
    for path, names in PROTECTED.items():
        before = read(path, base)
        after = read(path, merged)
        if before == after:
            continue
        old = signatures(before, names)
        new = signatures(after, names)
        changed.extend(f"{path}:{name}" for name in names if old[name] != new[name])
    return changed


def approval_command(base: str, head: str) -> str:
    return f"/approve-public-signatures {base} {head}"


def approved_by(
    comments: Iterable[dict],
    role_for: Callable[[str], str],
    *,
    author: str,
    base: str,
    head: str,
) -> str | None:
    command = approval_command(base, head)
    for comment in comments:
        user = comment["user"]
        if (
            comment["body"].splitlines()[:1] == [command]
            and user["type"] == "User"
            and comment["created_at"] == comment["updated_at"]
            and not comment.get("performed_via_github_app")
            and user["login"].casefold() != author.casefold()
            and role_for(user["login"]) in {"maintain", "admin"}
        ):
            return user["login"]
    return None


class GitHub:
    def __init__(self, repository: str, server: str, token: str):
        self.api_root = f"{server}/repos/{repository}"
        self.headers = {
            "Accept": "application/vnd.github+json",
            "Authorization": f"Bearer {token}",
            "X-GitHub-Api-Version": "2022-11-28",
        }

    def api(self, path: str, data: dict | None = None):
        body = json.dumps(data).encode() if data is not None else None
        request = Request(
            self.api_root + path,
            data=body,
            headers=self.headers | {"Content-Type": "application/json"},
        )
        with urlopen(request, timeout=20) as response:
            return json.load(response)

    def source(self, path: str, sha: str) -> str:
        try:
            item = self.api(f"/contents/{quote(path)}?ref={sha}")
        except HTTPError as error:
            if error.code == 404:
                return ""
            raise
        if item["type"] != "file" or item["encoding"] != "base64":
            raise ValueError(f"Cannot read {path} as Python source.")
        return base64.b64decode(item["content"]).decode("utf-8")

    def comments(self, number: int) -> Iterable[dict]:
        page = 1
        while True:
            comments = self.api(f"/issues/{number}/comments?per_page=100&page={page}")
            yield from comments
            if len(comments) < 100:
                return
            page += 1

    def role(self, login: str) -> str:
        try:
            return self.api(f"/collaborators/{quote(login, safe='')}/permission")[
                "role_name"
            ]
        except HTTPError as error:
            if error.code == 404:
                return ""
            raise

    def status(self, sha: str, state: str, message: str) -> None:
        self.api(
            f"/statuses/{sha}",
            {
                "context": STATUS,
                "state": state,
                "description": message,
                "target_url": (
                    f"{os.environ['GITHUB_SERVER_URL']}/{os.environ['GITHUB_REPOSITORY']}"
                    f"/actions/runs/{os.environ['GITHUB_RUN_ID']}"
                ),
            },
        )


def merge_snapshot(github: GitHub, number: int) -> tuple[str, str, str, str] | None:
    for _ in range(10):
        pr = github.api(f"/pulls/{number}")
        if pr["state"] != "open":
            return None
        if pr["mergeable"] is False:
            print(
                "GitHub cannot build a test merge commit. "
                "Resolve the PR conflicts first."
            )
            return None
        if pr["mergeable"] and (merged := pr["merge_commit_sha"]):
            base, head = pr["base"]["sha"], pr["head"]["sha"]
            parents = github.api(f"/git/commits/{merged}")["parents"]
            if len(parents) == 2 and parents[1]["sha"] == head:
                tested_base = parents[0]["sha"]
                if tested_base != base:
                    # GitHub can build a stacked test merge on a synthetic base.
                    comparison = github.api(
                        f"/compare/{base}...{tested_base}?per_page=1"
                    )
                    if comparison["status"] not in {"ahead", "identical"}:
                        time.sleep(2)
                        continue
                return tested_base, head, merged, pr["user"]["login"]
        time.sleep(2)
    raise RuntimeError(
        "GitHub did not produce a test merge commit for the current base and head."
    )


def check(github: GitHub, number: int) -> int:
    snapshot = merge_snapshot(github, number)
    if snapshot is None:
        return 0
    base, head, merged, author = snapshot
    github.status(merged, "pending", "Checking protected Python signatures")
    try:
        changes = changed_signatures(github.source, base, merged)
        if not changes:
            github.status(merged, "success", "Protected signatures are unchanged")
            return 0

        print("Changed public signatures:\n" + "\n".join(changes))
        reviewer = approved_by(
            github.comments(number), github.role, author=author, base=base, head=head
        )
        if reviewer:
            print(f"Exception approved by @{reviewer}.")
            github.status(
                merged, "success", "A maintainer approved the signature changes"
            )
            return 0

        print(
            "A maintainer other than the PR author must comment:\n"
            f"{approval_command(base, head)}"
        )
        github.status(
            merged, "failure", "Public signature changes need a maintainer exception"
        )
        return 1
    except Exception:
        github.status(merged, "error", "Could not verify protected signatures")
        raise


if __name__ == "__main__":
    client = GitHub(
        os.environ["GITHUB_REPOSITORY"],
        os.environ["GITHUB_API_URL"],
        os.environ["GH_TOKEN"],
    )
    raise SystemExit(check(client, int(os.environ["PR_NUMBER"])))
