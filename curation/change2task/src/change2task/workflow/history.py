"""Prepare a construction input from a local Git change without importing the project."""

from __future__ import annotations

import ast
import hashlib
import http.client
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import urllib.request
from collections.abc import Sequence
from pathlib import Path

from change2task.core.diff_parser import is_test_file
from change2task.workflow.adapters import get_adapter
from change2task.workflow.models import CheckKind, CheckSpec, TaskCase, TaskFamily


def check_git_environment() -> None:
    overrides = (
        "GIT_DIR",
        "GIT_COMMON_DIR",
        "GIT_WORK_TREE",
        "GIT_INDEX_FILE",
        "GIT_OBJECT_DIRECTORY",
    )
    if any(key in os.environ for key in overrides):
        raise ValueError("Run outside Git hooks with no Git path overrides.")


def _git(root: Path, *args: str) -> str:
    result = subprocess.run(
        ["git", "--literal-pathspecs", *args],
        cwd=root,
        capture_output=True,
        timeout=60,
    )
    if result.returncode:
        reason = result.stderr.decode(errors="replace").strip()
        raise ValueError(reason or f"Git could not resolve {args[0]}. Check the local history.")
    return result.stdout.decode("utf-8")


def merged_pr(repo: Path, number: int, *, github_cli: bool = False) -> tuple[str, str, str]:
    """Resolve a merged PR, optionally using GitHub CLI's login and response cache."""
    check_git_environment()
    if number < 1:
        raise ValueError("Use a positive GitHub PR number.")
    origin = _git(repo, "remote", "get-url", "origin").strip()
    match = re.fullmatch(
        r"(?:https://github\.com/|git@github\.com:|ssh://git@github\.com/)"
        r"([\w-]+/[\w.-]+?)(?:\.git)?/?",
        origin,
    )
    if not match:
        raise ValueError("Use a public GitHub origin or specify a local source commit.")
    slug = match[1]
    endpoint = f"repos/{slug}/pulls/{number}"
    try:
        if github_cli:
            gh = shutil.which("gh")
            if not gh:
                raise ValueError("Install and sign in to gh or use the local merge commit.")
            result = subprocess.run(
                [gh, "api", "--hostname", "github.com", "--cache", "1h", endpoint],
                capture_output=True,
                check=True,
                timeout=30,
            )
            data = json.loads(result.stdout)
        else:
            url = f"https://api.github.com/{endpoint}"
            with urllib.request.urlopen(url, timeout=30) as response:
                data = json.load(response)
    except (OSError, http.client.HTTPException, subprocess.SubprocessError, ValueError) as exc:
        hint = "Check gh auth status" if github_cli else "Try --github-cli with an authenticated gh"
        raise ValueError(
            f"Could not read {slug}#{number}. {hint} or use a local merge commit. {exc}"
        ) from exc
    if not isinstance(data, dict) or not data.get("merged_at"):
        raise ValueError("Expected a merged GitHub PR.")
    commit = data.get("merge_commit_sha")
    title = data.get("title")
    if not (
        isinstance(commit, str)
        and re.fullmatch("[a-f0-9]{40}", commit)
        and isinstance(title, str)
        and title.strip()
    ):
        raise ValueError("GitHub returned incomplete merge metadata.")
    return commit, title.strip(), f"{slug}#{number}"


def _tests(text: str) -> dict[str, tuple[str, bool]]:
    """Index named Python test bodies without importing or collecting tests."""
    tree = ast.parse(text)
    tests = {}
    for node in tree.body:
        cls = node if isinstance(node, ast.ClassDef) else None
        unittest = cls is not None and any(
            ast.unparse(base) in {"unittest.TestCase", "TestCase"} for base in cls.bases
        )
        if cls and not unittest and not cls.name.startswith("Test"):
            continue
        for fn in cls.body if cls else [node]:
            if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            if not fn.name.startswith("test"):
                continue
            key = f"{cls.name}::{fn.name}" if cls else fn.name
            if key in tests:
                raise ValueError(f"Duplicate test name {key}. Specify both commands explicitly.")
            tests[key] = ast.dump(fn), unittest
    return tests


def _discover(
    root: Path, parent: str, source: str, modern: str, changed: list[str]
) -> tuple[list[list[str]], list[list[str]], list[str], list[str]]:
    targets, controls = [], []
    source_targets, source_controls = [], []
    # Check the exact blobs at all three revisions, ignoring uncommitted edits.
    for path in changed:
        if not path.endswith(".py") or not is_test_file(path) or path.startswith("-"):
            continue
        if not _git(root, "ls-tree", "--name-only", source, "--", path):
            continue
        before = {}
        if _git(root, "ls-tree", "--name-only", parent, "--", path):
            before = _tests(_git(root, "show", f"{parent}:{path}"))
        fixed = _tests(_git(root, "show", f"{source}:{path}"))
        current = {}
        if _git(root, "ls-tree", "--name-only", modern, "--", path):
            current = _tests(_git(root, "show", f"{modern}:{path}"))
        for name, body in fixed.items():
            # Freeze the historical surface before checking what survived on H.
            unchanged = before.get(name) == body
            (source_controls if unchanged else source_targets).append(f"{path}::{name}")
            if current.get(name) != body:
                continue
            if body[1] and "/" not in path and path[:-3].isidentifier():
                argv = [
                    sys.executable,
                    "-B",
                    "-m",
                    "unittest",
                    path[:-3] + "." + name.replace("::", "."),
                ]
            else:
                argv = [
                    shutil.which("python") or sys.executable,
                    "-B",
                    "-m",
                    "pytest",
                    "-q",
                    "--",
                    f"{path}::{name}",
                ]
            (controls if unchanged else targets).append(argv)
    return targets, controls, source_targets, source_controls


def _checks(commands: list[list[str]], kind: CheckKind) -> list[CheckSpec]:
    if not commands or any(not argv or not argv[0] for argv in commands):
        raise ValueError(
            f"No unambiguous {kind.value} check. Supply --{kind.value} with a trusted command."
        )
    checks = []
    for command in commands:
        identity = hashlib.sha256(b"\0".join(arg.encode() for arg in command)).hexdigest()[:16]
        checks.append(CheckSpec(check_id=f"{kind.value}-{identity}", kind=kind, command=command))
    return checks


def case_from_commit(
    repo: Path,
    revision: str = "HEAD",
    *,
    modern: str = "HEAD",
    family: TaskFamily = TaskFamily.BUG_FIX,
    targets: Sequence[str] = (),
    regressions: Sequence[str] = (),
    expected_outputs: Sequence[str] = (),
    paths: Sequence[str] = (),
    evaluation_paths: Sequence[str] = (),
    statement: str | None = None,
) -> TaskCase:
    """Resolve a commit or first-parent merge and pin its implementation and checks."""
    check_git_environment()
    root = repo.resolve()
    if not (root / ".git").exists():
        raise ValueError("Use --repo with the root of a local Git checkout.")

    def pin(ref: str) -> str:
        return _git(root, "rev-parse", "--verify", "--end-of-options", ref + "^{commit}").strip()

    source = pin(revision)
    base = pin(modern)
    if len(_git(root, "rev-list", "--parents", "-n", "1", source).split()) < 2:
        raise ValueError("The source needs a parent commit. Check for shallow history.")
    parent = pin(source + "^1")
    if _git(root, "merge-base", source, base).strip() != source:
        raise ValueError("The modern revision must contain the historical commit.")
    diff = ("diff", "--no-ext-diff", "--no-textconv", "--no-renames")
    changed = _git(root, *diff, "--name-only", "-z", parent, source, "--").split("\0")[:-1]
    implementation = [p for p in changed if not is_test_file(p)]
    if paths and not set(paths).issubset(implementation):
        raise ValueError("--path must name an added or modified file in the source commit.")
    selected = list(paths) or [
        p for p in implementation if not p.lower().endswith((".md", ".rst", ".adoc"))
    ]
    if not selected or any(any(c in p for c in "*?[]\\\r\n") for p in selected):
        raise ValueError("Select changed implementation files with --path or use build-case.")
    patch = _git(
        root,
        *diff,
        "--no-color",
        "--src-prefix=a/",
        "--dst-prefix=b/",
        parent,
        source,
        "--",
        *selected,
    )
    if (
        any(
            line.startswith(
                ("Binary files ", "deleted file mode ", "new file mode 12", "new file mode 16")
            )
            for line in patch.splitlines()
        )
        or "@@ " not in patch
    ):
        raise ValueError("Expected a textual implementation diff. Narrow the scope with --path.")
    hosts = _git(root, "ls-tree", "-r", "--name-only", "-z", base, "--", *selected).split("\0")[:-1]
    if set(hosts) != set(selected):
        raise ValueError("A source path moved or disappeared. Supply modern hosts via build-case.")
    inferred_targets, inferred_controls, source_targets, source_controls = [], [], [], []
    if not targets or not regressions:
        inferred_targets, inferred_controls, source_targets, source_controls = _discover(
            root, parent, source, base, changed
        )
    if not targets and len(inferred_targets) < len(source_targets):
        raise ValueError(
            "Some historical targets could not be mapped. Supply reviewed --target commands."
        )
    outputs = {}
    for value in expected_outputs:
        node, sep, path = value.partition("=")
        if (
            targets
            or not sep
            or not path.strip()
            or node in outputs
            or Path(path).is_absolute()
            or ".." in Path(path).parts
            or not any(cmd[-1] == node and cmd[3:5] == ["pytest", "-q"] for cmd in inferred_targets)
        ):
            raise ValueError("Use --expected-output with a distinct inferred pytest NODE=PATH.")
        outputs[node] = path
    for cmd in inferred_targets:
        if cmd[-1] in outputs:
            cmd[4] = "-v"
    target_checks = _checks([shlex.split(c) for c in targets] or inferred_targets, CheckKind.TARGET)
    for check in target_checks:
        node = check.command[-1]
        if node in outputs:
            check.expected_tests = [node]
            check.expected_missing_outputs = {node: outputs[node]}
    regression_checks = _checks(
        [shlex.split(c) for c in regressions] or inferred_controls, CheckKind.REGRESSION
    )
    if any(t.command == r.command for t in target_checks for r in regression_checks):
        raise ValueError("Target and regression commands must differ.")
    title = _git(root, "show", "-s", "--format=%s", source).strip()
    description = (statement if statement is not None else title).strip()
    if not description:
        raise ValueError("The commit has no subject. Supply --statement.")
    evaluation = list(evaluation_paths)
    if family == TaskFamily.TEST_GENERATION and not evaluation:
        # Never give a solver write access to the tests used as the oracle.
        evaluation = ["tests/test_change2task_generated.py"]
    if any(
        not p.strip() or p.startswith("/") or ".." in p.split("/") or "\\" in p for p in evaluation
    ):
        raise ValueError("Use relative --evaluation-path values within the repository.")
    case = TaskCase(
        freeze_id=base,
        case_id=f"{family.value}-{source[:12]}-{base[:12]}",
        family=family,
        repository=root.name,
        source_collection="git",
        source_case_id=source,
        source_request=title or description,
        source_commit=source,
        modern_commit=base,
        original_branch_commit=parent,
        source_patch=patch,
        task_statement=description,
        modern_host_files=hosts,
        allowed_paths=selected,
        evaluation_allowed_paths=evaluation or None,
        source_target_check_ids=[c.check_id for c in target_checks] if targets else source_targets,
        source_regression_check_ids=(
            [c.check_id for c in regression_checks] if regressions else source_controls
        ),
        target_checks=target_checks,
        regression_checks=regression_checks,
        metadata={
            "target_origin": "explicit" if targets else "git",
            "regression_origin": "explicit" if regressions else "git",
        },
    )
    scope = get_adapter(family).scope_report(case, selected)
    if not scope.passed:
        raise ValueError(f"Forbidden implementation paths: {scope.forbidden_files}. Use --path.")
    if evaluation and not get_adapter(family).evaluation_scope_report(case, evaluation).passed:
        raise ValueError("--evaluation-path violates the task family policy.")
    if family == TaskFamily.TEST_GENERATION:
        for path in evaluation:
            if any(c in path for c in "*?[]") or _git(root, "ls-tree", base, "--", path):
                raise ValueError("Test generation requires a new, dedicated test file.")
    return case
