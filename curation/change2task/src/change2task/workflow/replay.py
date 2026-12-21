"""Materialize public v1 task pairs without importing commands from the dataset."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tarfile
from dataclasses import dataclass
from pathlib import Path

from change2task.dataset import Source, dataset_url, fetch_file
from change2task.workflow.adapters import get_adapter
from change2task.workflow.git_utils import IsolatedWorktree, sha256_text
from change2task.workflow.history import _checks, check_git_environment
from change2task.workflow.lifecycle import CheckPlan
from change2task.workflow.models import CheckKind, TaskFamily


@dataclass(frozen=True)
class Example:
    pair_id: str
    family_sha256: str
    archive_sha256: str
    requirements: tuple[str, ...]


EXAMPLES = {
    "towncrier": Example(
        "feature_addition::FEA_twisted__towncrier-603",
        "60323683c87aff44aa579abfea0b5d1dbba702531a942e1a677e8607ea151c67",
        "6977f22d2ea1b7cfeaf4e8673b541348180f9ee2430e3ea78b37ad7f9415e5a7",
        ("pytest==9.2.0", "twisted==26.10.0", "click==8.5.1", "jinja2==3.1.6"),
    ),
    "django": Example(
        "bug_fix::RQ2_VERIFIED_001",
        "6b4be2c32ab3c3c89bf000fb7e564f44c743199aec9c1ed2e4e67782de7bfe7a",
        "972b6f8d34da8d45afd289f08675ce3b3377b1df988975246f15a2a3af426568",
        ("asgiref==3.8.1", "sqlparse==0.5.3"),
    ),
}


@dataclass(frozen=True)
class Pair:
    pair_id: str
    family: TaskFamily
    slug: str
    commit: str
    patch: str
    reverse: bool
    allowed_paths: list[str]
    statement: str
    contract: dict
    targets: list[str]
    regressions: list[str]
    example: Example | None

    evaluation_allowed_paths: list[str] | None = None


def read_pair(pair_id: str, data: Path | None, temp: Path, *, offline: bool = False) -> Pair:
    family = TaskFamily(pair_id.partition("::")[0])
    name = f"task_pairs/{family.value}.jsonl"
    example = next((e for e in EXAMPLES.values() if e.pair_id == pair_id), None)
    if data is None:
        data = next(
            (d for d in (Path("change2task-data"), Path("datasets")) if (d / name).is_file()), None
        )
    if data is None:
        if not example or offline:
            raise ValueError("Supply --data or run 'change2task download-data' first.")
        data = temp
        source = Source(os.getenv("CHANGE2TASK_DATA_SOURCE", Source.GITHUB))
        fetch_file(dataset_url(source), name, data / name)
    path = data / name if data.is_dir() else data
    payload = path.read_bytes()
    if example and hashlib.sha256(payload).hexdigest() != example.family_sha256:
        raise ValueError("Pinned example requires the unmodified public v1 family file.")
    rows = []
    for line in payload.splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if not isinstance(row, dict):
            raise ValueError("Expected JSON objects in a public v1 family file.")
        if row.get("pair_id") == pair_id:
            rows.append(row)
    if len(rows) != 1:
        raise ValueError(f"Expected exactly one pair {pair_id}, found {len(rows)}.")
    row = rows[0]
    if row["family"] != family or row["schema_version"] != "change2task.public-task-pair.v1":
        raise ValueError("Family or public pair schema mismatch.")
    task = row["change2task_task"]
    if task["artifact_availability"] != "embedded":
        raise ValueError("Reference only. Obtain artifacts from the upstream project.")
    for field in ("changed_paths", "target_tests", "regression_tests"):
        if not isinstance(task[field], list) or not all(isinstance(x, str) for x in task[field]):
            raise ValueError(f"Invalid {field} in task pair.")
    if not isinstance(task["contract"], dict) or not isinstance(task["task_statement"], str):
        raise ValueError("Expected a task statement and contract.")
    slug = row["repository"]["slug"]
    commit = task["base_commit"]
    if not re.fullmatch(r"[\w.-]+/[\w.-]+", slug) or not re.fullmatch("[0-9a-f]{40}", commit):
        raise ValueError("Invalid repository or base commit.")
    for key in ("challenge_patch", "restoration_patch"):
        if (
            not isinstance(task[key], str)
            or not task[key].strip()
            or sha256_text(task[key]) != row["content_hashes"][key + "_sha256"]
        ):
            raise ValueError(f"Missing patch or SHA-256 mismatch for {key}.")
    if task["challenge_patch"] != task["restoration_patch"] or {
        task["challenge_apply_mode"],
        task["restoration_apply_mode"],
    } != {"forward", "reverse"}:
        raise ValueError("Expected identical v1 patches with opposite directions.")
    # A v1 row duplicates a path with Git's trailing timestamp separator.
    paths = sorted({p.rstrip("\t") for p in task["changed_paths"]})
    return Pair(
        pair_id,
        family,
        slug,
        commit,
        task["challenge_patch"],
        task["challenge_apply_mode"] == "reverse",
        paths,
        task["task_statement"],
        task["contract"],
        task["target_tests"],
        task["regression_tests"],
        example,
    )


def _git(root: Path, *args: str) -> str:
    result = subprocess.run(
        ["git", "-c", "core.hooksPath=/dev/null", "-c", "core.autocrlf=false", *args],
        cwd=root,
        text=True,
        capture_output=True,
        timeout=180,
    )
    if result.returncode:
        raise RuntimeError(result.stderr.strip() or "Git snapshot preparation failed.")
    return result.stdout.strip()


def snapshot(pair: Pair, temp: Path, repo: Path | None) -> Path:
    """Use a disposable copy. The source checkout is never reset or cleaned."""
    check_git_environment()
    root = temp / "snapshot"
    if repo:
        if not (repo / ".git").exists():
            raise ValueError("--repo must point to the root of a local Git checkout.")
        _git(
            temp,
            "clone",
            "--quiet",
            "--no-hardlinks",
            "--no-checkout",
            "--template=",
            "--",
            str(repo.resolve()),
            str(root),
        )
        _git(root, "checkout", "--detach", "--quiet", pair.commit)
        if _git(root, "rev-parse", "HEAD") != pair.commit:
            raise ValueError("Checkout does not match the published base.")
        return root
    if not pair.example:
        raise ValueError("Supply --repo with the recorded commit for this pair.")
    archive = temp / "source.tar.gz"
    digest, _ = fetch_file(
        "https://codeload.github.com", f"{pair.slug}/tar.gz/{pair.commit}", archive
    )
    if digest != pair.example.archive_sha256:
        raise ValueError("Source archive digest changed. Use --repo with the pinned commit.")
    if not hasattr(tarfile, "data_filter"):
        raise RuntimeError("Update Python to use safe archive extraction, or supply --repo.")
    with tarfile.open(archive) as tar:
        tar.extractall(temp, filter="data")
    (temp / f"{pair.slug.split('/')[1]}-{pair.commit}").rename(root)
    _git(root, "init", "-q", "--template=")
    _git(root, "add", "--force", "--all")
    _git(
        root,
        # Background repacking can race cleanup of this disposable snapshot.
        "-c",
        "gc.auto=0",
        "-c",
        "user.name=Change2Task",
        "-c",
        "user.email=demo@example.invalid",
        "commit",
        "--no-gpg-sign",
        "-qm",
        pair.commit,
    )
    return root


async def check_round_trip(pair: Pair, root: Path, *, leave_challenge: bool) -> None:
    tree = IsolatedWorktree(root)
    for reverse in (pair.reverse, not pair.reverse):
        applied, error = await tree.apply_patch(pair.patch, reverse=reverse)
        if not applied:
            raise ValueError(f"Cannot apply patch at {pair.commit}: {error}")
        files = await tree.changed_files()
        if reverse == pair.reverse:
            scope = get_adapter(pair.family).scope_report(pair, files)
            if files != pair.allowed_paths or not scope.passed:
                raise ValueError(f"Published scope mismatch or protected file: {files}")
        elif files:
            raise ValueError(f"Restoration left changes in {files}.")
    await tree.clean_to_head()
    if leave_challenge:
        applied, error = await tree.apply_patch(pair.patch, reverse=pair.reverse)
        if not applied:
            raise ValueError(error)


def local_plan(
    pair: Pair,
    targets: list[str],
    regressions: list[str],
    use_pytest: bool,
) -> CheckPlan:
    """Only execute explicit probes or reviewed node IDs with a fixed pytest argv."""
    if use_pytest:
        if targets or regressions:
            raise ValueError("Use either --pytest or custom commands.")
        for node in pair.targets + pair.regressions:
            path = node.partition("::")[0]
            if (
                not path.endswith(".py")
                or "::" not in node
                or path.startswith(("-", "@"))
                or "\\" in path
                or Path(path).is_absolute()
                or ".." in Path(path).parts
            ):
                raise ValueError("Expected repository-relative pytest node IDs.")
        argv = [
            shutil.which("python") or sys.executable,
            "-B",
            "-m",
            "pytest",
            "-q",
            "-p",
            "no:cacheprovider",
            "--",
        ]
        goals = [[*argv, node] for node in pair.targets]
        controls = [[*argv, node] for node in pair.regressions]
    else:
        goals = [shlex.split(c) for c in targets]
        controls = [shlex.split(c) for c in regressions]
    if not goals or not controls:
        raise ValueError("Needs trusted --target and --regression commands or --pytest selectors.")
    if len({tuple(a) for a in goals + controls}) != len(goals) + len(controls):
        raise ValueError("Target and regression checks must all be distinct.")
    return CheckPlan(
        pair.pair_id, _checks(goals, CheckKind.TARGET), _checks(controls, CheckKind.REGRESSION)
    )


def _example_env(temp: Path, requirements: tuple[str, ...]) -> Path:
    installer = os.getenv("CHANGE2TASK_INSTALLER", "auto")
    if installer not in {"auto", "uv", "pip"}:
        raise ValueError("CHANGE2TASK_INSTALLER must be auto, uv or pip.")
    uv = shutil.which("uv")
    if installer == "uv" and not uv:
        raise ValueError("CHANGE2TASK_INSTALLER=uv requires uv on PATH.")
    if uv and installer != "pip":
        env = temp / "uv-env"
        try:
            subprocess.run(
                [uv, "venv", "--python", sys.executable, str(env)],
                check=True, cwd=temp, timeout=300,
            )
            subprocess.run(
                [uv, "pip", "install", "--python", str(env / "bin/python"), *requirements],
                check=True, cwd=temp, timeout=300,
            )
            return env
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
            if installer == "uv":
                raise
            print(f"uv setup failed ({exc}). Retrying with pip in a fresh venv.", file=sys.stderr)
    env = temp / "pip-env"
    subprocess.run(
        [sys.executable, "-m", "venv", str(env)], check=True, cwd=temp, timeout=300,
    )
    subprocess.run(
        [str(env / "bin/python"), "-m", "pip", "install", *requirements],
        check=True, cwd=temp, timeout=300,
    )
    return env


def example_plan(pair: Pair, temp: Path) -> CheckPlan:
    if not pair.example:
        raise ValueError("Supply --target and --regression with trusted commands.")
    env = _example_env(temp, pair.example.requirements)
    python = str(env / "bin/python")
    django = pair.example == EXAMPLES["django"]
    runner = (
        ["tests/runtests.py", "--parallel", "1", "--verbosity", "2"]
        if django
        else ["-m", "pytest", "-v", "-p", "no:cacheprovider", "--"]
    )
    home = temp / "home"
    home.mkdir()
    environment = {
        "HOME": str(home),
        "PATH": str(env / "bin") + os.pathsep + os.defpath,
        "PYTHONPATH": "." if django else "src",
        "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
        "PYTHONNOUSERSITE": "1",
        "LANG": "en_US.UTF-8",
    }
    targets = _checks([[python, "-B", *runner, *pair.targets]], CheckKind.TARGET)
    controls = _checks([[python, "-B", *runner, *pair.regressions]], CheckKind.REGRESSION)
    for spec, selectors in ((targets[0], pair.targets), (controls[0], pair.regressions)):
        spec.environment = environment
        spec.expected_tests = selectors
    return CheckPlan(pair.pair_id, targets, controls)
