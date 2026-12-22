"""Public 0.3 CLI smoke tests. No network, model, or external dataset needed."""

from __future__ import annotations

import hashlib
import io
import json
import subprocess
import sys
from pathlib import Path

import pytest
from typer.testing import CliRunner

from change2task.cli.app import app
from change2task.cli.demo_cmd import _example
from change2task.core.diff_parser import is_test_file
from change2task.llm.validator import extract_diff_from_response
from change2task.workflow.adapters import get_adapter
from change2task.workflow.construction.agent import AgentExecution, ClaudeCodeBackend
from change2task.workflow.git_utils import ProcessResult
from change2task.workflow.history import case_from_commit
from change2task.workflow.lifecycle import classify_result
from change2task.workflow.models import CheckResult, ModelUsage, TaskFamily
from change2task.workflow.replay import EXAMPLES, read_pair, solver_view

runner = CliRunner()


def git(repo: Path, *args: str) -> str:
    return subprocess.check_output(
        [
            "git",
            "-c",
            "user.name=Example",
            "-c",
            "user.email=test@example.invalid",
            "-c",
            "commit.gpgSign=false",
            *args,
        ],
        cwd=repo,
        text=True,
    )


def invoke(*args):
    result = runner.invoke(app, list(map(str, args)))
    assert result.exit_code == 0, result.output or repr(result.exception)
    return result.output


@pytest.mark.parametrize(
    "path",
    [
        "src/_pytest/config.py",
        "fsspec/utils.py",
        "msgspec_main.py",
        "openapi_spec_parser.py",
        "src/contest/foo.py",
    ],
)
def test_production_paths(path):
    assert not is_test_file(path)


@pytest.mark.parametrize(
    "path",
    [
        "pkg/tests/check.py",
        "test_x.py",
        "foo_test.go",
        "x.spec.ts",
        r"ui\__tests__\app.ts",
        "spec/models/user_spec.rb",
    ],
)
def test_protected_paths(path):
    assert is_test_file(path)


@pytest.mark.parametrize(
    "cmd,code,text",
    [
        ("python -m unittest", 1, "Ran 1 test in 0.1s\nFAILED (errors=1)"),
        ("python -m unittest", 0, "Ran 0 tests in 0.1s\nOK"),
        ("python -m unittest", 1, "Ran 2 tests in 0.1s\nFAILED (failures=1)"),
        ("pytest", 1, "1 error in 0.01s"),
        ("pytest", 1, "ModuleNotFoundError: missing\n1 failed in 0.2s"),
        ("python -m pytest", 1, "1 failed, 1 passed in 0.31s"),
        ("pytest", 0, "1 skipped in 0.01s"),
        ("pytest", 1, "1 failed, 1 error in 0.01s"),
        ("pytest", 1, "1 failed, 1 skipped in 0.01s"),
        ("pytest", 2, "1 failed in 0.01s"),
        ("run", 1, "Traceback (most recent call last):"),
        ("run", 127, ""),
        ("go test ./...", 1, "FAIL repo [build failed]"),
        ("go test ./...", 0, "? repo [no test files]"),
        ("go test ./...", 0, "ok repo 0.3s [no tests to run]"),
        ("uv run /usr/bin/pytest", 1, "no summary"),
        ("run", None, ""),
    ],
)
def test_runner_errors(cmd, code, text):
    assert classify_result(cmd, code, text)[0] == CheckResult.ERROR


def test_unittest_import_error_cannot_verify(tmp_path):
    repo = tmp_path / "repo"
    _example(repo)
    path = repo / "pricing.py"
    (repo / "test_independent.py").write_text(
        "import unittest\nclass Control(unittest.TestCase):\n"
        "    def test_math(self):\n        self.assertEqual(2 + 2, 4)\n"
    )
    git(repo, "add", "test_independent.py")
    path.write_text("import missing_test_dependency_xyz\n" + path.read_text())
    git(repo, "commit", "-qam", "Break imports")
    path.write_text(path.read_text().split("\n", 1)[1])
    git(repo, "commit", "-qam", "Fix import")
    out = tmp_path / "out"
    result = runner.invoke(
        app,
        [
            "launch",
            "--repo",
            str(repo),
            "--target",
            "python -B -m unittest test_pricing.PricingTests.test_zero",
            "--regression",
            "python -B -m unittest test_independent.Control.test_math",
            "-o",
            str(out),
        ],
    )
    assert result.exit_code == 2, result.output
    outcome = json.loads((out / "outcome.json").read_text())
    check = outcome["attempts"][0]["lifecycle"]["challenge"]["observations"][0]
    assert check["result_kind"] == "execution_error"
    lifecycle = outcome["attempts"][0]["lifecycle"]
    assert lifecycle["healthy"]["target_passed"] and lifecycle["restored"]["target_passed"]
    assert lifecycle["challenge"]["regression_passed"]
    assert not outcome["accepted"]


def test_test_generation_permissions(tmp_path):
    repo = tmp_path / "repo"
    _example(repo)
    case = case_from_commit(repo, "HEAD~1", family=TaskFamily.TEST_GENERATION)
    adapter = get_adapter(case.family)
    assert adapter.scope_report(case, ["pricing.py"]).passed
    assert not adapter.scope_report(case, ["test_pricing.py"]).passed
    assert adapter.evaluation_scope_report(case, ["tests/test_change2task_generated.py"]).passed
    for path in (
        "pricing.py",
        "test_pricing.py",
        "tests/test_other.py",
        "nested/tests/test_change2task_generated.py",
    ):
        assert not adapter.evaluation_scope_report(case, [path]).passed
    with pytest.raises(ValueError, match="dedicated"):
        case_from_commit(
            repo, "HEAD~1", family=TaskFamily.TEST_GENERATION, evaluation_paths=["test_pricing.py"]
        )


def test_git_pr_and_preflight(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    case = _example(repo)
    git(repo, "remote", "add", "origin", "git@github.com:example/pricing.git")
    assert "0.3.0" in invoke("--version")
    assert case.modern_commit in invoke("doctor", "--repo", repo)
    response = {
        "merged_at": "2025-01-01",
        "title": "Handle zero",
        "merge_commit_sha": case.source_commit,
    }

    def query(url, timeout):
        assert url == "https://api.github.com/repos/example/pricing/pulls/42"
        return io.BytesIO(json.dumps(response).encode())

    monkeypatch.setattr("urllib.request.urlopen", query)
    out = tmp_path / "run"
    invoke("launch", "--repo", repo, "--pr", "42", "-o", out)
    payload = json.loads((out / "case.json").read_text())
    assert payload["metadata"]["github_pr"] == "example/pricing#42"
    assert payload["task_statement"] == "Handle zero"
    response["merged_at"] = None
    assert runner.invoke(app, ["launch", "--repo", str(repo), "--pr", "42"]).exit_code == 1


def test_batch_partial_failure(tmp_path):
    _example(tmp_path / "repo")
    manifest = tmp_path / "batch.jsonl"
    manifest.write_text(
        '{"repo":"repo","revision":"HEAD~1","modern":"HEAD~1"}\n'
        'broken JSON\n{"repo":"repo","agent":true}\n'
        '{"repo":"repo","revision":"HEAD~1","family":"bug_fix"}\n'
    )
    out = tmp_path / "batch"
    args = ["batch", "--manifest", str(manifest), "-o", str(out)]
    preview = runner.invoke(app, [*args, "--dry-run"])
    assert preview.exit_code == 2 and not out.exists()
    result = runner.invoke(app, args)
    assert result.exit_code == 2, result.output
    rows = list(map(json.loads, (out / "results.jsonl").read_text().splitlines()))
    assert [r["status"] for r in rows] == ["accepted", "error", "error", "accepted"]
    assert [rows[0]["level"], rows[3]["level"]] == ["L1", "L2"]
    assert json.loads((out / "summary.json").read_text())["error"] == 2
    assert runner.invoke(app, args).exit_code == 1


@pytest.fixture
def public_pair(tmp_path):
    repo = tmp_path / "repo"
    case = _example(repo)
    patch = git(repo, "diff", "HEAD~2", "HEAD~1", "--", "pricing.py")
    sha = hashlib.sha256(patch.encode()).hexdigest()
    row = {
        "pair_id": "bug_fix::sample",
        "family": "bug_fix",
        "repository": {"slug": "examples/pricing"},
        "schema_version": "change2task.public-task-pair.v1",
        "content_hashes": {"challenge_patch_sha256": sha, "restoration_patch_sha256": sha},
        "change2task_task": {
            "base_commit": case.source_commit,
            "challenge_patch": patch,
            "restoration_patch": patch,
            "challenge_apply_mode": "reverse",
            "restoration_apply_mode": "forward",
            "artifact_availability": "embedded",
            "changed_paths": ["pricing.py"],
            "task_statement": "Respect zero",
            "contract": {"allowed_output": "implementation"},
            "target_tests": [],
            "regression_tests": [],
            "verification_commands": ["never run me"],
        },
    }
    data = tmp_path / "pair.jsonl"
    data.write_text(json.dumps(row) + "\n")
    return repo, data, row


def test_round_trip_and_verification(tmp_path, public_pair, monkeypatch):
    monkeypatch.delenv("PYTHONDONTWRITEBYTECODE", raising=False)
    repo, data, row = public_pair
    out = tmp_path / "export"
    (repo / "pricing.py").write_text("dirty")
    args = ["--pair-id", row["pair_id"], "--data", str(data), "--repo", str(repo)]
    invoke("replay", *args, "-o", out)
    assert "override or default" in (out / "repo/pricing.py").read_text()
    assert not (out / "repo/.git").exists()
    assert "patch" not in (out / "task.json").read_text()
    assert runner.invoke(app, ["replay", *args, "-o", str(out)]).exit_code == 2
    assert runner.invoke(app, ["verify", *args]).exit_code == 1
    report = tmp_path / "validation"
    cmd = f"{sys.executable} -m unittest test_pricing.PricingTests."
    invoke(
        "verify",
        *args,
        "--target",
        cmd + "test_zero",
        "--regression",
        cmd + "test_fallback",
        "-o",
        report,
    )
    lifecycle = json.loads((report / "report.json").read_text())["lifecycle"]
    assert lifecycle["passed"] and len(lifecycle["challenge"]["observations"]) == 4
    assert (repo / "pricing.py").read_text() == "dirty"


@pytest.mark.parametrize(
    "key,value",
    [
        ("challenge_patch", "tampered"),
        ("restoration_patch", "tampered"),
        ("artifact_availability", "reference_only_license_restriction"),
        ("restoration_apply_mode", "reverse"),
        ("changed_paths", ["different.py"]),
    ],
)
def test_pair_rejected_before_export(tmp_path, public_pair, key, value):
    repo, data, row = public_pair
    row["change2task_task"][key] = value
    data.write_text(json.dumps(row))
    out = tmp_path / "export"
    result = runner.invoke(
        app,
        [
            "replay",
            "--pair-id",
            row["pair_id"],
            "--data",
            str(data),
            "--repo",
            str(repo),
            "-o",
            str(out),
        ],
    )
    assert result.exit_code == 1 and not out.exists(), result.output


@pytest.mark.parametrize("example", EXAMPLES.values())
def test_real_metadata(example, tmp_path):
    data = Path(__file__).parents[1] / "datasets"
    pair = read_pair(example.pair_id, data, tmp_path, offline=True)
    assert pair.example == example and pair.targets and pair.regressions


@pytest.mark.parametrize("example", EXAMPLES.values())
def test_reviewed_solver_view(example, tmp_path):
    pair = read_pair(example.pair_id, Path("datasets"), tmp_path, offline=True)
    oracle = tmp_path / example.oracle_module
    oracle.parent.mkdir(parents=True)
    other = tmp_path / "visible.py"
    other.write_text("other code")
    oracle.symlink_to(other)
    with pytest.raises(ValueError, match="missing or linked"):
        solver_view(pair, tmp_path)
    oracle.unlink()
    oracle.write_text("hidden")
    view = solver_view(pair, tmp_path)
    assert not oracle.exists() and other.read_text() == "other code"
    assert set(view) == {"family", "task_statement", "allowed_output"}
    assert view["task_statement"] == example.solver_statement
    assert all(node not in json.dumps(view) for node in pair.targets + pair.regressions)


def test_unreviewed_solver_view_rejected(tmp_path, public_pair):
    repo, data, row = public_pair
    out = tmp_path / "unreviewed"
    result = runner.invoke(app, [
        "replay", "--solver", "--repo", str(repo), "--data", str(data),
        "--pair-id", row["pair_id"], "-o", str(out),
    ])
    assert result.exit_code == 1 and "reviewed example" in result.output
    assert not out.exists()


def test_hunk_end_preserved():
    text = "--- a/file\n+++ b/file\n@@ -1,2 +1,2 @@\n-old\n+new\n   \n"
    assert extract_diff_from_response("```diff\n" + text + "```\n") == text
    assert extract_diff_from_response(text[:-1]) == text


@pytest.mark.parametrize("status", [0, 1])
def test_ranked_l3_text_candidates(tmp_path, monkeypatch, status):
    repo = tmp_path / "repo"
    _example(repo)
    path = repo / "pricing.py"
    path.write_text(
        "def price(override, default=10):\n    return override if override != None else default\n"
    )
    git(repo, "commit", "-qam", "Rewrite")
    patches = []
    for extra in ("    # extra\n", ""):
        path.write_text(
            "def price(override, default=10):\n" + extra + "    return override or default\n"
        )
        patches.append(git(repo, "diff"))
    git(repo, "restore", "pricing.py")

    async def generate(self, **kwargs):
        return AgentExecution(
            result_text="```diff\n" + patches.pop(0) + "```",
            process=ProcessResult(["stub"], status, b"", b"", 0, False),
            usage=ModelUsage(provider="local", model="stub"),
        )

    monkeypatch.setattr(ClaudeCodeBackend, "run", generate)
    monkeypatch.setenv("CHANGE2TASK_L3_MAX_ATTEMPTS", "2")
    monkeypatch.setenv("CHANGE2TASK_L3_CANDIDATES_PER_ROUND", "2")
    out = tmp_path / "out"
    result = runner.invoke(
        app, ["launch", "HEAD~2", "--repo", str(repo), "--agent", "-o", str(out)]
    )
    assert result.exit_code == (2 if status else 0), result.output
    outcome = json.loads((out / "outcome.json").read_text())
    first, second = outcome["attempts"][-2:]
    assert not patches and outcome["accepted"] == (status == 0)
    if not status:
        assert first["candidate_rank"] == 2 and first["lifecycle"] is None
        assert second["candidate_rank"] == 1 and second["lifecycle"]["passed"]
        assert outcome["accepted_attempt_id"] == second["attempt_id"]


def test_pytest_public_pair(tmp_path, public_pair, monkeypatch):
    repo, data, row = public_pair
    monkeypatch.setenv("PYTEST_DISABLE_PLUGIN_AUTOLOAD", "1")
    task = row["change2task_task"]
    task["target_tests"] = ["test_pricing.py::PricingTests::test_zero"]
    task["regression_tests"] = ["test_pricing.py::PricingTests::test_fallback"]
    data.write_text(json.dumps(row))
    args = ["--pair-id", row["pair_id"], "--data", str(data), "--repo", str(repo), "--pytest"]
    output = tmp_path / "report"
    invoke("verify", *args, "--dry-run", "-o", output)
    assert not output.exists()
    invoke("verify", *args, "-o", output)
    assert json.loads((output / "report.json").read_text())["checks"] == "pytest"
    for label in (task["target_tests"][0], "../foo.py::test_name", "@other.py::x"):
        task["regression_tests"] = [label]
        data.write_text(json.dumps(row))
        assert runner.invoke(app, ["verify", *args, "--dry-run"]).exit_code == 1


def test_go_runner_result():
    assert (
        classify_result("go test .", 1, "--- FAIL: TestFoo (0.1s)\nFAIL")[0] == CheckResult.FAILURE
    )


async def test_staged_changes_are_visible(tmp_path):
    from change2task.workflow.git_utils import IsolatedWorktree

    repo = tmp_path / "repo"
    _example(repo)
    (repo / "pricing.py").write_text("x = 1\n")
    git(repo, "add", "pricing.py")
    tree = IsolatedWorktree(repo)
    assert await tree.changed_files() == ["pricing.py"]
    assert "+x = 1" in await tree.diff()
    assert "-x = 1" in await tree.reverse_diff()


def test_manifest_rejects_one_bad_candidate_and_continues(tmp_path):
    _example(tmp_path / "repo")
    manifest = tmp_path / "items.jsonl"
    manifest.write_text(
        '{"repo":"repo","revision":"HEAD~1",'
        '"targets":["python -B -m unittest test_pricing.PricingTests.test_fallback"],'
        '"regressions":["python -B -m unittest test_pricing.PricingTests.test_zero"]}\n'
        '{"repo":"repo","revision":"HEAD~1"}\n'
    )
    out = tmp_path / "batch"
    result = runner.invoke(app, ["batch", "--manifest", str(manifest), "-o", str(out)])
    assert result.exit_code == 2, result.output
    rows = list(map(json.loads, (out / "results.jsonl").read_text().splitlines()))
    assert rows[0]["status"] == "rejected" and rows[0]["reason"]
    assert rows[1]["status"] == "accepted" and rows[1]["reason"] is None


def test_python_execution_errors_cannot_establish_behavioral_failure():
    for text in (
        "E   SyntaxError: broken",
        "E   FileNotFoundError: missing file",
        "E   PermissionError: denied",
        "E   TimeoutError: limit",
    ):
        assert classify_result("pytest", 1, text + "\n1 failed in 0.1s")[0] == CheckResult.ERROR
    assert classify_result("pytest", 1, "E   AssertionError\n1 failed in 0.1s") == (
        CheckResult.FAILURE,
        1,
    )


def test_missing_output_is_specific_to_a_test_and_path():
    output = (
        "___ TestCli.test_create ___\n"
        "E   FileNotFoundError: [Errno 2] No such file or directory: 'generated'\n"
        "1 failed in 0.1s"
    )
    expected = {"test_cli.py::TestCli::test_create": "generated"}
    assert classify_result("pytest", 1, output, expected_missing_outputs=expected) == (
        CheckResult.FAILURE,
        1,
    )
    for bad in [output.replace("generated", "fixture"), output.replace("test_create", "other")]:
        result, _ = classify_result("pytest", 1, bad, expected_missing_outputs=expected)
        assert result == CheckResult.ERROR


def test_generated_test_must_expose_the_fault_and_pass_after_restoration(public_pair, tmp_path):
    repo, data, row = public_pair
    submission = tmp_path / "submission.py"
    tests = "from pricing import price\ndef test_zero(): assert price(0) == 0\n"
    tests += "def test_default(): assert price(None) == 10\n"
    submission.write_text(tests)
    cmd = f"{sys.executable} -m unittest test_pricing.PricingTests."
    args = [
        "verify",
        "--repo",
        str(repo),
        "--data",
        str(data),
        "--target",
        cmd + "test_zero",
        "--regression",
        cmd + "test_fallback",
        "--generated-test",
        str(submission),
        "--pair-id",
    ]
    wrong = runner.invoke(app, [*args, row["pair_id"]])
    assert wrong.exit_code == 1 and "test_generation" in wrong.output
    row["family"] = "test_generation"
    row["pair_id"] = "test_generation::sample"
    row["change2task_task"]["contract"]["allowed_output"] = "tests"
    data.write_text(json.dumps(row) + "\n")
    args += [row["pair_id"]]
    output = tmp_path / "valid"
    invoke(*args, "--dry-run", "-o", output)
    assert not output.exists()
    invoke(*args, "-o", output)
    score = json.loads((output / "report.json").read_text())["generated_test"]
    assert score["passed"] and len(score["challenge"]) == len(score["restored"]) == 2
    assert list(score["challenge"][0]["tests"].values()).count("FAILED") == 1
    assert not (repo / "test_change2task_generated.py").exists()
    for name, bad in [
        ("vacuous", "def test_trivial(): assert True"),
        ("always", "def test_bad(): assert False"),
        ("invalid", "def broken!"),
    ]:
        submission.write_text(bad)
        r = runner.invoke(app, [*args, "-o", str(tmp_path / name)])
        assert r.exit_code == 2, r.output
        record = json.loads((tmp_path / name / "report.json").read_text())
        assert record["lifecycle"]["passed"] and not record["generated_test"]["passed"]
