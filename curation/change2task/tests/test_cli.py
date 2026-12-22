"""Smoke tests for the public CLI surface."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest
from typer.testing import CliRunner

from change2task.cli.app import app

runner = CliRunner()


def test_cli_only_exposes_public_method_commands() -> None:
    result = runner.invoke(app, ["--help"])

    assert result.exit_code == 0
    assert "build-case" in result.stdout
    assert "case-schema" in result.stdout
    assert "validate-case" in result.stdout
    assert "inspect-data" in result.stdout
    assert "demo" in result.stdout
    assert "rq3" not in result.stdout.lower()
    assert "evidence" not in result.stdout.lower()


def test_validate_case_accepts_synthetic_example() -> None:
    example = Path(__file__).parents[1] / "examples/task_case.synthetic.json"
    result = runner.invoke(app, ["validate-case", str(example)])

    assert result.exit_code == 0
    assert '"valid": true' in result.stdout
    assert '"family": "bug_fix"' in result.stdout


def test_demo_runs_the_cascade_and_preserves_the_checkout(tmp_path: Path) -> None:
    output = tmp_path / "new example"
    result = runner.invoke(app, ["demo", "-o", str(output)])
    assert result.exit_code == 0, result.output
    saved = (output / "outcome.json").read_text()
    outcome = json.loads(saved)
    assert outcome["accepted"] and outcome["first_successful_level"] == "L2"
    first, second = outcome["attempts"]
    assert first["level"] == "L1" and first["status"] == "rejected"
    report = second["lifecycle"]
    assert report["passed"] and report["repeat_count"] == 2
    for key in ["healthy", "challenge", "restored"]:
        state = report[key]
        assert len(state["observations"]) == 4
        assert state["target_passed"] == (key != "challenge")
        assert state["regression_passed"] and state["stable"]
    assert "default=10" in outcome["task_patch"]
    assert "override is None" in (output / "repo/pricing.py").read_text()
    assert not any((output / "worktrees").iterdir())
    assert runner.invoke(app, ["demo", "-o", str(output)]).exit_code != 0
    assert (output / "outcome.json").read_text() == saved


def test_no_agent_stops_after_two_failed_routes(tmp_path: Path, monkeypatch) -> None:
    from change2task.cli.demo_cmd import _example
    from change2task.workflow.construction.agent import ClaudeCodeBackend

    async def unexpected_agent(*args, **kwargs):
        pytest.fail("no-agent mode invoked a model")

    monkeypatch.setattr(ClaudeCodeBackend, "run", unexpected_agent)
    repo = tmp_path / "repo"
    case = _example(repo)
    case.source_patch = case.source_patch.replace("override is None", "override == -1")
    path = tmp_path / "case.json"
    path.write_text(case.model_dump_json())
    result = runner.invoke(
        app,
        [
            "build-case",
            str(path),
            "--repository-cache",
            str(repo),
            "--run-root",
            str(tmp_path / "run"),
            "--no-agent",
        ],
    )
    assert result.exit_code == 2, result.output
    outcome = json.loads(result.stdout)
    assert not outcome["accepted"]
    assert [attempt["level"] for attempt in outcome["attempts"]] == ["L1", "L2"]


@pytest.mark.parametrize("mistake", ["target", "regression", "duplicate_id"])
def test_validate_case_rejects_misclassified_checks(tmp_path: Path, mistake: str) -> None:
    example = Path(__file__).parents[1] / "examples/task_case.synthetic.json"
    case = json.loads(example.read_text())
    case["source_request"] = "do not print this"
    if mistake == "duplicate_id":
        case["target_checks"][0]["check_id"] = case["regression_checks"][0]["check_id"]
    else:
        case[f"{mistake}_checks"][0]["kind"] = "build"
    path = tmp_path / "invalid.json"
    path.write_text(json.dumps(case))
    result = runner.invoke(app, ["validate-case", str(path)])
    assert result.exit_code == 2
    assert "do not print this" not in result.output
    assert "checks" in result.output


def test_build_case_runs_l1_end_to_end(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init"], cwd=repo, check=True, capture_output=True)
    subprocess.run(
        ["git", "config", "user.email", "test@example.com"],
        cwd=repo,
        check=True,
    )
    subprocess.run(
        ["git", "config", "user.name", "Change2Task Test"],
        cwd=repo,
        check=True,
    )
    (repo / "app.py").write_text('STATE = "fixed"\n', encoding="utf-8")
    (repo / "target.py").write_text(
        'from app import STATE\nraise SystemExit(0 if STATE == "fixed" else 1)\n',
        encoding="utf-8",
    )
    (repo / "regression.py").write_text("raise SystemExit(0)\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-m", "healthy base"], cwd=repo, check=True)
    head = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    case = {
        "freeze_id": "cli-test",
        "case_id": "CLI_L1",
        "family": "bug_fix",
        "repository": "example/repo",
        "source_collection": "synthetic",
        "source_case_id": "source",
        "source_request": "fix state",
        "source_patch": (
            "diff --git a/app.py b/app.py\n"
            "index 1111111..2222222 100644\n"
            "--- a/app.py\n"
            "+++ b/app.py\n"
            "@@ -1 +1 @@\n"
            '-STATE = "bug"\n'
            '+STATE = "fixed"\n'
        ),
        "source_commit": "1" * 40,
        "modern_commit": head,
        "task_statement": "fix state",
        "modern_host_files": ["app.py"],
        "allowed_paths": ["app.py"],
        "source_target_check_ids": ["source-target"],
        "source_regression_check_ids": ["source-regression"],
        "target_checks": [
            {
                "check_id": "target",
                "kind": "target",
                "command": ["python", "target.py"],
                "environment": {"SYNTHETIC_TOKEN": "do-not-record"},
            }
        ],
        "regression_checks": [
            {
                "check_id": "regression",
                "kind": "regression",
                "command": ["python", "regression.py"],
            }
        ],
    }
    case_path = tmp_path / "case.json"
    case_path.write_text(json.dumps(case), encoding="utf-8")
    run_root = tmp_path / "run"
    output = tmp_path / "outcome.json"

    result = runner.invoke(
        app,
        [
            "build-case",
            str(case_path),
            "--repository-cache",
            str(repo),
            "--run-root",
            str(run_root),
            "--output",
            str(output),
        ],
    )

    assert result.exit_code == 0, result.stdout
    outcome = json.loads(output.read_text(encoding="utf-8"))
    assert outcome["accepted"] is True
    assert outcome["first_successful_level"] == "L1"
    assert (run_root / "ledger/tables/construction_outcomes.jsonl").is_file()
    case_ledger = (run_root / "ledger/tables/cases.jsonl").read_text(
        encoding="utf-8"
    )
    assert "do-not-record" not in case_ledger
    assert '"SYNTHETIC_TOKEN":"<redacted>"' in case_ledger
    assert not any((run_root / "worktrees/construction").iterdir())
