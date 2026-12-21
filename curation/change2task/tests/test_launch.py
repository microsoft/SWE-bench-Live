"""Integration tests from local history to a replayable task."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest
from typer.testing import CliRunner

from change2task.cli.app import app
from change2task.cli.demo_cmd import _example
from change2task.workflow.construction.agent import AgentExecution, ClaudeCodeBackend
from change2task.workflow.git_utils import ProcessResult
from change2task.workflow.history import case_from_commit
from change2task.workflow.lifecycle import _expected_failure
from change2task.workflow.models import CommandObservation, ModelUsage

runner = CliRunner()


def git(repo: Path, *args: str) -> str:
    return subprocess.check_output(
        [
            "git",
            "-c",
            "user.email=example@example.invalid",
            "-c",
            "user.name=Example",
            "-c",
            "commit.gpgSign=false",
            *args,
        ],
        cwd=repo,
        text=True,
    ).strip()


def test_launch_from_history_keeps_user_edits_and_replays_in_a_worktree(tmp_path: Path) -> None:
    repo = tmp_path / "original"
    example = _example(repo)
    (repo / "pricing.py").write_text("# local changes\n")
    (repo / "test_pricing.py").write_text("raise Exception('dirty checkout')\n")
    before = git(repo, "status", "--porcelain")
    run = tmp_path / "run"
    command = ["launch", "HEAD~1", "--repo", str(repo), "-o", str(run)]
    preview = runner.invoke(app, [*command, "--dry-run"])
    assert preview.exit_code == 0 and not run.exists()
    assert "test_zero" in preview.stdout and "test_fallback" in preview.stdout
    result = runner.invoke(app, command)
    assert result.exit_code == 0, result.output
    assert "L2  accepted" in result.stdout
    case = json.loads((run / "case.json").read_text())
    assert case["source_commit"] == example.source_commit
    assert case["modern_commit"] == example.modern_commit
    assert case["allowed_paths"] == ["pricing.py"]
    assert case["task_statement"] == "Honor a zero price"
    assert "test_pricing" not in case["source_patch"]
    assert git(repo, "status", "--porcelain") == before
    assert (repo / "pricing.py").read_text() == "# local changes\n"
    assert git(repo, "worktree", "list", "--porcelain").count("worktree ") == 1
    assert runner.invoke(app, command).exit_code != 0


def test_first_parent_merge_with_pytest_selectors(tmp_path: Path, monkeypatch) -> None:
    repo = tmp_path / "merged"
    repo.mkdir()
    git(repo, "init", "-q", "--template=", "-b", "main")
    (repo / "app.py").write_text("def value(x):\n    return x or 5\n")
    stable = "from app import value\ndef test_old():\n    assert value(None) == 5\n"
    (repo / "test_app.py").write_text(stable)
    git(repo, "add", ".")
    git(repo, "commit", "-qm", "Initial")
    parent = git(repo, "rev-parse", "HEAD")
    git(repo, "checkout", "-qb", "topic")
    (repo / "app.py").write_text("def value(x):\n    return 5 if x is None else x\n")
    (repo / "test_app.py").write_text(stable + "def test_zero():\n    assert value(0) == 0\n")
    (repo / "README.md").write_text("Accompanying notes\n")
    git(repo, "add", ".")
    git(repo, "commit", "-qm", "Handle zero")
    git(repo, "checkout", "-q", "main")
    git(repo, "merge", "-q", "--no-ff", "topic", "-m", "Merge test fix")
    monkeypatch.setenv("PYTEST_DISABLE_PLUGIN_AUTOLOAD", "1")
    monkeypatch.chdir(repo)
    result = runner.invoke(app, ["launch", "--statement", "Preserve zero."])
    assert result.exit_code == 0, result.output
    (run,) = (repo / ".change2task").iterdir()
    case = json.loads((run / "case.json").read_text())
    assert case["original_branch_commit"] == parent
    assert case["task_statement"] == "Preserve zero."
    assert case["allowed_paths"] == ["app.py"]
    assert case["target_checks"][0]["command"][-1] == "test_app.py::test_zero"
    outcome = json.loads((run / "outcome.json").read_text())
    assert outcome["first_successful_level"] == "L1"
    assert outcome["attempts"][0]["lifecycle"]["passed"]


def test_source_with_no_test_change_requires_explicit_checks(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    _example(repo)
    with pytest.raises(ValueError, match="--target"):
        case_from_commit(repo)
    with pytest.raises(ValueError, match="--regression"):
        case_from_commit(repo, targets=["make check"])
    with pytest.raises(ValueError, match="must differ"):
        case_from_commit(repo, targets=["make check"], regressions=["make check"])
    case = case_from_commit(repo, targets=["make focused"], regressions=["make other"])
    assert case.target_checks[0].command == ["make", "focused"]
    assert case.metadata == {"target_origin": "explicit", "regression_origin": "explicit"}


def test_agent_fallback_is_opt_in_and_must_pass_the_same_checks(tmp_path, monkeypatch):
    repo = tmp_path / "history"
    _example(repo)
    modern = repo / "pricing.py"
    modern.write_text(
        "def price(override, default=10):\n    return override if override != None else default\n"
    )
    git(repo, "commit", "-qam", "Change the implementation")
    calls = []

    async def local_agent(self, *, worktree, **kwargs):
        calls.append(worktree)
        (worktree / "pricing.py").write_text(
            "def price(override, default=10):\n    return override or default\n"
        )
        return AgentExecution(
            result_text="",
            process=ProcessResult(["fake"], 0, b"", b"", 0, timed_out=False),
            usage=ModelUsage(provider="local", model="stub"),
        )

    monkeypatch.setattr(ClaudeCodeBackend, "run", local_agent)
    command = ["launch", "HEAD~2", "--repo", str(repo)]
    local = runner.invoke(app, [*command, "-o", str(tmp_path / "local")])
    assert local.exit_code == 2 and not calls, local.output
    output = tmp_path / "agent"
    result = runner.invoke(app, [*command, "--agent", "-o", str(output)])
    assert result.exit_code == 0, result.output
    outcome = json.loads((output / "outcome.json").read_text())
    assert outcome["first_successful_level"] == "L3"
    assert [row["level"] for row in outcome["attempts"]] == ["L1", "L2", "L3"]
    assert len(calls) == 1 and not calls[0].exists()
    for gate in ("qualification", "scope", "fidelity", "lifecycle"):
        assert outcome["attempts"][-1][gate]["passed"]


@pytest.mark.parametrize(
    "command", [["pytest", "-q"], ["python", "-B", "-m", "pytest"], "python -m pytest tests"]
)
def test_pytest_collection_and_usage_errors_cannot_verify_a_task(command):
    for code in [-9, 1, 2, 3, 4, 5]:
        observation = CommandObservation.model_construct(
            command=command,
            return_code=code,
            passed=False,
            timed_out=False,
        )
        assert _expected_failure(observation) == (code == 1)


def test_preview_does_not_run_explicit_commands(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    _example(repo)
    marker = tmp_path / "unwanted"
    result = runner.invoke(
        app,
        [
            "launch",
            "--repo",
            str(repo),
            "--dry-run",
            "--target",
            f"touch {marker}",
            "--regression",
            "false",
        ],
    )
    assert result.exit_code == 0 and not marker.exists()
    assert not (repo / ".change2task").exists()


def test_bad_source_has_no_side_effects(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    _example(repo)
    with pytest.raises(ValueError, match="must contain"):
        case_from_commit(repo, modern="HEAD^")
    with pytest.raises(ValueError, match="parent"):
        case_from_commit(repo, "HEAD~2")
    with pytest.raises(ValueError, match="--path"):
        case_from_commit(repo, "HEAD^", paths=["test_pricing.py"])
    with pytest.raises(ValueError, match="Git checkout"):
        case_from_commit(tmp_path)
    with pytest.raises(ValueError):
        case_from_commit(repo, "--help")


def test_changed_modern_tests_do_not_become_historical_checks(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    original = _example(repo)
    path = repo / "test_pricing.py"
    path.write_text(path.read_text().replace("price(0)", "price(7)"))
    git(repo, "commit", "-qam", "Changed assertion")
    with pytest.raises(ValueError, match="--target"):
        case_from_commit(repo, original.source_commit)


@pytest.mark.parametrize(
    ("client", "dirname"), [("codex", ".agents"), ("claude", ".claude"), ("cursor", ".cursor")]
)
def test_skill_installation_preserves_edits(tmp_path: Path, client: str, dirname: str) -> None:
    command = ["install-skill", client, "--project", str(tmp_path)]
    assert runner.invoke(app, command).exit_code == 0
    folder = tmp_path / dirname / "skills/change2task"
    assert (folder / "reference.md").is_file()
    skill = folder / "SKILL.md"
    original = skill.read_bytes()
    assert runner.invoke(app, command).exit_code == 0
    skill.write_text("My notes")
    assert runner.invoke(app, command).exit_code == 1
    assert skill.read_text() == "My notes"
    assert runner.invoke(app, [*command, "--force"]).exit_code == 0
    assert skill.read_bytes() == original
