"""Regression tests for standalone installs, PR resolution and example setup."""

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from typer.testing import CliRunner

from change2task.cli.app import app
from change2task.cli.demo_cmd import _example
from change2task.dataset import Source, dataset_url
from change2task.workflow import replay
from change2task.workflow.git_utils import run_process
from change2task.workflow.history import merged_pr


def test_standalone_sources():
    root = Path(__file__).resolve().parents[1] / "src/change2task"
    for name in ("cli/replay_cmd.py", "workflow/lifecycle.py", "workflow/replay.py"):
        path = root / name
        assert path.is_file() and not path.is_symlink() and path.resolve().is_relative_to(root)


@pytest.mark.parametrize("source", list(Source))
def test_published_example_without_checkout(tmp_path, monkeypatch, source):
    data = Path(__file__).resolve().parents[1] / "datasets"
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("CHANGE2TASK_DATA_SOURCE", source)
    example = replay.EXAMPLES["towncrier"]

    def fetch(url, name, dest):
        assert url == dataset_url(source)
        assert name == "task_pairs/feature_addition.jsonl"
        dest.parent.mkdir()
        shutil.copyfile(data / name, dest)

    monkeypatch.setattr(replay, "fetch_file", fetch)
    with pytest.raises(ValueError, match="Supply --data"):
        replay.read_pair(example.pair_id, None, tmp_path, offline=True)
    assert replay.read_pair(example.pair_id, None, tmp_path).pair_id == example.pair_id


@pytest.mark.parametrize("installer", ["auto", "uv", "pip"])
def test_example_installers(tmp_path, monkeypatch, capsys, installer):
    monkeypatch.setenv("CHANGE2TASK_INSTALLER", installer)
    monkeypatch.setattr(shutil, "which", lambda name: "/bin/uv")
    commands = []

    def run(cmd, *, check, cwd, timeout):
        assert check and cwd == tmp_path and timeout > 0
        commands.append(cmd)
        if cmd[:2] == ["/bin/uv", "pip"]:
            raise subprocess.CalledProcessError(1, cmd)

    monkeypatch.setattr(subprocess, "run", run)
    requirements = ("pytest==9.2.0",)
    if installer == "uv":
        with pytest.raises(subprocess.CalledProcessError):
            replay._example_env(tmp_path, requirements)
        assert len(commands) == 2
        return
    env = replay._example_env(tmp_path, requirements)
    assert commands[-1] == [str(env / "bin/python"), "-m", "pip", "install", *requirements]
    if installer == "auto":
        assert commands[0][-1] != str(env)
        assert "Retrying with pip" in capsys.readouterr().err
    else:
        assert len(commands) == 2


def test_github_cli_launch_and_batch(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    case = _example(repo)
    subprocess.run(
        ["git", "remote", "add", "origin", "git@github.com:org/repo.git"], cwd=repo, check=True
    )
    gh = tmp_path / "gh"
    payload = {"merged_at": "2026-01-01", "title": "Fixed", "merge_commit_sha": case.source_commit}
    gh.write_text(
        "#!/bin/sh\n"
        'test "$*" = "api --hostname github.com --cache 1h repos/org/repo/pulls/42" || exit 1\n'
        f"echo '{json.dumps(payload)}'\n"
    )
    gh.chmod(0o700)
    monkeypatch.setenv("PATH", str(tmp_path), prepend=":")
    runner = CliRunner()
    preview = runner.invoke(
        app, ["launch", "--repo", str(repo), "--pr", "42", "--dry-run", "--github-cli"]
    )
    assert preview.exit_code == 0 and case.source_commit[:12] in preview.output
    manifest = tmp_path / "batch.jsonl"
    manifest.write_text('{"repo":"repo","pr":42}\n')
    result = runner.invoke(app, ["batch", "--manifest", str(manifest), "--github-cli", "--dry-run"])
    assert (
        result.exit_code == 0 and json.loads(result.output.splitlines()[0])["status"] == "planned"
    )
    gh.write_text("#!/bin/sh\nexit 1\n")
    with pytest.raises(ValueError, match="local merge commit"):
        merged_pr(repo, 42, github_cli=True)


async def test_task_process_has_no_github_tokens(tmp_path, monkeypatch):
    monkeypatch.setenv("GH_TOKEN", "test-only")
    monkeypatch.setenv("GITHUB_TOKEN", "test-only")
    result = await run_process(
        [
            sys.executable,
            "-c",
            "import os; assert not {'GH_TOKEN','GITHUB_TOKEN'} & os.environ.keys()",
        ],
        cwd=tmp_path,
        timeout_seconds=10,
    )
    assert result.return_code == 0
