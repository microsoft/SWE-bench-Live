"""A small, offline example that exercises the real construction cascade."""

from __future__ import annotations

import asyncio
import subprocess
import tempfile
from pathlib import Path
from typing import Annotated

import typer

from change2task.cli.replay_cmd import verify
from change2task.workflow.construction import CaseBuilder
from change2task.workflow.history import case_from_commit, check_git_environment
from change2task.workflow.ledger import ConstructionLedger
from change2task.workflow.models import TaskCase
from change2task.workflow.replay import EXAMPLES


def _example(repo: Path) -> TaskCase:
    repo.mkdir()

    def git(*args: str) -> str:
        result = subprocess.run(
            ["git", "-c", "core.hooksPath=/dev/null", "-c", "core.autocrlf=false", *args],
            cwd=repo,
            capture_output=True,
            text=True,
            check=True,
        )
        return result.stdout

    def revision(message: str, source: str) -> str:
        (repo / "pricing.py").write_text(source, encoding="utf-8")
        git("add", "pricing.py", "test_pricing.py")
        git(
            "-c",
            "user.name=Change2Task Demo",
            "-c",
            "user.email=demo@example.invalid",
            "commit",
            "--no-gpg-sign",
            "-qm",
            message,
        )
        return git("rev-parse", "HEAD").strip()

    git("init", "-q", "--template=")
    # The builder also invokes Git in a detached worktree of this synthetic repo.
    git("config", "--local", "core.hooksPath", "/dev/null")
    git("config", "--local", "diff.noprefix", "false")
    signature = "def price(override, default=10):\n"
    tests = (
        "import unittest\nfrom pricing import price\n\n"
        "class PricingTests(unittest.TestCase):\n"
        "    def test_fallback(self):\n"
        "        self.assertEqual(price(None), 10)\n"
        "        self.assertEqual(price(3), 3)\n"
    )
    test_file = repo / "test_pricing.py"
    test_file.write_text(tests, encoding="utf-8")
    revision("Add price lookup", signature + "    return override or default\n")
    fixed = "    return default if override is None else override\n"
    test_file.write_text(
        tests + "\n    def test_zero(self):\n        self.assertEqual(price(0), 0)\n",
        encoding="utf-8",
    )
    source = revision("Honor a zero price", signature + fixed)
    # The surrounding context evolves, but the fixed line remains unique.
    revision(
        "Document the pricing rule", signature + '    """Return the current price."""\n' + fixed
    )
    return case_from_commit(
        repo, source, statement="Preserve a price of zero. Only None should select the default."
    )


def _run(root: Path) -> None:
    repo = root / "repo"
    case = _example(repo)
    (root / "case.json").write_text(case.model_dump_json(indent=2) + "\n", encoding="utf-8")
    builder = CaseBuilder(
        repository_cache=repo,
        worktrees_root=root / "worktrees",
        ledger=ConstructionLedger(root / "ledger"),
        max_l3_attempts=0,
    )
    outcome = asyncio.run(builder.build(case))
    (root / "outcome.json").write_text(outcome.model_dump_json(indent=2) + "\n", encoding="utf-8")
    typer.echo(case.task_statement)
    for attempt in outcome.attempts:
        typer.echo(f"{attempt.level.value}  {attempt.status.value}")
    if not outcome.attempts:
        typer.echo(f"Base preflight failed: {outcome.terminal_failure}", err=True)
        raise typer.Exit(code=2)
    report = outcome.attempts[-1].lifecycle
    if report:
        states = (report.healthy, report.challenge, report.restored)
        heading = f"Checks ({report.repeat_count} runs per state)"
        typer.echo(f"{heading:<29}{'Healthy':<9}{'Task':<6}Restored")
        for label, field in (("Target", "target_passed"), ("Regression", "regression_passed")):
            cells = ["PASS" if getattr(state, field) else "FAIL" for state in states]
            typer.echo(f"{label:<29}{cells[0]:<9}{cells[1]:<6}{cells[2]}")
    if not outcome.accepted:
        typer.echo(f"Demo failed: {outcome.attempts[-1].feedback}", err=True)
        raise typer.Exit(code=2)


def demo(
    example: Annotated[
        str, typer.Option(help="pricing (offline), towncrier, or django.")
    ] = "pricing",
    output: Annotated[
        Path | None, typer.Option("--output", "-o", help="Keep the demo in a new directory.")
    ] = None,
) -> None:
    """Build a local task or verify a real public example. No model calls."""
    if example != "pricing":
        if example not in EXAMPLES:
            raise typer.BadParameter("Choose pricing, towncrier, or django.")
        verify(EXAMPLES[example].pair_id, output=output)
        return
    try:
        check_git_environment()
        if output is None:
            with tempfile.TemporaryDirectory(prefix="change2task-") as root:
                _run(Path(root))
        else:
            output.mkdir(parents=True, exist_ok=False)
            _run(output)
            typer.echo(f"Saved case, repository, ledger and outcome in {output}")
    except typer.Exit:
        raise
    except FileExistsError as exc:
        raise typer.BadParameter("Choose a new directory.", param_hint="--output") from exc
    except (OSError, subprocess.SubprocessError, RuntimeError, ValueError) as exc:
        typer.echo(f"Demo failed: {getattr(exc, 'stderr', None) or exc}", err=True)
        raise typer.Exit(code=1) from exc
