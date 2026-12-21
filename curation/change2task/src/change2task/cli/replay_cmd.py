"""CLI for public-pair replay and lifecycle verification."""

from __future__ import annotations

import asyncio
import json
import os
import platform
import shutil
import subprocess
import tarfile
import tempfile
from pathlib import Path
from typing import Annotated

import typer

from change2task import __version__
from change2task.workflow.git_utils import sha256_text
from change2task.workflow.lifecycle import LifecycleValidator
from change2task.workflow.models import CheckKind
from change2task.workflow.replay import (
    check_round_trip,
    example_plan,
    local_plan,
    read_pair,
    snapshot,
)

Data = Annotated[Path | None, typer.Option(exists=True, help="Public v1 dataset or family file.")]
Repo = Annotated[
    Path | None, typer.Option(exists=True, file_okay=False, help="Local Git checkout.")
]
PairID = Annotated[str, typer.Option("--pair-id", help="Published pair ID including family.")]
Output = Annotated[Path, typer.Option("--output", "-o", help="New directory for results.")]
ERRORS = (
    OSError,
    RuntimeError,
    ValueError,
    KeyError,
    TypeError,
    tarfile.TarError,
    subprocess.SubprocessError,
)


def _save(path: Path, record: dict) -> None:
    path.write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _check_destination(output: Path | None) -> None:
    if output and (output.exists() or output.is_symlink()):
        raise typer.BadParameter("Choose a new output directory.", param_hint="--output")


def replay(pair_id: PairID, output: Output, data: Data = None, repo: Repo = None) -> None:
    """Export a challenge snapshot and task statement without executing tests."""
    _check_destination(output)
    try:
        with tempfile.TemporaryDirectory(prefix="c2t-replay-") as directory:
            temp = Path(directory)
            pair = read_pair(pair_id, data, temp)
            root = snapshot(pair, temp, repo)
            asyncio.run(check_round_trip(pair, root, leave_challenge=True))
            output.mkdir(mode=0o700, parents=True, exist_ok=False)
            shutil.copytree(
                root, output / "repo", symlinks=True, ignore=shutil.ignore_patterns(".git")
            )
            _save(
                output / "task.json",
                {
                    "pair_id": pair.pair_id,
                    "family": pair.family,
                    "contract": pair.contract,
                    "task_statement": pair.statement,
                },
            )
            typer.echo(f"Replayed {pair_id} at {pair.commit} in {output}. No tests ran.")
    except ERRORS as exc:
        typer.echo(f"Replay failed: {exc}", err=True)
        raise typer.Exit(1) from exc


def verify(
    pair_id: PairID,
    data: Data = None,
    repo: Repo = None,
    use_pytest: Annotated[
        bool, typer.Option("--pytest", help="Use reviewed pytest selectors from the pair.")
    ] = False,
    target: Annotated[list[str] | None, typer.Option(help="Trusted target command.")] = None,
    regression: Annotated[
        list[str] | None, typer.Option(help="Trusted regression command.")
    ] = None,
    output: Annotated[Path | None, typer.Option("--output", "-o", help="Save report.json.")] = None,
    dry_run: Annotated[
        bool, typer.Option("--dry-run", help="Inspect local metadata only.")
    ] = False,
) -> None:
    """Run repeated checks for a trusted pair in a temporary copy."""
    _check_destination(output)
    try:
        with tempfile.TemporaryDirectory(prefix="c2t-verify-") as directory:
            temp = Path(directory)
            pair = read_pair(pair_id, data, temp, offline=dry_run)
            typer.echo(f"{pair.pair_id}  {pair.slug}@{pair.commit}")
            typer.echo(
                f"Published selectors: {len(pair.targets)} target, "
                f"{len(pair.regressions)} regression."
            )
            automatic = not (target or regression or use_pytest) and pair.example is not None
            plan = (
                None if automatic else local_plan(pair, target or [], regression or [], use_pytest)
            )
            if not repo and not pair.example:
                raise ValueError("Supply --repo with the published base commit.")
            if dry_run:
                typer.echo("Plan only. No checkout, installs, or checks.")
                return
            root = snapshot(pair, temp, repo)
            asyncio.run(check_round_trip(pair, root, leave_challenge=False))
            if plan is None:
                plan = example_plan(pair, temp)
            validator = LifecycleValidator(unset_environment=tuple(os.environ) if automatic else ())
            report = asyncio.run(
                validator.validate(
                    root,
                    plan,
                    task_patch=pair.patch,
                    restoration_patch=pair.patch,
                    task_reverse=pair.reverse,
                    restoration_reverse=not pair.reverse,
                )
            )
            typer.echo("State        Target      Regression   Runs")
            for state in (report.healthy, report.challenge, report.restored):
                cells = []
                for kind in [CheckKind.TARGET, CheckKind.REGRESSION]:
                    results = {
                        r.result_kind.value
                        for r in state.observations
                        if r.check_kind == kind and r.result_kind
                    }
                    cells.append("/".join(sorted(results)) or "not run")
                typer.echo(
                    f"{state.state.name.title():<12} {cells[0]:<12} {cells[1]:<12} "
                    f"{len({r.repeat_index for r in state.observations})}"
                )
            if output:
                output.mkdir(mode=0o700, parents=True, exist_ok=False)
                _save(
                    output / "report.json",
                    {
                        "pair_id": pair_id,
                        "version": __version__,
                        "repository": pair.slug,
                        "base_commit": pair.commit,
                        "python": platform.python_version(),
                        "requirements": pair.example.requirements
                        if automatic and pair.example
                        else [],
                        "archive_sha256": pair.example.archive_sha256
                        if not repo and pair.example
                        else None,
                        "challenge_patch_sha256": sha256_text(pair.patch),
                        "challenge_apply_mode": "reverse" if pair.reverse else "forward",
                        "checks": "pinned_example"
                        if automatic
                        else ("pytest" if use_pytest else "explicit"),
                        "lifecycle": report.model_dump(mode="json"),
                    },
                )
            if not report.passed:
                typer.echo("Verification failed: " + ", ".join(report.failure_categories), err=True)
                raise typer.Exit(2)
            typer.echo("Verified. All repeated checks matched and restoration was clean.")
    except ERRORS as exc:
        typer.echo(f"Verification could not run: {exc}", err=True)
        raise typer.Exit(1) from exc
