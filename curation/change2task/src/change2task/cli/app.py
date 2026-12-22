"""Change2Task command-line application."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path
from typing import Annotated

import typer
from pydantic import ValidationError

from change2task import __version__
from change2task.cli.build_case_cmd import build_case
from change2task.cli.data_cmd import download_data
from change2task.cli.demo_cmd import demo
from change2task.cli.inspect_cmd import inspect_data
from change2task.cli.launch_cmd import batch, launch
from change2task.cli.replay_cmd import replay, verify
from change2task.cli.schema_cmd import case_schema
from change2task.cli.skill_cmd import install_skill
from change2task.cli.validate_cmd import validate_case
from change2task.core.config import get_settings
from change2task.workflow.history import check_git_environment

app = typer.Typer(
    name="change2task",
    help="Build executable coding-agent tasks from historical repository changes.",
    add_completion=False,
    rich_markup_mode="rich",
    no_args_is_help=True,
)


@app.callback(invoke_without_command=True)
def main(version: Annotated[bool, typer.Option("--version", is_eager=True)] = False) -> None:
    if version:
        typer.echo(f"change2task {__version__}")
        raise typer.Exit()


@app.command()
def doctor(
    repo: Annotated[Path | None, typer.Option(file_okay=False, exists=True)] = None,
    agent: Annotated[
        bool, typer.Option("--agent", help="Require the configured L3 executable.")
    ] = False,
) -> None:
    """Check local tools and optional Git history without running repository code."""
    typer.echo(f"Change2Task {__version__}  Python {sys.version.split()[0]}")
    try:
        check_git_environment()
        settings = get_settings()
        git = subprocess.check_output(["git", "--version"], text=True, timeout=10).strip()
        typer.echo(git)
        for tool in ("uv", "gh", "pytest", settings.l3_executable):
            typer.echo(f"{tool}  {shutil.which(tool) or 'not on PATH (optional)'}")
        if agent and (not settings.l3_max_attempts or not shutil.which(settings.l3_executable)):
            raise ValueError("L3 is disabled or its executable is unavailable.")
        if repo:
            if not (repo / ".git").exists():
                raise ValueError("Expected a Git checkout root.")
            for arg in ("--is-shallow-repository", "HEAD"):
                value = subprocess.check_output(
                    ["git", "rev-parse", arg], cwd=repo, text=True, timeout=10
                ).strip()
                typer.echo(f"{arg}  {value}")
    except ValidationError as exc:
        problem = exc.errors(include_input=False, include_url=False)[0]
        typer.echo(f"Invalid setting {problem['loc']}: {problem['msg']}", err=True)
        raise typer.Exit(1) from exc
    except (ValueError, OSError, subprocess.SubprocessError) as exc:
        typer.echo(f"Preflight failed: {exc}", err=True)
        raise typer.Exit(1) from exc


app.command(name="launch")(launch)
app.command(name="batch")(batch)
app.command(name="replay")(replay)
app.command(name="verify")(verify)
app.command(name="demo")(demo)
app.command(name="download-data")(download_data)
app.command(name="inspect-data")(inspect_data)
app.command(name="install-skill")(install_skill)
app.command(name="case-schema")(case_schema)
app.command(name="validate-case")(validate_case)
app.command(name="build-case")(build_case)
