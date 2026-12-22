"""Launch the existing construction cascade directly from Git history."""

from __future__ import annotations

import asyncio
import json
import shlex
import subprocess
import tempfile
from pathlib import Path
from typing import Annotated

import typer
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from change2task.cli.build_case_cmd import configured_builder
from change2task.workflow.history import case_from_commit, merged_pr
from change2task.workflow.models import ConstructionOutcome, TaskCase, TaskFamily

GitHubCLI = Annotated[
    bool, typer.Option("--github-cli", help="Look up PRs via gh api with a one-hour cache.")
]


class LaunchRequest(BaseModel):
    """One trusted JSONL line, also used by the single-change command."""

    model_config = ConfigDict(extra="forbid", strict=True)
    repo: Path = Path(".")
    revision: str | None = None
    pr: int | None = Field(default=None, ge=1)
    modern: str = "HEAD"
    fallback_modern: list[str] = Field(default_factory=list)
    family: TaskFamily = TaskFamily.BUG_FIX
    targets: list[str] = Field(default_factory=list)
    regressions: list[str] = Field(default_factory=list)
    expected_outputs: list[str] = Field(default_factory=list)
    paths: list[str] = Field(default_factory=list)
    evaluation_paths: list[str] = Field(default_factory=list)
    statement: str | None = None

    def prepare(self, *, github_cli: bool = False) -> list[TaskCase]:
        if self.revision is not None and not self.revision.strip():
            raise ValueError("Empty source revision.")
        source = self.revision or "HEAD"
        title = self.statement
        pr_id = None
        if self.pr is not None:
            if self.revision is not None:
                raise ValueError("Choose a source commit or --pr, not both.")
            source, pr_title, pr_id = merged_pr(self.repo, self.pr, github_cli=github_cli)
            title = title or pr_title
        cases = []
        errors = []
        seen = set()
        for ref in (self.modern, *self.fallback_modern):
            try:
                case = case_from_commit(
                    self.repo,
                    source,
                    modern=ref,
                    family=self.family,
                    targets=self.targets,
                    regressions=self.regressions,
                    expected_outputs=self.expected_outputs,
                    paths=self.paths,
                    evaluation_paths=self.evaluation_paths,
                    statement=title,
                )
            except ValidationError:
                raise
            except (ValueError, SyntaxError) as exc:
                if not self.fallback_modern:
                    raise
                errors.append(f"{ref}: {exc}")
                continue
            source = case.source_commit
            if case.modern_commit in seen:
                continue
            seen.add(case.modern_commit)
            if pr_id:
                case.metadata["github_pr"] = pr_id
                case.source_pr = pr_id
            cases.append(case)
        if not cases:
            raise ValueError("No eligible base. " + " | ".join(errors))
        for error in errors:
            typer.echo(f"Skipped base during planning: {error}", err=True)
        if self.fallback_modern:
            for case in cases:
                case.metadata["base_candidates"] = [c.modern_commit for c in cases]
                case.metadata["base_plan_errors"] = errors
        return cases


def _build(
    repo: Path, cases: list[TaskCase], output: Path, agent: bool
) -> tuple[TaskCase, ConstructionOutcome]:
    builder = configured_builder(repo, run_root=output, no_agent=not agent)
    for case in cases:
        (output / "case.json").write_text(case.model_dump_json(indent=2) + "\n", encoding="utf-8")
        outcome = asyncio.run(builder.build(case))
        if outcome.attempts or case is cases[-1]:
            # Freeze at the first healthy base, including when all construction routes fail.
            (output / "outcome.json").write_text(
                outcome.model_dump_json(indent=2) + "\n", encoding="utf-8"
            )
            return case, outcome
        typer.echo(f"Preflight rejected {case.modern_commit}: {outcome.terminal_failure}")
        (output / f"preflight-{case.modern_commit}.json").write_text(
            outcome.model_dump_json(indent=2) + "\n", encoding="utf-8"
        )
    raise ValueError("No modern revision was supplied.")


def launch(
    revision: Annotated[str | None, typer.Argument(help="Source commit (default HEAD).")] = None,
    pr: Annotated[int | None, typer.Option(min=1, help="Merged PR on GitHub origin.")] = None,
    github_cli: GitHubCLI = False,
    evaluation_path: Annotated[
        list[str] | None, typer.Option(help="Solver output path. Repeat for more.")
    ] = None,
    repo: Annotated[
        Path, typer.Option(file_okay=False, exists=True, help="Local Git root.")
    ] = Path("."),
    modern: Annotated[str, typer.Option(help="Healthy revision containing the change.")] = "HEAD",
    fallback_modern: Annotated[
        list[str] | None, typer.Option(help="Additional trusted Git refs in preflight order.")
    ] = None,
    family: Annotated[TaskFamily, typer.Option(help="Task family.")] = TaskFamily.BUG_FIX,
    target: Annotated[
        list[str] | None, typer.Option(help="Target command. Repeat for more.")
    ] = None,
    expected_output: Annotated[
        list[str] | None,
        typer.Option(help="Reviewed pytest output required by an inferred target, NODE=PATH."),
    ] = None,
    regression: Annotated[
        list[str] | None, typer.Option(help="Regression command. Repeat for more.")
    ] = None,
    path: Annotated[
        list[str] | None, typer.Option(help="Limit the source diff to these implementation files.")
    ] = None,
    statement: Annotated[
        str | None, typer.Option(help="Task description. Defaults to commit subject.")
    ] = None,
    agent: Annotated[
        bool, typer.Option("--agent", help="Allow configured L3 fallback after L1 and L2.")
    ] = False,
    dry_run: Annotated[
        bool,
        typer.Option("--dry-run", help="Inspect the plan without running checks or writing files."),
    ] = False,
    output: Annotated[
        Path | None,
        typer.Option(
            "--output", "-o", help="New output directory. Defaults to a fresh .change2task run."
        ),
    ] = None,
) -> None:
    """Build and verify a task from a trusted local Git change."""
    try:
        cases = LaunchRequest(
            repo=repo,
            revision=revision,
            pr=pr,
            modern=modern,
            fallback_modern=fallback_modern or [],
            family=family,
            targets=target or [],
            regressions=regression or [],
            expected_outputs=expected_output or [],
            paths=path or [],
            evaluation_paths=evaluation_path or [],
            statement=statement,
        ).prepare(github_cli=github_cli)
        for case in cases:
            if case.evaluation_allowed_paths:
                typer.echo(f"Solver paths  {', '.join(case.evaluation_allowed_paths)}")
            typer.echo(
                f"{case.family.value}  {case.source_commit[:12]} → {case.modern_commit[:12]}"
            )
            typer.echo(f"Implementation  {', '.join(case.allowed_paths)}")
            for check in [*case.target_checks, *case.regression_checks]:
                typer.echo(f"{check.kind.value.capitalize()}  {shlex.join(check.command)}")
                for node, path in check.expected_missing_outputs.items():
                    typer.echo(f"Expected output  {node} = {path}")
        if dry_run:
            typer.echo("Plan only. No checks or models ran.")
            return
        if output is None:
            parent = Path(".change2task")
            parent.mkdir(exist_ok=True)
            output = Path(tempfile.mkdtemp(prefix=cases[0].case_id + "-", dir=parent))
        else:
            output.mkdir(mode=0o700, parents=True, exist_ok=False)
        typer.echo(f"Run  {output}")
        case, outcome = _build(repo, cases, output, agent)
        if len(cases) > 1:
            typer.echo(f"Selected base  {case.modern_commit}")
    except ValidationError as exc:
        typer.echo(exc.errors(include_input=False, include_url=False)[0]["msg"], err=True)
        raise typer.Exit(1) from exc
    except (OSError, RuntimeError, ValueError, SyntaxError, subprocess.TimeoutExpired) as exc:
        typer.echo(f"Launch failed: {exc}", err=True)
        raise typer.Exit(1) from exc
    for attempt in outcome.attempts:
        why = f" ({attempt.failure_category.value})" if attempt.failure_category else ""
        typer.echo(f"{attempt.level.value}  {attempt.status.value}{why}")
    if not outcome.accepted:
        if not outcome.attempts:
            typer.echo(f"Base preflight failed: {outcome.terminal_failure}", err=True)
        typer.echo(f"No verified task. Inspect {output / 'outcome.json'} for details.", err=True)
        raise typer.Exit(2)
    typer.echo(f"Verified task and restoration patches saved in {output / 'outcome.json'}")


def _batch_item(
    line: str, base: Path, output: Path | None, agent: bool, github_cli: bool
) -> dict:
    request = LaunchRequest.model_validate_json(line)
    request.repo = (base / request.repo).resolve()
    cases = request.prepare(github_cli=github_cli)
    case = cases[0]
    if output is not None:
        output.mkdir(mode=0o700)
        case, outcome = _build(request.repo, cases, output, agent)
    row = {
        "case_id": case.case_id,
        "source": case.source_commit,
        "modern": case.modern_commit,
        "target_count": len(case.target_checks),
        "regression_count": len(case.regression_checks),
    }
    if output is None:
        return {**row, "status": "planned", "bases": [c.modern_commit for c in cases]}
    return {
        **row,
        "status": "accepted" if outcome.accepted else "rejected",
        "level": outcome.first_successful_level,
        "attempts": len(outcome.attempts),
        "reason": None
        if outcome.accepted
        else next(
            (a.failure_category for a in reversed(outcome.attempts) if a.failure_category),
            outcome.terminal_failure,
        ),
        "output": output.name,
    }


def batch(
    manifest: Annotated[Path, typer.Option(exists=True, dir_okay=False, help="Trusted JSONL.")],
    output: Annotated[
        Path | None, typer.Option("--output", "-o", help="New run directory.")
    ] = None,
    dry_run: Annotated[
        bool, typer.Option("--dry-run", help="Validate plans without writing.")
    ] = False,
    agent: Annotated[bool, typer.Option("--agent", help="Allow L3 for every row.")] = False,
    github_cli: GitHubCLI = False,
) -> None:
    """Build changes sequentially. Relative repo paths are relative to the manifest."""
    counts = {"planned": 0, "accepted": 0, "rejected": 0, "error": 0}
    try:
        with manifest.open(encoding="utf-8") as stream:
            for number, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                if not dry_run and not any(counts.values()):
                    if output is None:
                        Path(".change2task").mkdir(exist_ok=True)
                        output = Path(tempfile.mkdtemp(prefix="batch-", dir=".change2task"))
                    else:
                        output.mkdir(mode=0o700, parents=True, exist_ok=False)
                    typer.echo(f"Batch  {output}")
                folder = None if dry_run or output is None else output / f"{number:06}"
                try:
                    result = _batch_item(line, manifest.parent, folder, agent, github_cli)
                except ValidationError as exc:
                    problem = exc.errors(include_input=False, include_url=False)[0]
                    result = {"status": "error", "reason": f"{problem['loc']} {problem['msg']}"}
                except (
                    OSError,
                    ValueError,
                    RuntimeError,
                    SyntaxError,
                    subprocess.SubprocessError,
                ) as exc:
                    result = {"status": "error", "reason": str(exc)}
                result["line"] = number
                counts[result["status"]] += 1
                typer.echo(json.dumps(result))
                if folder is not None:
                    with (folder.parent / "results.jsonl").open("a", encoding="utf-8") as report:
                        report.write(json.dumps(result) + "\n")
        if not any(counts.values()):
            raise ValueError("The manifest contains no tasks.")
        typer.echo(json.dumps(counts))
        if output is not None and not dry_run:
            (output / "summary.json").write_text(
                json.dumps(counts, indent=2) + "\n", encoding="utf-8"
            )
    except (OSError, ValueError) as exc:
        typer.echo(f"Batch failed: {exc}", err=True)
        raise typer.Exit(1) from exc
    if counts["error"] or counts["rejected"]:
        raise typer.Exit(2)
