"""Browse public v1 task pairs without running repository code."""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Iterator
from pathlib import Path
from typing import Annotated

import typer

from change2task.workflow.models import TaskFamily


def _rows(path: Path) -> Iterator[dict[str, str]]:
    with path.open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                if row["schema_version"] != "change2task.public-task-pair.v1":
                    raise ValueError("expected a public v1 task pair")
                modern = row["change2task_task"]
                availability = modern["artifact_availability"]
                if availability not in ("embedded", "reference_only_license_restriction"):
                    raise ValueError("unknown artifact availability")
                item = {
                    "pair_id": row["pair_id"],
                    "family": TaskFamily(row["family"]).value,
                    "repository": row["repository"]["slug"],
                    "artifacts": "embedded" if availability == "embedded" else "reference-only",
                    "historical_commit": row["historical_task"]["base_commit"],
                    "modern_commit": modern["base_commit"],
                }
                if not all(isinstance(value, str) and value for value in item.values()):
                    raise ValueError("expected nonempty identifiers and commits")
                yield item
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"{path}:{number}: invalid task pair ({exc})") from exc


def inspect_data(
    path: Annotated[
        Path | None, typer.Argument(help="Dataset root or one task family JSONL file.")
    ] = None,
    family: Annotated[TaskFamily | None, typer.Option(help="Filter by task family.")] = None,
    repo: Annotated[str | None, typer.Option(help="Filter by owner/repository.")] = None,
    embedded_only: Annotated[
        bool, typer.Option(help="Only pairs with embedded artifacts.")
    ] = False,
    limit: Annotated[int, typer.Option(min=0, help="Maximum examples to print.")] = 3,
    as_json: Annotated[
        bool, typer.Option("--json", help="Print machine-readable metadata.")
    ] = False,
) -> None:
    """Count and preview public task pairs without executing checks."""
    if path is None:
        for root in (Path("change2task-data"), Path("datasets"), Path("data/v1")):
            if (root / "task_pairs").is_dir():
                path = root
                break
        else:
            raise typer.BadParameter("Supply a dataset path or run 'change2task download-data'.")
    paths = [path]
    if path.is_dir():
        families = [family] if family else list(TaskFamily)
        paths = [path / "task_pairs" / f"{name}.jsonl" for name in families]
    counts: Counter[str] = Counter()
    examples = []
    try:
        for file in paths:
            for item in _rows(file):
                if family and item["family"] != family:
                    continue
                if repo and item["repository"].casefold() != repo.casefold():
                    continue
                if embedded_only and item["artifacts"] != "embedded":
                    continue
                counts[item["artifacts"]] += 1
                if len(examples) < limit:
                    examples.append(item)
    except (OSError, ValueError) as exc:
        raise typer.BadParameter(str(exc), param_hint="PATH") from exc

    summary = {
        "pairs": counts.total(),
        "embedded": counts["embedded"],
        "reference_only": counts["reference-only"],
        "examples": examples,
    }
    if as_json:
        typer.echo(json.dumps(summary, indent=2))
        return
    noun = "pair" if counts.total() == 1 else "pairs"
    typer.echo(
        f"{counts.total()} {noun}  |  {counts['embedded']} embedded  |  "
        f"{counts['reference-only']} reference-only"
    )
    for example in examples:
        typer.echo(f"\n{example['pair_id']}  ({example['artifacts']})")
        typer.echo(
            f"  {example['repository']}  {example['historical_commit'][:10]} -> "
            f"{example['modern_commit'][:10]}"
        )
