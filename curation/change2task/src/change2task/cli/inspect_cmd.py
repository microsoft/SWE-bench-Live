"""Browse public v1 task pairs without running repository code."""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Annotated

import typer

from change2task.workflow.adapters import get_adapter
from change2task.workflow.models import TaskFamily


def _rows(path: Path) -> Iterator[tuple[dict[str, str], dict]]:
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
                yield item, row
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"{path}:{number}: invalid task pair ({exc})") from exc


class _Inventory:
    """Count release artifacts without inferring build events or executing a task."""

    def __init__(self) -> None:
        self.revisions: set[tuple[str, str]] = set()
        self.counts: Counter[str] = Counter()

    def add(self, item: dict[str, str], row: dict) -> None:
        self.revisions.add((item["repository"], item["modern_commit"]))
        self.counts[item["artifacts"]] += 1
        if row["historical_task"].get("solution_patch"):
            self.counts["source_patches"] += 1
        if item["artifacts"] == "embedded":
            task = row["change2task_task"]
            if not task["target_tests"] or not task["regression_tests"]:
                self.counts["missing_selector_group"] += 1

    def summary(self) -> dict[str, int]:
        return {
            "repository_slugs": len({slug for slug, _ in self.revisions}),
            "modern_revisions": len(self.revisions),
            "embedded": self.counts["embedded"],
            "reference_only": self.counts["reference-only"],
            "historical_solution_patches": self.counts["source_patches"],
            "embedded_missing_selector_group": self.counts["missing_selector_group"],
        }


def _review_flags(row: dict) -> dict:
    """Apply the same declared path policy and selector checks as replay."""
    task = row["change2task_task"]
    if task["artifact_availability"] != "embedded":
        return {}
    flags = {}
    targets, controls = task["target_tests"], task["regression_tests"]
    if len(set(targets)) != len(targets) or len(set(controls)) != len(controls):
        flags["repeated_selector"] = True
    if set(targets).intersection(controls):
        flags["overlapping_selector"] = True
    paths = sorted({path.rstrip("\t") for path in task["changed_paths"]})
    policy = SimpleNamespace(allowed_paths=paths, evaluation_allowed_paths=None)
    scope = get_adapter(row["family"]).scope_report(policy, paths)
    if not scope.passed:
        flags["scope"] = scope.model_dump(exclude={"passed", "changed_files"})
    return flags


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
    audit: Annotated[
        bool, typer.Option("--audit", help="Include revision counts and replay flags in JSON.")
    ] = False,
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
    overall = _Inventory()
    families_seen: dict[str, _Inventory] = {}
    review = {}
    examples = []
    try:
        for file in paths:
            for item, row in _rows(file):
                if family and item["family"] != family:
                    continue
                if repo and item["repository"].casefold() != repo.casefold():
                    continue
                if embedded_only and item["artifacts"] != "embedded":
                    continue
                counts[item["artifacts"]] += 1
                if audit:
                    overall.add(item, row)
                    if item["family"] not in families_seen:
                        families_seen[item["family"]] = _Inventory()
                    families_seen[item["family"]].add(item, row)
                    if flags := _review_flags(row):
                        review[item["pair_id"]] = flags
                if len(examples) < limit:
                    examples.append(item)
    except (OSError, KeyError, TypeError, ValueError) as exc:
        raise typer.BadParameter(str(exc), param_hint="PATH") from exc

    summary = {
        "pairs": counts.total(),
        "embedded": counts["embedded"],
        "reference_only": counts["reference-only"],
        "examples": examples,
    }
    if audit:
        summary["audit"] = {
            "overall": overall.summary(),
            "families": {key: value.summary() for key, value in families_seen.items()},
            "review": review,
        }
    if as_json or audit:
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
