"""Validate a normalized Change2Task input without executing it."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated

import typer
from pydantic import ValidationError
from rich.console import Console

from change2task.workflow.models import TaskCase

console = Console()


def read_case(path: Path) -> TaskCase:
    """Read one construction input without echoing patches or check environments."""
    try:
        content = path.read_bytes()
        return TaskCase.model_validate_json(content)
    except OSError as exc:
        raise typer.BadParameter(str(exc), param_hint="CASE_FILE") from exc
    except ValidationError as exc:
        if b'"change2task.public-task-pair.v1"' in content:
            message = (
                "This file contains released task pairs. Use 'change2task inspect-data' "
                "to read them. Construction requires a TaskCase JSON file."
            )
        else:
            errors = exc.errors(include_input=False, include_url=False)
            message = "\n".join(
                f"{'.'.join(map(str, error['loc'])) or 'TaskCase'}: {error['msg']}"
                for error in errors[:5]
            )
            if len(errors) > 5:
                message += f"\n... and {len(errors) - 5} more errors."
        raise typer.BadParameter(message, param_hint="CASE_FILE") from exc


def validate_case(
    case_file: Annotated[
        Path,
        typer.Argument(
            exists=True,
            dir_okay=False,
            readable=True,
            help="Normalized Change2Task TaskCase JSON.",
        ),
    ],
) -> None:
    """Validate a TaskCase and print a short, non-executing summary."""

    case = read_case(case_file)
    console.print_json(
        json.dumps(
            {
                "valid": True,
                "case_id": case.case_id,
                "family": case.family.value,
                "repository": case.repository,
                "modern_commit": case.modern_commit,
                "target_checks": len(case.target_checks),
                "regression_checks": len(case.regression_checks),
            }
        )
    )
