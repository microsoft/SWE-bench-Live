"""Expose the same standalone downloader to packaged installations."""

from pathlib import Path
from typing import Annotated

import typer

from change2task.dataset import Source, download_dataset


def download_data(
    output: Annotated[Path, typer.Argument(help="New dataset directory.")] = Path(
        "change2task-data"
    ),
    revision: Annotated[
        str | None, typer.Option(help="Override the selected source's pinned commit.")
    ] = None,
    source: Annotated[
        Source, typer.Option(envvar="CHANGE2TASK_DATA_SOURCE", help="Dataset host.")
    ] = Source.GITHUB,
) -> None:
    """Download and verify the public task pairs, schema and license notices."""
    try:
        files, _, pairs = download_dataset(output, revision, source=source)
    except (OSError, ValueError, RuntimeError) as exc:
        typer.echo(f"Download failed: {exc}", err=True)
        raise typer.Exit(1) from exc
    typer.echo(f"Verified {pairs} pairs in {files} files at {output.expanduser()}")
