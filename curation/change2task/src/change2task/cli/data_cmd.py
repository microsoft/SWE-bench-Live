"""Expose the same standalone downloader to packaged installations."""

from pathlib import Path
from typing import Annotated

import typer

from change2task.dataset import DEFAULT_REVISION, download_dataset


def download_data(
    output: Annotated[Path, typer.Argument(help="New dataset directory.")] = Path(
        "change2task-data"
    ),
    revision: Annotated[
        str, typer.Option(help="Full Git commit for a published snapshot.")
    ] = DEFAULT_REVISION,
) -> None:
    """Download and verify the public task pairs, schema and license notices."""
    try:
        files, _, pairs = download_dataset(output, revision)
    except (OSError, ValueError, RuntimeError) as exc:
        typer.echo(f"Download failed: {exc}", err=True)
        raise typer.Exit(1) from exc
    typer.echo(f"Verified {pairs} pairs in {files} files at {output.expanduser()}")
