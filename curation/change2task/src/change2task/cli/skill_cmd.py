"""Install the bundled Change2Task instructions for a chosen coding assistant."""

from __future__ import annotations

from enum import StrEnum
from pathlib import Path
from typing import Annotated

import typer


class Client(StrEnum):
    CODEX = "codex"
    CLAUDE = "claude"
    CURSOR = "cursor"


def _source() -> Path:
    package = Path(__file__).resolve().parents[1]
    bundled = package / "skill"
    if bundled.is_dir():
        return bundled
    # Editable installs use the same source files that Hatch puts in the wheel.
    return package.parents[1] / ".cursor/skills/change2task"


def install_skill(
    client: Annotated[Client, typer.Argument(help="Assistant that will use this skill.")],
    project: Annotated[
        Path | None,
        typer.Option(
            exists=True,
            file_okay=False,
            help="Install in this project instead of your home directory.",
        ),
    ] = None,
    destination: Annotated[Path | None, typer.Option(help="Exact installation directory.")] = None,
    force: Annotated[bool, typer.Option(help="Replace existing Change2Task instructions.")] = False,
) -> None:
    """Install the packaged skill for Codex, Claude Code or Cursor without a download."""
    folder = {Client.CODEX: ".agents", Client.CLAUDE: ".claude", Client.CURSOR: ".cursor"}[client]
    if project and destination:
        raise typer.BadParameter("Choose --project or --destination.")
    destination = destination or (project or Path.home()) / folder / "skills" / "change2task"
    try:
        files = {
            destination / name: (_source() / name).read_bytes()
            for name in ("SKILL.md", "reference.md")
        }
        if destination.is_symlink() or any(path.is_symlink() for path in files):
            raise ValueError("Refusing to replace a linked skill.")
        for path, content in files.items():
            if path.exists() and not force and path.read_bytes() != content:
                raise ValueError(f"Local changes in {path}. Use --force to replace them.")
        destination.mkdir(parents=True, exist_ok=True)
        for path, content in files.items():
            if not path.exists():
                with path.open("xb") as stream:
                    stream.write(content)
            elif path.read_bytes() != content and force:
                path.write_bytes(content)
    except (OSError, ValueError) as exc:
        typer.echo(f"Skill installation failed: {exc}", err=True)
        raise typer.Exit(1) from exc
    typer.echo(f"Installed {client.value} skill at {destination}")
