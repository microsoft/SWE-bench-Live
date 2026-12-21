#!/usr/bin/env python3
"""Download the complete public Change2Task v1 dataset using only Python's stdlib."""

from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import re
import shutil
import sys
import tempfile
import urllib.error
import urllib.request
from pathlib import Path

DEFAULT_REVISION = "79f93cff90e59b603f4f89fe1882090cce1d1b93"
RAW_ROOT = "https://raw.githubusercontent.com/microsoft/RepoLaunch"
CHECKSUM_FILE = "CHECKSUMS.sha256"
REQUIRED_METADATA = {
    "AUDIT.md",
    "README.md",
    "THIRD_PARTY_NOTICES.md",
    "manifest.json",
    "repository_licenses.json",
    "schema.json",
    "sources.json",
}


class DownloadError(RuntimeError):
    """The dataset could not be downloaded and verified."""


def safe_relative_path(value: str) -> str:
    """Accept portable paths without traversal or URL-special characters."""
    if not re.fullmatch(r"[A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)*", value):
        raise DownloadError(f"Unsafe dataset path: {value!r}")
    if any(part in {".", ".."} for part in value.split("/")):
        raise DownloadError(f"Unsafe dataset path: {value!r}")
    return value


def read_checksums(payload: bytes) -> dict[str, str]:
    checksums: dict[str, str] = {}
    for number, line in enumerate(payload.decode("utf-8").splitlines(), start=1):
        match = re.fullmatch(r"([0-9a-f]{64})  (.+)", line)
        if match is None:
            raise DownloadError(f"Invalid checksum entry on line {number}")
        digest, filename = match.groups()
        filename = safe_relative_path(filename)
        if filename == CHECKSUM_FILE or filename in checksums:
            raise DownloadError(f"Duplicate or self-referential checksum: {filename}")
        checksums[filename] = digest
    missing = REQUIRED_METADATA - checksums.keys()
    if missing:
        raise DownloadError(f"Checksum inventory is missing: {', '.join(sorted(missing))}")
    # Reject file/directory collisions before writing anything from the inventory.
    for filename in checksums:
        if any(parent.as_posix() in checksums for parent in Path(filename).parents):
            raise DownloadError(f"Conflicting dataset paths: {filename}")
    return checksums


def fetch_file(base_url: str, filename: str, destination: Path) -> tuple[str, int]:
    digest = hashlib.sha256()
    size = 0
    destination.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {filename}...", file=sys.stderr, flush=True)
    try:
        with (
            urllib.request.urlopen(f"{base_url}/{filename}", timeout=60) as response,
            destination.open("xb") as stream,
        ):
            while chunk := response.read(1024 * 1024):
                stream.write(chunk)
                digest.update(chunk)
                size += len(chunk)
    except (urllib.error.URLError, OSError, http.client.HTTPException) as exc:
        raise DownloadError(f"Could not download {filename}: {exc}") from exc
    return digest.hexdigest(), size


def validate_manifest(root: Path, checksums: dict[str, str]) -> int:
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    if not isinstance(manifest, dict) or manifest.get("schema_version") != (
        "change2task.public-dataset-manifest.v1"
    ):
        raise DownloadError("Unsupported dataset manifest")
    files = manifest.get("files")
    total_pairs = manifest.get("total_pairs")
    if not isinstance(files, list) or not files or type(total_pairs) is not int:
        raise DownloadError("Manifest must declare dataset files and a task-pair count")
    seen: set[str] = set()
    record_count = 0
    for entry in files:
        if not isinstance(entry, dict) or not isinstance(entry.get("path"), str):
            raise DownloadError("Invalid file entry in manifest")
        filename = safe_relative_path(entry["path"])
        if filename in seen or filename not in checksums:
            raise DownloadError(f"Duplicate or unchecksummed manifest file: {filename}")
        seen.add(filename)
        if entry.get("sha256") != checksums[filename]:
            raise DownloadError(f"Manifest and checksum inventory disagree: {filename}")
        if (
            type(entry.get("bytes")) is not int
            or entry["bytes"] != (root / filename).stat().st_size
        ):
            raise DownloadError(f"Manifest byte count mismatch: {filename}")
        if type(entry.get("records")) is not int or entry["records"] < 0:
            raise DownloadError(f"Invalid manifest record count: {filename}")
        record_count += entry["records"]
    if total_pairs <= 0 or record_count != total_pairs:
        raise DownloadError("Manifest task-pair count does not match its file record counts")
    return total_pairs


def download_dataset(output: Path, revision: str = DEFAULT_REVISION) -> tuple[int, int, int]:
    """Verify all files in staging, then install into a newly created directory."""
    if not re.fullmatch(r"[0-9a-fA-F]{40}", revision):
        raise DownloadError("--revision must be a full 40-character Git commit hash")
    output = output.expanduser().absolute()
    if output.exists() or output.is_symlink():
        raise DownloadError(f"Output already exists; choose a new directory: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    base_url = f"{RAW_ROOT}/{revision}/datasets"
    with tempfile.TemporaryDirectory(prefix=f".{output.name}.download-", dir=output.parent) as temp:
        staging = Path(temp)
        inventory = staging / CHECKSUM_FILE
        try:
            _, total_bytes = fetch_file(base_url, CHECKSUM_FILE, inventory)
        except DownloadError as exc:
            # Only a missing inventory can indicate a commit before the directory move.
            cause = exc.__cause__
            if not isinstance(cause, urllib.error.HTTPError) or cause.code != 404:
                raise
            base_url = f"{RAW_ROOT}/{revision}/data/v1"
            _, total_bytes = fetch_file(base_url, CHECKSUM_FILE, inventory)
        checksums = read_checksums(inventory.read_bytes())
        for filename, expected in checksums.items():
            actual, size = fetch_file(base_url, filename, staging / filename)
            if actual != expected:
                raise DownloadError(f"SHA-256 checksum mismatch: {filename}")
            total_bytes += size
        total_pairs = validate_manifest(staging, checksums)
        # Exclusive creation also protects a destination created during the download.
        # Only verified files reach the output, and failed installation is removed.
        output.mkdir()
        installed = False
        try:
            for entry in staging.iterdir():
                entry.rename(output / entry.name)
            installed = True
        finally:
            if not installed:
                shutil.rmtree(output)
    return len(checksums) + 1, total_bytes, total_pairs


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Download and verify the complete Change2Task v1 dataset (Python stdlib only).",
    )
    parser.add_argument(
        "--output", type=Path, required=True,
        help="new destination directory; existing paths are never overwritten",
    )
    parser.add_argument(
        "--revision", default=DEFAULT_REVISION, metavar="COMMIT",
        help=f"full public Git commit hash (default: {DEFAULT_REVISION})",
    )
    args = parser.parse_args(argv)
    try:
        count, size, pairs = download_dataset(args.output, args.revision)
    except (DownloadError, OSError, ValueError) as exc:
        print(f"Download failed: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("Download cancelled.", file=sys.stderr)
        return 130
    print(
        f"Downloaded {count} files ({size / 1024 ** 2:.1f} MiB), "
        f"{pairs:,} task pairs, to {args.output.expanduser().absolute()}"
    )
    print(f"Verified SHA-256 checksums. Source commit: {args.revision}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
