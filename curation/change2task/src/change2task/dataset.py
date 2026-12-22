#!/usr/bin/env python3
"""Download the complete public Change2Task v1 dataset using only Python's stdlib."""

from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import os
import re
import shutil
import sys
import tempfile
import time
import urllib.error
import urllib.request
from enum import StrEnum
from pathlib import Path

DEFAULT_REVISION = "e5ede6ea7cb0ea95472d45bd3c36dbae764971fd"
RAW_ROOT = "https://raw.githubusercontent.com/microsoft/SWE-bench-Live"
HF_REVISION = "3570e901c96330b96c1033ee6dd1d1d13d0537a7"
HF_ROOT = "https://huggingface.co/datasets/HarminChee/Change2Task/resolve"
LEGACY_ROOT = "https://raw.githubusercontent.com/microsoft/RepoLaunch"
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


class Source(StrEnum):
    GITHUB = "github"
    HUGGINGFACE = "huggingface"


def dataset_url(source: Source = Source.GITHUB, revision: str | None = None) -> str:
    if revision is not None and not re.fullmatch(r"[0-9a-fA-F]{40}", revision):
        raise DownloadError("--revision must be a full 40-character Git commit hash")
    if source == Source.HUGGINGFACE:
        return f"{HF_ROOT}/{revision or HF_REVISION}/datasets"
    if source != Source.GITHUB:
        raise DownloadError(f"Unknown dataset source: {source}")
    return f"{RAW_ROOT}/{revision or DEFAULT_REVISION}/curation/change2task/datasets"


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
    url = f"{base_url}/{filename}"
    for attempt in range(3):
        try:
            response = urllib.request.urlopen(url, timeout=60)
            break
        except urllib.error.HTTPError as exc:
            if attempt == 2 or exc.code not in {502, 503, 504}:
                raise DownloadError(f"Could not download {filename}: {exc}") from exc
            exc.close()
            delay = 2**attempt
            print(f"HTTP {exc.code} for {filename}. Retrying in {delay}s.", file=sys.stderr)
            time.sleep(delay)
        except (OSError, http.client.HTTPException) as exc:
            raise DownloadError(f"Could not download {filename}: {exc}") from exc
    try:
        with response, destination.open("xb") as stream:
            while chunk := response.read(1024 * 1024):
                stream.write(chunk)
                digest.update(chunk)
                size += len(chunk)
    except (OSError, http.client.HTTPException) as exc:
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


def _inventory(base_url: str, staging: Path, legacy_revision: str | None) -> tuple[str, int]:
    # Only an explicit, older Git SHA may refer to a pre-migration path.
    candidates = [base_url]
    if legacy_revision:
        candidates.extend(
            f"{LEGACY_ROOT}/{legacy_revision}/{path}" for path in ("datasets", "data/v1")
        )
    for url in candidates:
        try:
            _, size = fetch_file(url, CHECKSUM_FILE, staging / CHECKSUM_FILE)
            return url, size
        except DownloadError as exc:
            cause = exc.__cause__
            missing = isinstance(cause, urllib.error.HTTPError) and cause.code == 404
            if not missing or url == candidates[-1]:
                raise
    raise DownloadError("No dataset inventory available")


def download_dataset(
    output: Path, revision: str | None = None, *, source: Source = Source.GITHUB
) -> tuple[int, int, int]:
    """Verify one snapshot in staging, then install into a newly created directory."""
    base_url = dataset_url(source, revision)
    output = output.expanduser().absolute()
    if output.exists() or output.is_symlink():
        raise DownloadError(f"Output already exists; choose a new directory: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{output.name}.download-", dir=output.parent) as temp:
        staging = Path(temp)
        legacy = revision if source == Source.GITHUB and revision != DEFAULT_REVISION else None
        base_url, total_bytes = _inventory(base_url, staging, legacy)
        checksums = read_checksums((staging / CHECKSUM_FILE).read_bytes())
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
        "--source", type=Source, choices=list(Source),
        default=os.getenv("CHANGE2TASK_DATA_SOURCE", Source.GITHUB),
        help="download from the SWE-bench-Live snapshot or the Hugging Face mirror",
    )
    parser.add_argument(
        "--revision", metavar="COMMIT", help="override the selected source's pinned commit",
    )
    args = parser.parse_args(argv)
    try:
        count, size, pairs = download_dataset(args.output, args.revision, source=args.source)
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
    revision = args.revision or (
        HF_REVISION if args.source == Source.HUGGINGFACE else DEFAULT_REVISION
    )
    print(f"Verified SHA-256 checksums. Source commit: {revision}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
