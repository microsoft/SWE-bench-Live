"""Offline tests for the standalone, dependency-free dataset download."""

from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import shutil
import subprocess
import sys
import urllib.error
from pathlib import Path

import pytest

SCRIPT = Path(__file__).parents[1] / "src/change2task/dataset.py"
SPEC = importlib.util.spec_from_file_location("download_dataset", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
downloader = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(downloader)


def update_checksums(files: dict[str, bytes]) -> None:
    files["CHECKSUMS.sha256"] = "".join(
        f"{hashlib.sha256(payload).hexdigest()}  {filename}\n"
        for filename, payload in sorted(files.items())
        if filename != "CHECKSUMS.sha256"
    ).encode()


@pytest.fixture
def dataset_files() -> dict[str, bytes]:
    filename = "task_pairs/bug_fix.jsonl"
    payload = b'{"pair_id": "example"}\n'
    files = {name: b"Public dataset metadata\n" for name in downloader.REQUIRED_METADATA}
    files[filename] = payload
    files["manifest.json"] = json.dumps({
        "schema_version": "change2task.public-dataset-manifest.v1",
        "total_pairs": 1,
        "files": [{
            "path": filename,
            "bytes": len(payload),
            "sha256": hashlib.sha256(payload).hexdigest(),
            "records": 1,
        }],
    }).encode()
    update_checksums(files)
    return files


def mock_downloads(
    monkeypatch: pytest.MonkeyPatch,
    files: dict[str, bytes],
    revision: str = downloader.DEFAULT_REVISION,
) -> list[str]:
    requested: list[str] = []
    prefix = f"{downloader.RAW_ROOT}/{revision}/curation/change2task/datasets/"

    def urlopen(url: str, timeout: int) -> io.BytesIO:
        assert url.startswith(prefix)
        assert timeout > 0
        filename = url.removeprefix(prefix)
        requested.append(filename)
        if filename not in files:
            raise urllib.error.HTTPError(url, 404, "Not Found", None, None)
        return io.BytesIO(files[filename])

    monkeypatch.setattr(downloader.urllib.request, "urlopen", urlopen)
    return requested


def test_downloads_complete_verified_dataset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, dataset_files: dict[str, bytes],
    capsys: pytest.CaptureFixture[str],
) -> None:
    requested = mock_downloads(monkeypatch, dataset_files)
    output = tmp_path / "new-parent" / "dataset"

    assert downloader.main(["--output", str(output)]) == 0

    assert set(requested) == set(dataset_files)
    assert len(requested) == len(dataset_files)
    assert {p.relative_to(output).as_posix() for p in output.rglob("*") if p.is_file()} == (
        set(dataset_files)
    )
    for filename, payload in dataset_files.items():
        assert (output / filename).read_bytes() == payload
    assert list(output.parent.iterdir()) == [output]
    message = capsys.readouterr()
    assert "Downloaded 9 files" in message.out
    assert "MiB" in message.out and "1 task pairs" in message.out
    assert downloader.DEFAULT_REVISION in message.out
    assert message.err.count("Downloading ") == len(dataset_files)
    assert "Downloading task_pairs/bug_fix.jsonl..." in message.err


def test_checksum_mismatch_leaves_no_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, dataset_files: dict[str, bytes],
    capsys: pytest.CaptureFixture[str],
) -> None:
    dataset_files["task_pairs/bug_fix.jsonl"] += b"corrupted"
    mock_downloads(monkeypatch, dataset_files)

    assert downloader.main(["--output", str(tmp_path / "dataset")]) == 1

    assert "SHA-256 checksum mismatch: task_pairs/bug_fix.jsonl" in capsys.readouterr().err
    assert not list(tmp_path.iterdir())


def test_network_failure_leaves_no_partial_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, dataset_files: dict[str, bytes],
    capsys: pytest.CaptureFixture[str],
) -> None:
    del dataset_files["schema.json"]
    mock_downloads(monkeypatch, dataset_files)

    assert downloader.main(["--output", str(tmp_path / "dataset")]) == 1

    assert "Could not download schema.json: HTTP Error 404" in capsys.readouterr().err
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("filename", [
    "../outside", "/tmp/outside", "nested/../../outside", "nested//file",
    "nested/./file", r"..\outside", "file?query", "%2e%2e/outside",
])
def test_rejects_unsafe_checksum_paths_before_downloading_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, dataset_files: dict[str, bytes],
    filename: str,
) -> None:
    dataset_files["CHECKSUMS.sha256"] += f"{'0' * 64}  {filename}\n".encode()
    requested = mock_downloads(monkeypatch, dataset_files)

    with pytest.raises(downloader.DownloadError, match="Unsafe dataset path"):
        downloader.download_dataset(tmp_path / "dataset")

    assert requested == ["CHECKSUMS.sha256"]
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("problem", ["duplicate", "missing", "conflict", "malformed"])
def test_rejects_incomplete_or_invalid_inventory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, dataset_files: dict[str, bytes],
    problem: str,
) -> None:
    if problem == "duplicate":
        dataset_files["CHECKSUMS.sha256"] += f"{'0' * 64}  README.md\n".encode()
    elif problem == "missing":
        del dataset_files["THIRD_PARTY_NOTICES.md"]
        update_checksums(dataset_files)
    elif problem == "conflict":
        dataset_files["CHECKSUMS.sha256"] += f"{'0' * 64}  README.md/child\n".encode()
    else:
        dataset_files["CHECKSUMS.sha256"] += b"invalid checksum\n"
    requested = mock_downloads(monkeypatch, dataset_files)

    with pytest.raises(downloader.DownloadError):
        downloader.download_dataset(tmp_path / "dataset")

    assert requested == ["CHECKSUMS.sha256"]
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("problem", ["size", "hash", "missing_file", "count"])
def test_rejects_manifest_disagreement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, dataset_files: dict[str, bytes],
    problem: str,
) -> None:
    manifest = json.loads(dataset_files["manifest.json"])
    if problem == "size":
        manifest["files"][0]["bytes"] += 1
    elif problem == "hash":
        manifest["files"][0]["sha256"] = "0" * 64
    elif problem == "missing_file":
        manifest["files"][0]["path"] = "task_pairs/missing.jsonl"
    else:
        manifest["total_pairs"] += 1
    dataset_files["manifest.json"] = json.dumps(manifest).encode()
    update_checksums(dataset_files)
    mock_downloads(monkeypatch, dataset_files)

    with pytest.raises(downloader.DownloadError):
        downloader.download_dataset(tmp_path / "dataset")

    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("kind", ["file", "empty_directory", "directory", "symlink"])
def test_refuses_existing_output_without_changing_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, dataset_files: dict[str, bytes], kind: str,
) -> None:
    output = tmp_path / "dataset"
    if kind == "file":
        output.write_text("keep")
    elif kind == "symlink":
        output.symlink_to(tmp_path / "missing")
    else:
        output.mkdir()
        if kind == "directory":
            (output / "user-file").write_text("keep")
    requested = mock_downloads(monkeypatch, dataset_files)

    with pytest.raises(downloader.DownloadError, match="Output already exists"):
        downloader.download_dataset(output)

    assert requested == []
    if kind == "file":
        assert output.read_text() == "keep"
    elif kind == "symlink":
        assert output.is_symlink() and not output.exists()
    elif kind == "directory":
        assert (output / "user-file").read_text() == "keep"
        assert len(list(output.iterdir())) == 1
    else:
        assert output.is_dir() and not list(output.iterdir())


def test_preserves_destination_created_during_download(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, dataset_files: dict[str, bytes],
) -> None:
    output = tmp_path / "dataset"
    mock_downloads(monkeypatch, dataset_files)
    original_fetch = downloader.fetch_file

    def fetch(*args: object) -> tuple[str, int]:
        if not output.exists():
            output.mkdir()
            (output / "user-file").write_text("keep")
        return original_fetch(*args)

    monkeypatch.setattr(downloader, "fetch_file", fetch)

    with pytest.raises(FileExistsError):
        downloader.download_dataset(output)

    assert (output / "user-file").read_text() == "keep"
    assert list(tmp_path.iterdir()) == [output]


def test_installation_failure_removes_only_new_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, dataset_files: dict[str, bytes],
) -> None:
    mock_downloads(monkeypatch, dataset_files)
    original_rename = Path.rename
    rename_calls = 0

    def rename(source: Path, destination: Path) -> Path:
        nonlocal rename_calls
        rename_calls += 1
        if rename_calls == 2:
            raise OSError("simulated installation failure")
        return original_rename(source, destination)

    monkeypatch.setattr(Path, "rename", rename)

    with pytest.raises(OSError, match="simulated installation failure"):
        downloader.download_dataset(tmp_path / "dataset")

    assert not list(tmp_path.iterdir())


def test_explicit_revision_is_used_for_every_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, dataset_files: dict[str, bytes],
) -> None:
    revision = "a" * 40
    requested = mock_downloads(monkeypatch, dataset_files, revision)

    assert downloader.main(["--output", str(tmp_path / "dataset"), "--revision", revision]) == 0
    assert set(requested) == set(dataset_files)


def test_invalid_revision_does_not_download(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, dataset_files: dict[str, bytes],
) -> None:
    requested = mock_downloads(monkeypatch, dataset_files)

    with pytest.raises(downloader.DownloadError, match="full 40-character Git commit hash"):
        downloader.download_dataset(tmp_path / "dataset", "main")

    assert requested == []
    assert not list(tmp_path.iterdir())


def test_legacy_layout_uses_the_same_pinned_commit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, dataset_files: dict[str, bytes],
) -> None:
    revision = "929bf00a38af4936f537fe4934b15351ae608da0"
    root = f"{downloader.LEGACY_ROOT}/{revision}"
    primary = f"{downloader.RAW_ROOT}/{revision}/curation/change2task/datasets/CHECKSUMS.sha256"
    requests = []

    def urlopen(url: str, timeout: int) -> io.BytesIO:
        requests.append(url)
        if url in (primary, f"{root}/datasets/CHECKSUMS.sha256"):
            raise urllib.error.HTTPError(url, 404, "Not Found", None, None)
        assert url.startswith(f"{root}/data/v1/")
        return io.BytesIO(dataset_files[url.removeprefix(f"{root}/data/v1/")])

    monkeypatch.setattr(downloader.urllib.request, "urlopen", urlopen)
    output = tmp_path / "legacy"
    count, _, pairs = downloader.download_dataset(output, revision)
    assert (count, pairs) == (len(dataset_files), 1)
    assert requests[:3] == [
        primary,
        f"{root}/datasets/CHECKSUMS.sha256",
        f"{root}/data/v1/CHECKSUMS.sha256",
    ]
    assert len(requests) == len(dataset_files) + 2


def test_no_fallback_on_inventory_server_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    requests = []

    def unavailable(url: str, timeout: int) -> io.BytesIO:
        requests.append(url)
        raise urllib.error.HTTPError(url, 503, "Unavailable", None, None)

    monkeypatch.setattr(downloader.time, "sleep", lambda _: None)
    monkeypatch.setattr(downloader.urllib.request, "urlopen", unavailable)
    with pytest.raises(downloader.DownloadError, match="503"):
        downloader.download_dataset(tmp_path / "dataset")
    assert requests == [f"{downloader.dataset_url()}/CHECKSUMS.sha256"] * 3
    assert not list(tmp_path.iterdir())


def test_help_runs_without_checkout_or_installed_packages(tmp_path: Path) -> None:
    standalone = tmp_path / "download_dataset.py"
    shutil.copyfile(SCRIPT, standalone)

    result = subprocess.run(
        [sys.executable, "-I", "-S", str(standalone), "--help"],
        cwd=tmp_path, capture_output=True, text=True, check=False,
    )

    assert result.returncode == 0, result.stderr
    assert "--output" in result.stdout
    assert "--revision" in result.stdout
    assert "never overwritten" in " ".join(result.stdout.split())


def test_huggingface_snapshot_retries_same_file(tmp_path, monkeypatch, dataset_files):
    root = f"{downloader.HF_ROOT}/{downloader.HF_REVISION}/datasets/"
    attempts = []

    def urlopen(url, timeout):
        assert url.startswith(root)
        attempts.append(url)
        if len(attempts) == 1:
            raise urllib.error.HTTPError(url, 502, "Bad Gateway", None, None)
        return io.BytesIO(dataset_files[url.removeprefix(root)])

    monkeypatch.setattr(downloader.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(downloader.time, "sleep", lambda _: None)
    out = tmp_path / "hf"
    assert downloader.main(["--source", "huggingface", "--output", str(out)]) == 0
    assert attempts[:2] == [root + "CHECKSUMS.sha256"] * 2
    assert (out / "manifest.json").read_bytes() == dataset_files["manifest.json"]


def test_default_snapshot_never_falls_back_to_old_repository(tmp_path, monkeypatch):
    requested = mock_downloads(monkeypatch, {})
    with pytest.raises(downloader.DownloadError, match="404"):
        downloader.download_dataset(tmp_path / "missing")
    assert requested == ["CHECKSUMS.sha256"]
    assert not list(tmp_path.iterdir())
