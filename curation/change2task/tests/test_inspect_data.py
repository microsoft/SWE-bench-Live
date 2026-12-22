"""Read-only public data access via the installed CLI."""

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from change2task.cli.app import app

runner = CliRunner()
DATA = Path(__file__).parents[1] / "datasets"


def test_release_summary_is_independent_of_preview_limit() -> None:
    result = runner.invoke(app, ["inspect-data", str(DATA), "--limit", "0", "--json"])
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout) == {
        "pairs": 900,
        "embedded": 860,
        "reference_only": 40,
        "examples": [],
    }


def test_filter_by_family_and_repository() -> None:
    result = runner.invoke(
        app,
        [
            "inspect-data",
            str(DATA),
            "--family",
            "bug_fix",
            "--repo",
            "Astropy/astropy",
            "--limit",
            "1",
            "--json",
        ],
    )
    assert result.exit_code == 0, result.output
    summary = json.loads(result.stdout)
    assert summary["pairs"] == 40
    (example,) = summary["examples"]
    assert example["repository"] == "astropy/astropy"
    assert example["pair_id"] == "bug_fix::RQ2_PRINCETON_NLP_SWE_BENCH_001"
    assert "patch" not in result.stdout


@pytest.mark.parametrize("location", ["change2task-data", "datasets", "data/v1"])
def test_browse_default_directory(tmp_path, monkeypatch, location) -> None:
    monkeypatch.chdir(tmp_path)
    missing = runner.invoke(app, ["inspect-data"])
    assert missing.exit_code != 0 and "download-data" in missing.output
    root = tmp_path / location
    root.parent.mkdir(parents=True, exist_ok=True)
    root.symlink_to(DATA, target_is_directory=True)
    result = runner.invoke(app, ["inspect-data", "--limit", "0", "--json"])
    assert result.exit_code == 0 and json.loads(result.stdout)["pairs"] == 900


def test_inspect_one_family_file_without_installing_its_repository() -> None:
    path = DATA / "task_pairs/feature_addition.jsonl"
    result = runner.invoke(app, ["inspect-data", str(path), "--embedded-only"])
    assert result.exit_code == 0, result.output
    assert "68 pairs  |  68 embedded  |  0 reference-only" in result.stdout
    misuse = runner.invoke(app, ["validate-case", str(path)])
    assert misuse.exit_code == 2 and "inspect-data" in misuse.output


def test_bad_row_fails_with_line_number(tmp_path: Path) -> None:
    path = tmp_path / "bad.jsonl"
    path.write_text("\n{}\n")
    result = runner.invoke(app, ["inspect-data", str(path), "--json"])
    assert result.exit_code == 2
    assert "bad.jsonl:2" in result.output


def test_audit_counts_artifacts_and_distinct_revisions():
    result = runner.invoke(app, ["inspect-data", str(DATA), "--audit", "--limit", "0"])
    assert result.exit_code == 0, result.output
    report = json.loads(result.stdout)["audit"]
    assert report["overall"] == {
        "repository_slugs": 252,
        "modern_revisions": 342,
        "embedded": 860,
        "reference_only": 40,
        "historical_solution_patches": 597,
        "embedded_missing_selector_group": 195,
    }
    assert report["families"]["api_migration"]["repository_slugs"] == 100
    assert sum(f["modern_revisions"] for f in report["families"].values()) == 393
    review = report["review"].values()
    assert sum("scope" in flags for flags in review) == 3
    assert sum("repeated_selector" in flags for flags in review) == 12
    assert sum("overlapping_selector" in flags for flags in review) == 1
    result = runner.invoke(app, [
        "inspect-data", str(DATA), "--family", "bug_fix", "--embedded-only",
        "--audit", "--limit", "1",
    ])
    data = json.loads(result.stdout)
    assert data["pairs"] == 497 and data["audit"]["overall"]["reference_only"] == 0
    assert list(data["audit"]["families"]) == ["bug_fix"]
