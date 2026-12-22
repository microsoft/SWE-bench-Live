# Download and use the dataset

[← Change2Task](../README.md) · [Dataset card](../datasets/README.md) · [Schema](../datasets/schema.json)

The public v1 corpus contains **900 historical/modern task pairs** across five
task families and 252 repositories. Files use JSON Lines (JSONL): each line is
a complete JSON object. The five task files total approximately **18.73 MB**
uncompressed.

## Use the bundled dataset

SWE-bench-Live includes all five [task files](../datasets/task_pairs/) under
`curation/change2task/datasets/`. Follow the [installation guide](getting-started.md#install)
and run the commands below from `curation/change2task` with the environment active.
[Read the data](#read-the-data) or [replay a pair](#replay-and-verify) directly.
The downloads below are optional.

## Choose a download

### Hugging Face

[Preview and filter the pairs](https://huggingface.co/datasets/HarminChee/Change2Task/viewer/default/test) · [Download Parquet](https://huggingface.co/datasets/HarminChee/Change2Task/resolve/main/data/change2task-v1.parquet?download=true) · [Dataset card](https://huggingface.co/datasets/HarminChee/Change2Task)

With the Hugging Face `datasets` package installed, load all 900 pairs in one split.

```python
from datasets import load_dataset

pairs = load_dataset("HarminChee/Change2Task", split="test")
print(pairs[0]["repo"], pairs[0]["task_statement"])
```

The Parquet view adds `repo`, `task_statement` and `artifact_availability` for
filtering. It shows one example per family first. Match records across formats
by `pair_id`. The [original JSONL files](https://huggingface.co/datasets/HarminChee/Change2Task/tree/main/datasets/task_pairs)
preserve the field layout and ordering of the GitHub release.

### Dataset only

For a separate copy of the original release, run
`change2task download-data .change2task/public-v1`. Without installing the
CLI, use the [standalone downloader](../src/change2task/dataset.py) with
Python 3.11 or newer. Choose a new output directory for either command.

```bash
python3 src/change2task/dataset.py --output .change2task/public-v1
```

The helper uses Python's standard library. It downloads all five task files
alongside the schema, manifest, dataset card, source and license inventories,
notices, and audit. It verifies SHA-256 checksums before creating the final
output directory and refuses to overwrite an existing directory.

Both commands default to the [SWE-bench-Live snapshot](https://github.com/microsoft/SWE-bench-Live/tree/e5ede6ea7cb0ea95472d45bd3c36dbae764971fd/curation/change2task/datasets).
Pass `--source huggingface` to download the [Hugging Face snapshot](https://huggingface.co/datasets/HarminChee/Change2Task/tree/3570e901c96330b96c1033ee6dd1d1d13d0537a7/datasets).
The five task files match byte for byte. Each snapshot has its own README and
checksum inventory. Set `CHANGE2TASK_DATA_SOURCE=huggingface` to use the
mirror for downloads and missing example files. Source archives still come
from GitHub.

To select another snapshot, pass its full commit SHA with `--revision`.
For older RepoLaunch releases, use the GitHub source and the original SHA.
Only an explicit older revision with a missing inventory triggers a lookup
in RepoLaunch. Checksum failures stop the download.

## Read the data

With the [CLI installed](getting-started.md#install), inspect a directory or
one family file. These commands read metadata without applying patches or
running repository commands.

```bash
change2task inspect-data datasets --limit 0
change2task inspect-data datasets --family bug_fix --repo astropy/astropy
change2task inspect-data datasets/task_pairs/bug_fix.jsonl --embedded-only --limit 1 --json
```

To inspect the optional download, substitute `.change2task/public-v1` for
`datasets`. The total counts all matching pairs even when `--limit` restricts
the preview. The second command matches 40 pairs. The third reports 497 pairs
with patches and shows one pair's identifiers and both revisions.

To load all five files with Python's standard library, run the following.

```python
import json
from collections import Counter
from pathlib import Path

root = Path("datasets")
pairs = []
for path in sorted((root / "task_pairs").glob("*.jsonl")):
    with path.open(encoding="utf-8") as stream:
        pairs.extend(json.loads(line) for line in stream if line.strip())

print("Task pairs:", len(pairs))  # 900
print(Counter(pair["family"] for pair in pairs))

embedded = [
    pair for pair in pairs
    if pair["change2task_task"]["artifact_availability"] == "embedded"
]
print("Pairs with embedded task artifacts:", len(embedded))  # 860
```

Each record contains:

| Field | Meaning |
| :--- | :--- |
| `pair_id` | Unique ID for a family-specific historical/modern pair. |
| `family` | One of the five task families. |
| `repository` | Public repository slug and URL. |
| `provenance` | Source benchmark and original case identity. |
| `historical_task` | Original task statement, pinned revision, patches, and checks. |
| `change2task_task` | Modern revision, task statement, challenge/restoration operations, and checks. |
| `content_hashes` | Hashes identifying the challenge and restoration patches. |

Use `pair_id` as the unique key. An upstream case can appear in different
families with different task contracts. The [schema](../datasets/schema.json)
defines all fields.

## Replay and verify

The [evaluation modules](../../../evaluation/change2task/README.md) use
the same CLI. Stay in `curation/change2task` and use a new directory for
each output. Use Python 3.12 and Git in a disposable environment for the
network examples below.

A **replay** checks the patch hash, applies the declared direction, checks
the paths, reverses the change and verifies a clean restoration. It exports
the challenge and task statement without executing checks. **Verification**
adds repeated tests on a fresh, disposable copy.

```bash
change2task demo --example towncrier -o .change2task/towncrier
change2task demo --example django -o .change2task/django
```

The named examples verify the family file's SHA-256, fetch a pinned source
archive and install test dependencies with uv or pip in a temporary
environment. They download the family file if it is missing.

By default, setup tries uv when available. If uv exits with an error or
times out, setup reports the failure and retries with pip in a fresh
environment. Set `CHANGE2TASK_INSTALLER=uv` or `CHANGE2TASK_INSTALLER=pip`
to require one installer. Configure `UV_DEFAULT_INDEX` or `PIP_INDEX_URL`
for the corresponding package index. Test failures never trigger a retry
with a different installer.

Use `--repo` with `verify` if GitHub changes the archive
digest. The local repository must contain the recorded modern revision.

* **Towncrier PR 603**, `feature_addition::FEA_twisted__towncrier-603`.
  At `baee97b2f015`, four checks cover section-aware fragment creation and
  sixteen guard other creation behavior.
* **Django 14765**, `bug_fix::RQ2_VERIFIED_001`. At `b34b834378ad`, one
  check covers `ProjectState` and thirty-two guard migration state handling.

The modern sources already contain the selected tests. Each target must
pass, fail and pass again. All controls must pass twice in every state.
Inspect `report.json` for exact selectors, per-test results, exit codes,
patch digest, direction and check origin. This verifies the published
patches. To construct a fresh candidate, use [launch](getting-started.md#launch-a-merged-pr).

```bash
change2task replay --data datasets --pair-id feature_addition::FEA_twisted__towncrier-603 \
  -o .change2task/task
change2task verify --data datasets --pair-id feature_addition::FEA_twisted__towncrier-603 \
  -o .change2task/verification
```

Replay exports `task.json` and a snapshot in `repo`. It omits Git history,
standalone patches and validation reports. Default exports preserve upstream
tests and public record text for inspection. For the reviewed Django and
Towncrier examples, add `--solver` to remove the module containing the selected
tests and substitute the task statement from the paper. This mode exports
only the task family, statement and output type in `task.json`. Give the
solver only this directory. Keep the dataset, source checkout, console logs
and verification reports separate. Other pairs require a manual review of
the statement and test visibility before handoff.

For other embedded pairs, supply the dataset (`--data`), a trusted Git checkout
(`--repo`) and its dependencies. Use `--pytest` for distinct, reviewed pytest
node IDs. Each ID runs separately using Python on PATH. If a selector appears
twice or serves as both target and control, the plan stops for review. Other runners require
both `--target` and `--regression`. These options also let you run a named
pair in your own environment. Set `PAIR` to the full ID of an embedded pair
with reviewed pytest selectors and `REPO` to the absolute path of its checkout.
The checkout must contain the pair's `base_commit`. For a project with
a `src/` layout, set `PYTHONPATH=src` for the verification command if its
tests import the package from the worktree.

```bash
change2task verify --data ./datasets --pair-id "$PAIR" --repo "$REPO" --pytest --dry-run
change2task verify --data ./datasets --pair-id "$PAIR" --repo "$REPO" --pytest
```

A dry run checks local metadata only. The CLI never automatically runs
`verification_commands` from a record. A missing check, unavailable base,
protected manifest edit or invalid digest blocks verification. Reference-only
records require upstream artifacts. See the [trust guidance](security-and-trusted-inputs.md).

## Score a generated test

For a Test Generation pair with reviewed pytest selectors, run the regular
lifecycle first and score a new pytest file in a fresh copy. Set `PAIR` and
`REPO` as above. Review the file and use an isolated environment without
credentials. Both the checkout and the submission execute code. Install the
project dependencies and pytest in the CLI interpreter.

```bash
change2task verify --data datasets --pair-id "$PAIR" --repo "$REPO" --pytest \
  --generated-test ./submission.py --dry-run
change2task verify --data datasets --pair-id "$PAIR" --repo "$REPO" --pytest \
  --generated-test ./submission.py -o .change2task/test-score
```

The evaluator adds one new file named `test_change2task_generated.py`.
The same tests must run twice per state, with at least one failure on the
challenge and all tests passing after restoration. Missing tests, collection
errors, changed test sets and unstable results fail the check.
`report.json` separates `lifecycle.passed` from `generated_test.passed`.
The generated test runs only after the original lifecycle passes.

## Use a modern task

Start with `change2task_task.artifact_availability`. **860 records have embedded
task artifacts**. The remaining **40 are reference-only** and retain provenance
and patch hashes; their patch and verifier content is omitted under upstream
redistribution terms. Refer to the [source inventory](../datasets/sources.json)
and [third-party notices](../datasets/THIRD_PARTY_NOTICES.md) for those records.

For an embedded record, prepare the repository at the exact modern `base_commit`
and provision its dependencies. Apply the declared challenge operation to
create the task state. Honor `challenge_apply_mode` and `restoration_apply_mode`:
859 embedded records apply the challenge forward, while one Test Generation
record uses reverse application. The operation direction is part of the record.

Prepare the build environment separately. For the 860 embedded pairs,
choose the verification input by family.

| Task family | Pairs | Verification input |
| :--- | ---: | :--- |
| Bug Fix, Feature Addition, Test Generation | 665 | `target_tests` and `regression_tests` identify the checks. |
| API Migration | 97 | Use `contract.migration_files` and the source and target API names to prepare repository-specific checks. |
| Security Repair | 98 | Review `verification_commands`. Of these pairs, 92 also provide `target_tests`. |

Expand portable paths such as `{REPO_ROOT}` for your environment.
Keep restoration patches, historical solutions, and protected checks outside
the agent-visible input. Provide the task statement and prepared task workspace
to the agent. Review the [execution guidance](security-and-trusted-inputs.md)
before running commands from an external task.

These JSONL records describe released task pairs. The construction CLI takes a
separate [`TaskCase` input](task-case-schema.md) when building a new task from a
historical change.

## Verify a download

The helper verifies downloads automatically. Check the bundled copy from
`curation/change2task` with the commands below. To check the optional download,
replace `datasets` in both commands with `.change2task/public-v1`.

```bash
python3 scripts/validate_public_dataset.py datasets
(cd datasets && shasum -a 256 -c CHECKSUMS.sha256)
```

On Linux, `sha256sum -c CHECKSUMS.sha256` can also be used inside `datasets`.
The [manifest](../datasets/manifest.json) records per-file counts, sizes, and hashes.

## Scope and licensing

This download contains the public 900-pair corpus. The 1,000 tasks from private
industrial repositories discussed in the paper are a separate evaluation
corpus and are not included. The public release contains task definitions;
agent outcomes and evaluation telemetry are not included.

Change2Task-authored packaging and metadata use the repository's MIT license.
Third-party task material retains its upstream terms. Keep the accompanying
notices with redistributed material.
