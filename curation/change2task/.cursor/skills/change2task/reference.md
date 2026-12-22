# Change2Task commands

## Run from a checkout

Start at the SWE-bench-Live root with Git and Python 3.11+ on Linux, macOS
or WSL. For a standalone copy of `curation/change2task`, start inside that
directory and skip the first command. One installation provides the full CLI.

```bash
cd curation/change2task
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python -m change2task demo
```

Run the examples below from `curation/change2task` with the environment
active. Outside this checkout, use the installed CLI with explicit paths to
the target repository, manifest, case or dataset. Choose fresh output paths.

## Git history

The source must be a local commit with a parent. For a merge, the diff is
relative to its first parent. The default modern revision is HEAD. Use
`--modern REF` to select a specific descendant. The default family is
`bug_fix`. Alternatives are `feature_addition`, `test_generation`,
`api_migration` and `security_repair`.

To preview a local change, create the demo checkout and inspect its plan.
For another repository, replace the revision, checkout, path and checks with
reviewed inputs. Check commands run from the target worktree.

```bash
change2task demo -o .change2task/skill-demo
change2task launch HEAD~1 --repo .change2task/skill-demo/repo --dry-run \
  --path pricing.py --statement 'Honor an explicit zero price.' \
  --target 'python -B -m unittest test_pricing.PricingTests.test_zero' \
  --regression 'python -B -m unittest test_pricing.PricingTests.test_fallback'
```

A launch uses L1 Patch Reversal then L2 Code Mapping. Add `--agent` to allow
bounded L3 Agent Reconstruction. To validate and rebuild a saved case, use the
case file and repository created by the demo above.

```bash
change2task validate-case .change2task/skill-demo/case.json
change2task build-case .change2task/skill-demo/case.json \
  --repository-cache .change2task/skill-demo/repo --no-agent \
  --output .change2task/skill-outcome.json
```

For the input contract, run `change2task case-schema`. Review command arrays,
working directories and environment settings before executing a case.

For a public merged PR use `change2task launch --pr NUMBER --repo ROOT --dry-run`.
Add `--github-cli` for a cached lookup with a signed-in GitHub CLI.
Resolve private changes by local SHA. `change2task doctor --repo ROOT` checks Git history.
Test Generation accepts `--evaluation-path` for a new solver test file.

## Batch

The sample manifest expects `.change2task/pricing-demo/repo`. Skip the first
command if the pricing demo already exists. Review the dry run before building.

```bash
change2task demo -o .change2task/pricing-demo
change2task batch --manifest examples/batch.jsonl --dry-run
change2task batch --manifest examples/batch.jsonl -o .change2task/skill-batch
```

Relative checkout paths resolve from the manifest's parent. Inspect
`summary.json` and `results.jsonl` in the batch output directory.
An invalid item does not stop subsequent tasks.

## Released tasks

These commands inspect bundled data and preview a verification without
downloading source or running repository code.

```bash
change2task inspect-data datasets --family bug_fix --embedded-only --limit 3
change2task verify --data datasets --pair-id bug_fix::RQ2_VERIFIED_001 --dry-run
```

Use `change2task demo --example towncrier` or `change2task demo --example django`
in a disposable Python 3.12 environment to download dependencies and execute
upstream tests. For other embedded pairs, set `PAIR` to the full ID and `REPO`
to a trusted checkout containing the pinned commit. Use `--pytest` only for
reviewed pytest node IDs. Other runners require trusted `--target` and
`--regression` commands.

```bash
change2task replay --data datasets --pair-id "$PAIR" --repo "$REPO" -o .change2task/skill-task
change2task verify --data datasets --pair-id "$PAIR" --repo "$REPO" --pytest --dry-run
```

Run `change2task inspect-data datasets --audit --limit 0` to review selector
and path conflicts. Use `replay --solver` only for the reviewed Django and
Towncrier examples. To evaluate a reviewed pytest submission on a Test
Generation pair, add `--generated-test FILE` to the verification plan.
Use a disposable sandbox and inspect `generated_test` separately from `lifecycle`.

Use `pair_id` as the key. Reference-only pairs retain provenance and hashes
under their upstream license terms. For embedded pairs respect both apply
directions. The corpus excludes agent outcomes. See the
SWE-bench-Live guides at `curation/change2task/docs/dataset.md` and
`evaluation/change2task/README.md` for verification and redistribution details.
