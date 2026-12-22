# Change2Task evaluation

[Construction and setup](../../curation/change2task/README.md) · [Dataset guide](../../curation/change2task/docs/dataset.md#replay-and-verify) · [Verification rules](../../curation/change2task/docs/method.md#shared-gates)

Change2Task verifies that a published patch recreates a task and that restoring
the solution brings the tests back to their healthy state. For scoring agent
predictions on SWE-bench-Live, see the [benchmark evaluator](../README.md).

## Run from SWE-bench-Live

Start at the repository root with Git and Python 3.11+ on Linux, macOS or WSL.
Use Python 3.12 for the real examples. If you already followed the
[quickstart](../../curation/change2task/README.md#quickstart), skip setup
and stay in `curation/change2task` with the environment active.

```bash
cd curation/change2task
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

The installed package includes [replay](../../curation/change2task/src/change2task/workflow/replay.py)
and [lifecycle validation](../../curation/change2task/src/change2task/workflow/lifecycle.py).
The [CLI](cli/replay_cmd.py) and [workflow modules](workflow/) here expose the same
functions for SWE-bench-Live integrations. You can install the package from a copy of
`curation/change2task` alone. Run the following commands from that directory.

## Check the plan offline

```bash
change2task inspect-data datasets --family bug_fix --limit 1
change2task verify --data datasets --pair-id bug_fix::RQ2_VERIFIED_001 --dry-run
```

The Django plan lists one target and 32 regression tests. A dry run reads
metadata only. To exercise the full replay and verification flow offline after
installing the development dependencies, use the synthetic test repository.

```bash
python -m pip install -e ".[dev]"
python -m pytest -q tests/test_release.py::test_round_trip_and_verification
```

## Replay and verify a published task

Use a [disposable environment](../../curation/change2task/docs/security-and-trusted-inputs.md)
with network access and no credentials. These commands fetch the pinned
Towncrier source. Verification also installs dependencies and runs upstream
tests. Choose new output directories on subsequent runs.

```bash
change2task replay --solver --data datasets --pair-id feature_addition::FEA_twisted__towncrier-603 \
  -o .change2task/towncrier-challenge
change2task verify --data datasets --pair-id feature_addition::FEA_twisted__towncrier-603 \
  -o .change2task/towncrier-check
```

- `replay --solver` exports `.change2task/towncrier-challenge/task.json` and the
  challenge checkout in `.change2task/towncrier-challenge/repo/` without running tests.
- `verify` uses a separate temporary copy and writes
  `.change2task/towncrier-check/report.json`. Target tests must pass, fail and
  pass again across the healthy, challenge and restored states. Regression
  tests must pass throughout. Each state runs twice by default.

The solver view uses the paper statement and omits the selected test module
and Git history. Keep `report.json` and the source data with the evaluator.
For Test Generation, [score a reviewed pytest file](../../curation/change2task/docs/dataset.md#score-a-generated-test)
and inspect the separate `generated_test` result.

Only the Towncrier and Django examples include automatic setup. For other
embedded pairs, [supply a checkout and reviewed checks](../../curation/change2task/docs/dataset.md#replay-and-verify).
