# Build tasks with Change2Task

[← Change2Task](../README.md) · [Download existing tasks](dataset.md) · [Method](method.md)

## Install

Use Git and Python 3.11+ on Linux, macOS or WSL. The construction ledger uses
POSIX file locks. Python 3.12 supports both real examples.

From the SWE-bench-Live root, run `bash curation/change2task/scripts/quickstart.sh`
for a temporary pip installation and local demo. It selects `python3.12` when
available, otherwise `python3`. Set `PYTHON` to select an interpreter.

For a persistent installation, start at the root of the `pr-injector` branch.
If you copied the standalone package directory, include its hidden `.cursor`
folder and skip the first command.

```bash
cd curation/change2task
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
change2task --version
change2task doctor
change2task --help
```

Run the remaining examples here with the environment active.
In a new shell, return to this directory and run `source .venv/bin/activate`.

For a non-editable install, use `python -m pip install .` in the same directory.
The [real examples](dataset.md#replay-and-verify) use the bundled dataset when
available and download the pinned source revision. `doctor --repo PATH`
checks Git and reports the checked-out revision and shallow history. Add `--agent`
to require the configured executable. It makes no model or authentication calls.

## Save and replay the demo

Run `change2task demo` for a temporary example. To keep the files, choose a
new directory. The following commands create a three-revision repository and
then replay the same case through the standard builder.

```bash
change2task demo --output .change2task/demo
change2task validate-case .change2task/demo/case.json
change2task build-case .change2task/demo/case.json \
  --repository-cache .change2task/demo/repo \
  --no-agent --output .change2task/replay.json
```

Open `.change2task/demo/case.json` to see the historical patch, commits,
and checks. Compare `.change2task/demo/outcome.json` with the replay.
Both should report `first_successful_level` as `L2`. The task patch restores
the faulty fallback expression while preserving the modern default argument.
The final attempt's `lifecycle` contains both runs of each check in each state.
The demo uses your current Python executable, so replay it in the same environment.

## Launch from a commit

For a reproducible first launch, use the demo repository created above.
These commands read its middle commit and use the final commit as the healthy base.

```bash
change2task launch HEAD~1 --repo .change2task/demo/repo --dry-run
change2task launch HEAD~1 --repo .change2task/demo/repo -o .change2task/verified
```

For another project, run `change2task launch REV --repo "$REPO"` after
setting `REPO` to the absolute path of its Git checkout. Use a local commit, branch,
tag or merged PR commit in place of `REV`. A merge uses its first parent as
the pre-change revision. The default source and modern base are both `HEAD`.
Use `--modern REF` for a different descendant. Both commits and the source's
parent must be present locally. For a shallow checkout, fetch the needed history
before launching. Uncommitted edits are excluded.

### Launch a merged PR

The `--pr` option reads merge metadata from the public GitHub API for the local
checkout's `origin`. It requires a merged PR, its merge or squash commit and
the first parent in local history. It uses the PR title unless you pass `--statement`.
A PR dry run makes this metadata request. A local commit works offline.

Anonymous requests can hit the GitHub rate limit. With a signed-in GitHub CLI,
add `--github-cli` to `launch` or `batch` to use `gh api` and its one-hour cache.
The flag applies to the entire command. A manifest cannot enable it. Keep
credentials out of test environments. To separate authenticated lookup from
execution, record the merge SHA and run `launch SHA` in a clean environment.

Set `TOWNCRIER_REPO` to the absolute path of a trusted `twisted/towncrier`
checkout with the merge and its parent. With the project dependencies
available, inspect the merge itself.

```bash
merge=e3e73bd037ee214678d7cf7da4e7def40ac69d82
PYTHONPATH=src change2task launch "$merge" --repo "$TOWNCRIER_REPO" \
  --family feature_addition --modern "$merge" \
  --expected-output 'src/towncrier/test/test_create.py::TestCli::test_sections_all_with_paths=foo/frontend/newsfragments' \
  --dry-run
```

This example uses a pinned commit and runs offline. To resolve the merge via
GitHub, replace the first `"$merge"` argument with `--pr 603`.

One test lists the fragment directory that the command must create. Its
absence signals the missing feature. `--expected-output` declares that exact
pytest node and path. Other missing files still fail verification. In a
batch, supply a list of these `NODE=PATH` strings in `expected_outputs`.

Remove `--dry-run` to construct from history. Here `PYTHONPATH=src` resolves
relative to the target worktree when the tests run. This example uses the merge commit as
the healthy base. The [released pair](dataset.md#replay-and-verify) uses a later
revision and a separately selected regression suite. For a rebased PR with
multiple commits, prepare a case with the full change if the final commit
does not contain the complete diff.

### How launch chooses the inputs

`--modern` defaults to `HEAD`. To follow the paper's selection order, use a
declared healthy revision, the target revision and the local upstream default
ref, in that order. Supply trusted refs available in the checkout.

```bash
change2task launch "$REV" --repo "$REPO" --modern "$HEALTHY" \
  --fallback-modern "$TARGET" --fallback-modern origin/HEAD --dry-run
```

Remove `--dry-run` to execute the plan. In a batch, use
`"fallback_modern": ["target-branch", "origin/HEAD"]`. The preview checks Git
history and lists eligible commits. Execution tries them in order, records
preflight failures, then freezes the first base that passes. A failed
construction never triggers a switch to an easier base. No upstream refs
are fetched or run implicitly.

- **Intent.** The commit subject becomes the initial task statement. For a
  generic merge title, supply `--statement` with the behavior the user needs.
  Review the wording before handing it to a solver.
- **Scope.** The diff excludes recognized tests and common document extensions.
  Use a repeated `--path` to include specific changed implementation files.
  For moves, deletions or separate source and modern mappings, use a
  [prepared case](#prepare-a-construction-input).
- **Checks.** In changed Python test files, launch compares named test bodies
  across the parent, the source and the modern base. A new or changed test
  preserved on the modern base is a target candidate. An unchanged test
  in the same set of files is a regression candidate. Every selected target must
  fail in the task state. If a target has changed, review it and pass
  explicit commands. Historical controls stay in the fidelity denominator
  even when the modern revision no longer includes them.
- **Execution.** Top-level `unittest.TestCase` methods in root modules use
  the CLI interpreter. Other Python selectors use `python -m pytest` from
  the caller's environment. Provision project dependencies for the detached
  worktree. Run in a disposable sandbox without production secrets.

Use `--family` to select `bug_fix` (default), `feature_addition`,
`test_generation`, `api_migration` or `security_repair`.
Launch stops if either group of checks is missing. Supply the missing
commands explicitly. For example, set `SHOP_REPO` to the absolute path of
a Go checkout with the following tests and a change to `pricing.go`.

```bash
change2task launch HEAD~1 --repo "$SHOP_REPO" --path pricing.go \
  --target 'go test -count=1 -run ^TestZeroPrice$ .' \
  --regression 'go test -count=1 -run ^TestDefaultPrice$ .' \
  --statement 'Respect an explicit price of zero.'
```

Each flag can be repeated and replaces discovery for its group. Commands
are split into arguments and run without a shell. Use focused checks that
return status 1 only for the intended behavioral failure. Reserve other nonzero
codes for execution errors. An explicit
command declares the same check identity for the source and modern task.
Launch runs checks on the modern lifecycle, without rebuilding the historical
environment. Use `build-case` when separate historical check IDs are available.

### Results and model access

`--dry-run` prints the plan without creating a worktree, running checks or
calling a model. A regular launch creates a new directory under `.change2task/`
in the current directory. `--output DIR` selects a new destination. Read
`case.json` for the resolved inputs and `outcome.json` for the attempts,
accepted level, patches and validation results. Exit status 0 means a
successful command, 1 an input or execution error and 2 an exhausted
construction or CLI usage error. A plan does not produce an accepted task.

By default, `launch` uses L1 and L2. To allow up to four L3 attempts,
[configure the provider](provider-configuration.md) and add `--agent`.
The construction provider receives source evidence and selected modern code.
Keep the source, restoration and validation material separate from the
downstream solver. For prepared cases, `build-case` retains its original
default with L3 enabled unless `--no-agent` is set.

## Batch construction

Run from `curation/change2task`. The two rows in [batch.jsonl](../examples/batch.jsonl)
resolve `../.change2task/pricing-demo/repo` relative to `examples/`.
Skip the first command if you already created the pricing demo in the README.
Use a fresh batch output directory for each run.

```bash
change2task demo -o .change2task/pricing-demo
change2task batch --manifest examples/batch.jsonl --dry-run
change2task batch --manifest examples/batch.jsonl -o .change2task/batch
```

For your own batch, write one trusted JSON object per line. Relative `repo`
paths resolve from the manifest's parent. The default repo is that parent.
Use `revision` or `pr`. Omitting both selects `HEAD`. Optional fields are
`modern`, `family`, `paths`, `evaluation_paths`, `statement`, `targets` and
`regressions`. Each command is one string in an array. For example,

```json
{"repo":"../shop","revision":"HEAD~1","paths":["pricing.py"],"targets":["python -m pytest -q tests/test_price.py::test_zero"],"regressions":["python -m pytest -q tests/test_price.py::test_default"]}
```

Rows run sequentially in separate worktrees. A failed row leaves the rest of
the batch runnable. `results.jsonl` records each line number, outcome and reason.
`summary.json` gives counts. An accepted row links to its own `outcome.json`
through the `output` field. Invalid inputs produce `error`, candidates that
exhaust the gates produce `rejected`. Both give a nonzero exit after the batch.
Dry runs write no results. Review a manifest before executing it. Only the
operator can enable L3 with the batch-wide `--agent` flag.

## Prepare a construction input

Start with [`examples/task_case.synthetic.json`](../examples/task_case.synthetic.json)
and the [`TaskCase` contract](task-case-schema.md). Replace its placeholder
repository, commits, historical patch, modern behavior hosts, allowed paths,
target checks, and regression checks with evidence for your task.

```bash
cp examples/task_case.synthetic.json my-case.json
```

After editing `my-case.json`, validate its structure without executing commands:

```bash
change2task validate-case my-case.json
```

The synthetic example demonstrates the input format. Its placeholder revisions
must be replaced before construction. A public corpus JSONL row describes an
existing task pair and uses a different schema from this construction input.

Generate the complete construction schema with:

```bash
change2task case-schema --output schemas/task-case.schema.json
```

## Construct and verify

Set `REPO` to the absolute path of a trusted checkout containing the exact
`modern_commit` declared in your edited `my-case.json`. Run construction in
a disposable environment.

```bash
change2task build-case my-case.json \
  --repository-cache "$REPO" --no-agent \
  --output .change2task/outcome.json
```

The builder creates a detached case-specific worktree and removes it after the
run unless `--keep-worktree` is requested. This example tries patch reversal
and code mapping. Repository checks still run. For agent reconstruction,
[configure an L3 backend](provider-configuration.md) and omit `--no-agent`.

Accepted candidates pass qualification, scope, fidelity, and repeated lifecycle
checks. Target checks must pass, fail, and pass across the healthy, task, and
restored states. Regression checks must pass throughout. See the
[method](method.md) for the acceptance contract and the
[security guide](security-and-trusted-inputs.md) for execution isolation.

## Python API

With the saved demo above, replay the same construction in Python.
To start directly from a Git commit, replace the `TaskCase.model_validate_json`
line with `case = case_from_commit(demo / "repo", "HEAD~1")` after importing
`case_from_commit` from `change2task.workflow.history`.

```python
import asyncio
from pathlib import Path

from change2task.workflow.construction import CaseBuilder
from change2task.workflow.ledger import ConstructionLedger
from change2task.workflow.models import TaskCase

demo = Path(".change2task/demo")
case = TaskCase.model_validate_json((demo / "case.json").read_bytes())
builder = CaseBuilder(
    repository_cache=demo / "repo",
    worktrees_root=Path(".change2task/python/worktrees"),
    ledger=ConstructionLedger(Path(".change2task/python/ledger")),
    max_l3_attempts=0,
)
outcome = asyncio.run(builder.build(case))
print(outcome.accepted, outcome.first_successful_level)  # True L2
```

Implement `ConstructionAgentBackend.run(...)` and pass the backend to
`CaseBuilder` with a positive `max_l3_attempts` budget (up to four) to use
another L3 agent. The backend edits the isolated worktree
or returns an applicable unified diff.

## Agent Skill

Choose one client to install the bundled instructions for your account.

```bash
change2task install-skill codex
change2task install-skill claude
change2task install-skill cursor
```

To install for SWE-bench-Live from `curation/change2task`, run
`change2task install-skill codex --project ../..`. For another project,
supply its checkout path instead. Choose the client as above.
The installer writes `SKILL.md` and `reference.md`
under `.agents/skills/change2task` for Codex, `.claude/skills/change2task` for
Claude Code or `.cursor/skills/change2task` for Cursor. It works offline and
preserves edited files unless `--force` is explicit. Make sure `change2task`
is on the assistant's PATH. Start a new session to pick up the instructions.

To use an assistant without launching a job, ask it to preview a change.

> Use Change2Task to preview HEAD~1 in this repository. Show the source and
> modern revisions, permitted files, target checks and regression checks.
> Stop before executing tests or calling a provider.

The checkout includes the [skill source](../.cursor/skills/change2task/SKILL.md).
The [shell bootstrap](../scripts/install.sh) remains available to install
the CLI and Cursor instructions together from `curation/change2task`.

```bash
bash scripts/install.sh --source-root .
```
