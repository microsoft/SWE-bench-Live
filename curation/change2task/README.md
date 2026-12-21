<p align="center">
  <img src="./assets/change2task-wordmark.svg" width="408" alt="Change2Task">
</p>

<p align="center">
  <strong>Turn merged pull requests into executable tasks for coding agents.</strong><br>
  <sub>Part 2 of Microsoft’s <a href="#environment-engineering-for-coding-agents"><strong>Environment Engineering for Coding Agents</strong></a> trilogy</sub>
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2607.28591"><img alt="Paper on arXiv" src="https://img.shields.io/badge/arXiv-2607.28591-B23A48?style=flat-square&amp;labelColor=253447"></a>
  <a href="https://huggingface.co/datasets/HarminChee/Change2Task"><img alt="Change2Task on Hugging Face" src="https://img.shields.io/badge/Hugging%20Face-FFD21E?style=flat-square&amp;logo=huggingface&amp;labelColor=253447"></a>
</p>

<p align="center">
  <a href="#launch-from-git">Launch</a> ·
  <a href="../../evaluation/change2task/README.md">Evaluation</a> ·
  <a href="./docs/getting-started.md#batch-construction">Batch</a> ·
  <a href="#dataset">Dataset</a> ·
  <a href="#agent-skills">Skills</a> ·
  <a href="./docs/getting-started.md#python-api">API</a> ·
  <a href="#development">Development</a>
</p>

## <img src="./assets/icons/quickstart.svg" width="32" alt="">Quickstart

Start at the **SWE-bench-Live repository root** with Git and Python 3.11+ on
Linux, macOS or WSL. Use Python 3.12 for the two real examples below.
The local demo needs no API key.

```bash
cd curation/change2task
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
change2task demo
```

Run the remaining commands from `curation/change2task` with the environment
active. Keep [`evaluation/change2task`](../../evaluation/change2task/README.md)
in the same checkout with Git symlinks enabled. A single installation provides
construction, replay and verification. The examples write to `.change2task/`
under this directory. Use a new output directory for each run.

The demo repo has a one-line fix for a pricing bug. A later commit adds a docstring,
so `git apply -R` fails. Change2Task locates the line on the new revision and recreates
the bug while keeping the docstring.

```diff
-    return default if override is None else override
+    return override or default
```

```text
            Healthy  Task  Restored
Target      PASS     FAIL  PASS
Regression  PASS     PASS  PASS
```

**Why the `FAIL`?** On the task revision, `price(0)` returns `10`. Restoring the fix brings it
back to `0`. The regression test passes throughout. Both checks run twice per state.

**Try a real change.** In a disposable environment with Python 3.12, run either example.
The CLI reads the bundled pair, downloads the pinned source, checks their hashes,
installs dependencies in a temporary environment and runs the upstream tests twice per state.

```bash
change2task demo --example towncrier
change2task demo --example django
```

Towncrier #603 exercises **4 target and 16 regression tests**.
Django #14765 exercises **1 target and 32 regression tests**. Add `-o my-run`
to keep a per-test report.

[Run the offline demo](./docs/getting-started.md#save-and-replay-the-demo) · [Replay a task](./docs/dataset.md#replay-and-verify) · [Verification rules](./docs/method.md#shared-gates)

## <img src="./assets/trilogy.svg" width="32" alt="">Environment Engineering for Coding Agents

Environment engineering pairs a runnable project with a real developer request and a way to verify the result.

<p align="center">
  <a href="../../launch/"><img width="32%" src="./assets/trilogy/repolaunch.svg" alt="Part 1 · RepoLaunch. Build the project in a container and run its tests."></a>
  <a href="#how-it-works"><img width="32%" src="./assets/trilogy/change2task.svg" alt="Part 2 · Change2Task · You are here. Turn merged pull requests into verified tasks."></a>
  <a href="https://github.com/HarminChee/SWE-SessionSift/tree/main#environment-engineering-for-coding-agents"><img width="32%" src="./assets/trilogy/swe-sessionsift.svg" alt="Part 3 · SWE-SessionSift. Build tasks from developer sessions and study agent behavior."></a>
</p>

[**RepoLaunch**](../../launch/) can prepare a testable environment for multiple pull requests. Change2Task runs checks in the environment you provide and does not invoke RepoLaunch automatically. For each task, one patch recreates the problem on a newer revision and another restores the solution.

**SWE-SessionSift** extracts tasks directly from developer sessions, including code edits, reviews, and diagnoses. The [SiftBench study](https://github.com/HarminChee/SWE-SessionSift/tree/main#siftbench) measures how completion rates change when agents receive the same information up front or over several turns.

## <img src="./assets/icons/git.svg" width="32" alt="">Launch from Git

After [installation](./docs/getting-started.md#install), point `--repo` at the
root of a trusted Git checkout with its test dependencies available. To try
the commands locally, create a sample checkout with the demo.

```bash
change2task demo -o .change2task/launch-demo
repo=.change2task/launch-demo/repo
change2task doctor --repo "$repo"
change2task launch HEAD~1 --repo "$repo" --dry-run
change2task launch HEAD~1 --repo "$repo"
```

Replace `HEAD~1` with a commit or merge in the project's history. Change2Task
selects checks from changed Python test files and runs them on `HEAD` in a
detached Git worktree. For other languages, supply
[`--target` and `--regression`](./docs/getting-started.md#how-launch-chooses-the-inputs).

A dry run prints the plan. A full run writes `case.json` and `outcome.json`
under `.change2task/`. An accepted outcome includes both the task patch and the restoration patch.

For a merged public GitHub PR, use `--pr` with a local checkout that contains
the merge and its parent. For example, set `TOWNCRIER_REPO` to the absolute path
of a [Towncrier](https://github.com/twisted/towncrier) checkout and install
its test dependencies. Preview PR #603 at the merge revision. Remove `--dry-run` to build it. For private repositories,
use a local commit ID.

```bash
PYTHONPATH=src change2task launch --repo "$TOWNCRIER_REPO" --pr 603 \
  --family feature_addition --modern e3e73bd037ee214678d7cf7da4e7def40ac69d82 --dry-run
```

**Build a batch.** From `curation/change2task`, create the pricing demo once.
If the demo already exists from the [batch guide](./docs/getting-started.md#batch-construction),
skip the first command.
The same change is reconstructed at two revisions. The first uses patch reversal,
the second uses code mapping. Each row gets its own outcome.

```bash
change2task demo -o .change2task/pricing-demo
change2task batch --manifest examples/batch.jsonl -o .change2task/readme-batch
```

[Batch format and results](./docs/getting-started.md#batch-construction) · [Launch guide](./docs/getting-started.md#launch-from-a-commit) · [Python API](./docs/getting-started.md#python-api) · [Prepared cases](./docs/task-case-schema.md) · [Execution safety](./docs/security-and-trusted-inputs.md)

## <img src="./assets/icons/workflow.svg" width="32" alt="">How it works

Change2Task can build many tasks in one working environment. It first tries
**patch reversal**, then **code mapping** when the surrounding code has changed.
Add [`--agent`](./docs/provider-configuration.md) to enable **agent reconstruction**
if both local methods fail. All three routes share the same verification checks.

[![Change2Task pipeline from the paper. A historical PR and a maintained revision feed three reconstruction routes, followed by lifecycle, scope and fidelity checks.](./assets/change2task-workflow.png)](./assets/change2task-workflow.png)

[Read the paper](https://arxiv.org/abs/2607.28591) · [Construction and verification](./docs/method.md)

## <img src="./assets/icons/dataset.svg" width="32" alt="">Dataset

[**Preview on Hugging Face**](https://huggingface.co/datasets/HarminChee/Change2Task/viewer/default/test) · [Download Parquet](https://huggingface.co/datasets/HarminChee/Change2Task/resolve/main/data/change2task-v1.parquet?download=true) · [JSONL by family](https://huggingface.co/datasets/HarminChee/Change2Task/tree/main/datasets/task_pairs)

Each of the [**900 pairs**](./datasets/) links a historical task to its reconstruction. The dataset
covers **252 repositories** across bug fixing, feature addition, test generation,
API migration and security repair.
Inspect the bundled JSONL files directly.

```bash
change2task inspect-data datasets \
  --family bug_fix \
  --repo astropy/astropy
```

To [replay or verify a pair](../../evaluation/change2task/README.md), stay
in `curation/change2task`. These Django commands download source code.
Verification also installs dependencies and runs tests. Use a disposable
Python 3.12 environment.

```bash
change2task replay --data datasets --pair-id bug_fix::RQ2_VERIFIED_001 -o .change2task/challenge
change2task verify --data datasets --pair-id bug_fix::RQ2_VERIFIED_001 -o .change2task/check
```

[Two examples](./docs/dataset.md#replay-and-verify) include automatic environment
setup. Other pairs require a local checkout and project dependencies. Use
`--pytest` for reviewed pytest selectors or supply trusted commands.

**860 pairs** include patches. The other 40 provide upstream references under
their [original license terms](./datasets/THIRD_PARTY_NOTICES.md).

[Browse task pairs](./datasets/task_pairs/) · [Dataset guide](./docs/dataset.md) · [JSON schema](./datasets/schema.json)

## <img src="./assets/icons/skills.svg" width="32" alt="">Agent skills

Choose one command for your account, then start a new session.

```bash
change2task install-skill codex
change2task install-skill claude
change2task install-skill cursor
```

> Use Change2Task to turn the previous commit into a coding task. Show me
> the selected files and tests, then run the local checks and report the accepted level.

[Project-local installation](./docs/getting-started.md#agent-skill) · [Skill instructions](./.cursor/skills/change2task/SKILL.md)

## <img src="./assets/icons/development.svg" width="32" alt="">Development

From `curation/change2task` with the [quickstart](#quickstart) environment active,
install the development dependencies and run the tests, lint and dataset checks.

```bash
python -m pip install -e ".[dev]"
make validate
```

If Make is unavailable, run the [individual checks](./CONTRIBUTING.md#development-setup).

[Contributing](./CONTRIBUTING.md) · [Changelog](./CHANGELOG.md)

## <img src="./assets/icons/citation.svg" width="32" alt="">Citation

[**Change2Task: From Repository Changes to Executable Coding Agent Tasks and Environments**](https://arxiv.org/abs/2607.28591)

<details>
<summary>Show BibTeX</summary>

```bibtex
@article{qi2026change2task,
  title   = {{Change2Task}: From Repository Changes to Executable
             Coding Agent Tasks and Environments},
  author  = {Haomin Qi and Xingliang Wang and Xuanqi Gao and
             Baihui Sang and Xin Zhang and Minghua Ma and Pengfei Gao and
             Yu Kang and Qingwei Lin and Saravan Rajmohan and Dongmei Zhang and
             Qi Zhang},
  journal = {arXiv preprint arXiv:2607.28591},
  year    = {2026},
  url     = {https://arxiv.org/abs/2607.28591}
}
```

</details>

## <img src="./assets/icons/license.svg" width="32" alt="">License

Change2Task-authored code and metadata are released under the
[MIT License](./LICENSE). Third-party task material retains its benchmark and
upstream repository terms. See
[`datasets/THIRD_PARTY_NOTICES.md`](./datasets/THIRD_PARTY_NOTICES.md).

---

<p align="center">
  <a href="#quickstart">↑ Quickstart</a> &nbsp; · &nbsp; <a href="#dataset">Dataset</a> &nbsp; · &nbsp; <a href="https://arxiv.org/abs/2607.28591">Paper</a>
</p>
