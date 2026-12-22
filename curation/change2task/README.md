<p align="center">
  <a href="#quickstart"><img src="./assets/change2task-wordmark.svg" width="408" alt="Change2Task"></a>
</p>

<p align="center">
  <em>Turn merged pull requests into executable tasks for coding agents.</em><br>
  Work by <img src="./assets/microsoft.svg" width="15" alt=""> <strong>Microsoft</strong>
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2607.28591"><img width="156" alt="Paper on arXiv" src="https://img.shields.io/badge/arXiv-2607.28591-B31B1B?style=for-the-badge&amp;logo=arxiv&amp;logoColor=white&amp;labelColor=252F40"></a>
  <a href="https://huggingface.co/datasets/HarminChee/Change2Task"><img width="154" alt="900 pairs on Hugging Face" src="https://img.shields.io/badge/Dataset-900%20pairs-FFCC4D?style=for-the-badge&amp;logo=huggingface&amp;labelColor=252F40"></a>
  <a href="./LICENSE"><img width="107" alt="MIT License" src="https://img.shields.io/badge/license-MIT-167D71?style=for-the-badge&amp;labelColor=252F40"></a>
  <a href="#quickstart"><img width="131" alt="Python 3.11 or later" src="https://img.shields.io/badge/python-3.11%2B-316FA2?style=for-the-badge&amp;logo=python&amp;logoColor=white&amp;labelColor=252F40"></a>
</p>

<p align="center">
  <a href="#quickstart"><strong>Quickstart</strong></a> ·
  <a href="#launch-from-git">Launch</a> ·
  <a href="./docs/getting-started.md#batch-construction">Batch</a> ·
  <a href="#dataset">Dataset</a> ·
  <a href="../../evaluation/change2task/README.md">Evaluation</a> ·
  <a href="#agent-skills">Skills</a> ·
  <a href="./docs/getting-started.md#python-api">API</a> ·
  <a href="./docs/getting-started.md">Docs</a> ·
  <a href="#citation">Cite</a>
</p>

<p align="center">
  <a name="environment-engineering-for-coding-agents"></a>
  <strong>Environment Engineering for Coding&nbsp;Agents</strong> <sub>·&nbsp;Part&nbsp;2&nbsp;of&nbsp;3</sub>
</p>

<p align="center">
  <a href="https://github.com/microsoft/RepoLaunch/tree/main"><img width="32%" src="./assets/trilogy/repolaunch.svg" alt="Part 1 · RepoLaunch. Set up dependencies, build the project, and run its tests."></a>
  <a href="#how-it-works"><img width="32%" src="./assets/trilogy/change2task.svg" alt="Part 2 · Change2Task · You are here. Turn merged pull requests into executable tasks with patches."></a>
  <a href="https://github.com/HarminChee/SWE-SessionSift/tree/main#environment-engineering-for-coding-agents"><img width="32%" src="./assets/trilogy/swe-sessionsift.svg" alt="Part 3 · SWE-SessionSift. Build tasks from real sessions and study agent performance."></a>
</p>

<p align="center">
  <a href="./assets/change2task-workflow.png"><img src="./assets/change2task-workflow.png" width="100%" alt="Change2Task pipeline from the paper. A historical PR and a maintained revision feed three reconstruction routes, followed by lifecycle, scope and fidelity checks."></a>
</p>

## <img src="./assets/icons/quickstart.svg" width="32" alt="">Quickstart

**Run the demo in one command.** With Git and [uv](https://docs.astral.sh/uv/) on Linux, macOS or WSL, run this from any directory. The first run downloads the package. The demo itself runs offline without Docker, a model or an API key.

```bash
uvx --python 3.12 --from 'git+https://github.com/microsoft/SWE-bench-Live.git@pr-injector#subdirectory=curation/change2task' change2task demo
```

**From a local checkout** run `bash curation/change2task/scripts/quickstart.sh` at the repository root. This uses Python 3.11+ and your pip index, creates a temporary environment and removes it on exit. With uv, run `uvx --python 3.12 --from ./curation/change2task change2task demo`.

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

### Install the CLI

For repeated use, clone the branch below. If you already have `curation/change2task`, enter that directory and start at the virtual environment step. You can copy the directory on its own, including its hidden `.cursor` folder.

```bash
git clone --branch pr-injector --single-branch https://github.com/microsoft/SWE-bench-Live.git
cd SWE-bench-Live/curation/change2task
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
change2task doctor
```

The package includes construction, replay, verification and agent skills. Python 3.11+ works for the local demo. Use Python 3.12 for the two real examples. Run the remaining commands from this directory with the environment active. Pick a fresh output directory for each run.

### Reproduce a real task

Run either example in a [disposable environment](./docs/security-and-trusted-inputs.md) with network access.
The CLI reads the bundled pair, downloads the pinned source, checks both hashes,
installs dependencies in a temporary environment and runs the upstream tests twice per state.

```bash
change2task demo --example towncrier
change2task demo --example django
```

Towncrier #603 exercises **4 target and 16 regression tests**.
Django #14765 exercises **1 target and 32 regression tests**. Add `-o my-run`
to keep a per-test report. To try a real case directly from the checkout, run
`bash scripts/quickstart.sh --example towncrier`. The [setup guide](./docs/dataset.md#replay-and-verify) covers package indexes and the pip fallback.

[Run the offline demo](./docs/getting-started.md#save-and-replay-the-demo) · [Replay a task](./docs/dataset.md#replay-and-verify) · [Verification rules](./docs/method.md#shared-gates)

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
detached Git worktree. Pass `--modern` and repeat `--fallback-modern` to check
[trusted revisions in order](./docs/getting-started.md#how-launch-chooses-the-inputs).
For other languages, supply
[`--target` and `--regression`](./docs/getting-started.md#how-launch-chooses-the-inputs).

A dry run prints the plan. A full run writes `case.json` and `outcome.json`
under `.change2task/`. An accepted outcome includes both the task patch and the restoration patch.

For a merged public GitHub PR, use `--pr` with a local checkout that contains
the merge and its parent. For example, set `TOWNCRIER_REPO` to the absolute path
of a [Towncrier](https://github.com/twisted/towncrier) checkout and install
its test dependencies. This offline example uses the merge commit for PR #603.
The command must create the directory that one of the tests reads. Declare
that output explicitly. Remove `--dry-run` to build the task.

```bash
merge=e3e73bd037ee214678d7cf7da4e7def40ac69d82
PYTHONPATH=src change2task launch "$merge" --repo "$TOWNCRIER_REPO" \
  --family feature_addition --modern "$merge" \
  --expected-output 'src/towncrier/test/test_create.py::TestCli::test_sections_all_with_paths=foo/frontend/newsfragments' \
  --dry-run
```

For a live PR lookup, replace the first `"$merge"` argument with `--pr 603`.
Use [`--github-cli`](./docs/getting-started.md#launch-a-merged-pr) if GitHub
rate-limits anonymous requests. This merge example infers 4 targets and 25
controls. The released pair uses a later commit with 4 targets and 16 controls.

**Build a batch.** From `curation/change2task`, create the pricing demo once.
If the demo already exists from the [batch guide](./docs/getting-started.md#batch-construction),
skip the first command.
The same change is reconstructed at two revisions. The first uses patch reversal,
the second uses code mapping. Each row gets its own outcome.

```bash
change2task demo -o .change2task/pricing-demo
change2task batch --manifest examples/batch.jsonl --dry-run
change2task batch --manifest examples/batch.jsonl -o .change2task/readme-batch
```

[Batch format and results](./docs/getting-started.md#batch-construction) · [Launch guide](./docs/getting-started.md#launch-from-a-commit) · [Python API](./docs/getting-started.md#python-api) · [Prepared cases](./docs/task-case-schema.md) · [Execution safety](./docs/security-and-trusted-inputs.md)

## <img src="./assets/icons/workflow.svg" width="32" alt="">How it works

Change2Task can build many tasks in one working environment. It first tries
**patch reversal**, then **code mapping** when the surrounding code has changed.
Add [`--agent`](./docs/provider-configuration.md) to enable **agent reconstruction**
if both local methods fail. All three routes share the same verification checks.

[RepoLaunch](https://github.com/microsoft/RepoLaunch/tree/main) can prepare the test environment. Change2Task uses the environment you provide to produce two patches. One recreates the task and the other restores the solution. [SWE-SessionSift](https://github.com/HarminChee/SWE-SessionSift/tree/main#environment-engineering-for-coding-agents) extends this approach to developer sessions and studies how agents use information across turns.

[Read the paper](https://arxiv.org/abs/2607.28591) · [Construction and verification](./docs/method.md)

## <img src="./assets/icons/dataset.svg" width="32" alt="">Dataset

[**Preview on Hugging Face**](https://huggingface.co/datasets/HarminChee/Change2Task/viewer/default/test) · [Download Parquet](https://huggingface.co/datasets/HarminChee/Change2Task/resolve/main/data/change2task-v1.parquet?download=true) · [JSONL by family](https://huggingface.co/datasets/HarminChee/Change2Task/tree/main/datasets/task_pairs)

Each of the [**900 pairs**](./datasets/) links a historical task to its reconstruction. The dataset
covers **252 repositories** across bug fixing, feature addition, test generation,
API migration and security repair.
The checkout includes all five JSONL files. To download them separately, use the installed CLI in a fresh directory.

```bash
change2task download-data
change2task inspect-data change2task-data --limit 3
```

Use `change2task download-data --source huggingface` to select the mirror. Both sources verify all files before creating `change2task-data/`.

To inspect the bundled files from the checkout, run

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
change2task replay --solver --data datasets --pair-id bug_fix::RQ2_VERIFIED_001 -o .change2task/challenge
change2task verify --data datasets --pair-id bug_fix::RQ2_VERIFIED_001 -o .change2task/check
```

`--solver` exports the paper's task statement and removes the selected test
module for Django and Towncrier. `verify` runs the checks in a separate copy.
[Two examples](./docs/dataset.md#replay-and-verify) include automatic environment
setup. Other embedded pairs require a local checkout and project dependencies. Use
`--pytest` for reviewed pytest selectors or supply trusted commands.

**860 pairs** include reconstructed patches. The other 40 provide upstream references under
their [original license terms](./datasets/THIRD_PARTY_NOTICES.md).

Use `change2task inspect-data datasets --audit --limit 0` to check the
[release inventory](./docs/method.md#what-you-can-reproduce) and locate pairs
that need selector or path review. For Test Generation, [score a submitted
test](./docs/dataset.md#score-a-generated-test) with `verify --generated-test`.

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

[**Change2Task: From Repository Changes to Executable Coding Agent Tasks and Environments**](https://arxiv.org/abs/2607.28591)<br>
Haomin Qi, Xingliang Wang, Xuanqi Gao, Baihui Sang, Xin Zhang, Minghua Ma, Pengfei Gao, Yu Kang, Qingwei Lin, Saravan Rajmohan, Dongmei Zhang and Qi Zhang<br>
*arXiv:2607.28591 · 2026*

<details>
<summary><strong>Copy BibTeX</strong></summary>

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
