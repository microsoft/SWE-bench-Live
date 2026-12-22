<p align="center">
  <a href="http://swe-bench-live.github.io">
    <img src="assets/banner.png" style="height: 10em" alt="swe-bench-live" />
  </a>
</p>

<p align="center">
  <em>A brand-new, continuously updated SWE-bench-like dataset powered by an automated curation pipeline.</em>
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2505.23419">
        <img alt="paper" src="https://img.shields.io/badge/ArXiv-%23B31B1B?style=for-the-badge&logo=arXiv">
  </a>
  <a href="./LICENSE">
        <img alt="License" src="https://img.shields.io/github/license/SWE-bench/SWE-bench?style=for-the-badge">
  </a>
  <a href="https://swe-bench-live.github.io">
        <img alt="Leaderboard" src="https://img.shields.io/badge/leaderboard-%F0%9F%8F%86-1?style=for-the-badge">
  </a>
  <a href="https://huggingface.co/collections/SWE-bench-Live/swe-bench-live">
        <img alt="dataset" src="https://img.shields.io/badge/Dataset-HF-FFD21E.svg?style=for-the-badge&logo=huggingface&logoColor=FFD21E">
  </a>
</p>

---

SWE-bench-Live is the **first automatically-updating, multi-language and multi-os** SWE task set designed for agentic benchmarking and training. This repository provides:
1. The **evaluation script** to evaluate the prediction patches of your agent on our public huggingface datasets: _SWE-bench-Live/SWE-bench-Live (Python)_, _SWE-bench-Live/MultiLang_ and _SWE-bench-Live/Windows_. 
2. The **task-creation source code** for you to create your customized SWE tasks for large-scale agentic RFT/RL, each paired with an executable docker sandbox.

## 📰 News
- **21/Dec/2026**: [Change2Task](./curation/change2task/README.md) turns merged pull requests into executable coding tasks on maintained revisions. [Try the demo](#try-change2task) · [Browse 900 task pairs](https://huggingface.co/datasets/HarminChee/Change2Task) · [Paper](https://arxiv.org/abs/2607.28591)
- **25/Sep/2026**: Congratulations! Our second paper RepoLaunch ([arxiv:2603.05026](https://arxiv.org/abs/2603.05026)) is accepted as a poster paper by **NeurIPS 2026 Main Conference**!
- **21/Aug/2026**: Today, [SWE-bench-Live/MultiLang](https://huggingface.co/datasets/SWE-bench-Live/MultiLang) has grown to 1077 task instances, covering 431 repositories and 8 languages, with each language split containing more than 100 instances! [SWE-bench-Live/Windows](https://huggingface.co/datasets/SWE-bench-Live/Windows) has grown to 66 instances covering 48 repos and 9 languages. For this update we take an improved strategy suggested by RepoLaunch's users to build&test the repos: only one commit for each repo is selected for RepoLaunch to build&test; after RepoLaunch completes that commit, other commits of the same repo in the dataset is git-checked out directly from the built image, and the RepoLaunch extracted commands and parsers are re-used. This method achieves >=98% success with 82% savings on LM API cost and 78% savings on Docker image storage space when creating execution environments for 856 GitHub issues from 93 repos. See [Development.md](./Development.md#execution-environment-setup-with-repolaunch).
<details>
<summary>Older news</summary>

- **08/Mar/2026**: SWE-bench-Live/Windows has been released along with the leaderboard, evaluating LLM's ability to resolve Windows-specific implementation and take actions in powershell. Newest paper on the multi-language and multi-os SWE task sets is available at [RepoLaunch: Automating Build and Management of Code Repositories across Languages and Platforms](https://arxiv.org/abs/2603.05026).
- **01/Jan/2026**: SWE-bench-Live/Multi-Language with the leaderboard has been released. Merged into main. Supported languages: C/C++, C#, Java, TS/JS, Go, Rust. For old source code SWE-bench-Live/SWE-bench-Live (Python-only, the NIPS paper version), refer to [python-only branch](https://github.com/microsoft/SWE-bench-Live/tree/python-only).
- **17/Sep/2025**: Dataset updated (through 08/2025)! We’ve finalized the update process for huggingface dataset SWE-bench-Live/SWE-bench-Live (Python tasks): **Each month, we will add 50 newly verified, high-quality issues to the dataset test split**. The `lite` and `verified` splits will remain frozen, ensuring fair leaderboard comparisons and keeping evaluation costs manageable. To access all the latest issues, please refer to the `full` split!

</details>

## 🚀 Set Up

### SWE-bench-Live benchmark setup

The following steps install the benchmark evaluator and the benchmark creator (including [RepoLaunch](https://github.com/microsoft/RepoLaunch)).

#### Pre-installation 
- Git
- Python=3.12
- Docker

#### Dependency installation
```bash
git clone https://github.com/microsoft/SWE-bench-Live --recursive
cd SWE-bench-Live
pip install -e . ./launch/
```

Test your installation by running:
```bash
python -m evaluation.evaluation \
    --dataset SWE-bench-Live/MultiLang \
    --instance_ids rsyslog__rsyslog-6047 \
    --platform linux \
    --patch_dir gold \
    --output_dir logs/test \
    --workers 1 \
    --overwrite 1
```

### ![New](https://img.shields.io/badge/NEW-orange) Try Change2Task

With Git and [uv](https://docs.astral.sh/uv/), run a local example on Linux, macOS or WSL. The first run downloads the CLI. The example needs no Docker, API key or model.

```bash
pip install uv
uvx --python 3.12 --from 'git+https://github.com/microsoft/SWE-bench-Live.git@pr-injector#subdirectory=curation/change2task' change2task demo
```

The demo recreates a pricing bug, checks that its test fails, then restores the fix. From a local checkout, run `bash curation/change2task/scripts/quickstart.sh` to use Python and pip instead of uv. [Install the CLI](./curation/change2task/README.md#install-the-cli) to build tasks from your own Git history.

## 🚥 Evaluation

### Evaluation Protocol
SWE-bench-Live evaluation strictly follows the original [`SWE-bench`](https://github.com/swe-bench/SWE-bench) protocol:

1. During a rollout, the agent may access only the `problem_statement` field of the Hugging Face dataset and the docker image of the task instance. It must not access any other fields, such as `hint`, `FAIL_TO_PASS`, or `test_patch`. The `test_patch` must not be applied to the repository before or during the rollout. The agent must perform a single rollout based solely on the `problem_statement` on the docker container started from the image of the task instance.
2. Prompts, skills, and workflow instructions provided to the agent must not contain solutions specific to any task instance. They may contain only general instructions for the entire benchmark or, at most, for a specific repository. The agent must not use results from the ground-truth evaluation script to refine its solution. The agent must not access future commits and PRs published after the target issue to be resolved, and must not access oracle solution & test patches by git operations or searching on the target GitHub repo / Huggingface benchmark dataset on the Internet.

Compliant prompts should follow the [SWE-agent prompt](https://github.com/SWE-agent/SWE-agent/blob/a1193dd8fd84eb3e2cd6b0ecbd0bed1cdbb84993/config/default.yaml) and the [OpenHands prompt](https://github.com/OpenHands/benchmarks/blob/701700e6cad1f6309f456213a974544644bda0f4/benchmarks/swtbench/prompts/default.j2), which contain only the problem statement and general workflow instructions.

When submitting results to our [submissions repository](https://github.com/SWE-bench-Live/submission), you must include your agent's raw rollout trajectories so that the maintainers can verify compliance with the SWE-bench protocol. A trajectory consists of the complete sequence of inputs to and outputs from your agent across all rollout rounds for a given task instance, including the initial prompt provided to the agent. Please follow this [SWE-agent compliant trajectory example](https://github.com/SWE-bench-Live/submission/blob/main/submissions/multilang/all_languages/sweagent/gpt-5.5-medium/oxc-project__oxc-21092/trajectory.txt) when submitting your result. If your organization's policies prohibit sharing the complete set of trajectories, you must provide **at least 10** representative samples for verification. There is a checklist when submitting a PR to help you check whether you meet the protocol requirements again.

### Guide on running your model/agent on SWE-bench-Live
Please refer to [evaluation/README.md](./evaluation/README.md)

## ⬆️ Submit your results

Thank you for your interest in submitting the success rate of your agent/model to SWE-bench-Live! We coordinate results submission via Pull Requests, see [SWE-bench-Live/submissions](https://github.com/swe-bench-live/submission) for instructions.

## 🐳 Development

If you would like to create your own SWE task instances with executable sandboxes from native GitHub issues, please follow [Development.md](./Development.md).

### Dataset Curation from Real-World GitHub Issues

In SWE-bench-Live, we propose an automated pipeline for curating SWE-bench-like dataset.

<p align="center">
  <img src="assets/overview.png" alt="SWE-bench-Live Curation Pipeline" style="width: 100%; max-width: 800px;" />
  <br>
  <em>SWE-bench-Live Curation Pipeline</em>
</p>

### RepoLaunch

We addresses the bottleneck of setting up execution environments by automating the process through an LLM-based agentic tool – [RepoLaunch](https://github.com/microsoft/RepoLaunch). It can deliver a testable containerized environment for any given GitHub repository, thereby enabling test-based evaluation in SWE-bench-Live. 

### Change2Task: Creating Tasks by Reversing Historical Changes

[Change2Task](./curation/change2task/README.md) uses the history of a working repository to create tasks for coding agents. A merged PR supplies the intended behavior. Multiple tasks can share the same maintained revision and test environment.

1. **Reconstruct the task.** Check the healthy revision, then try patch reversal and code mapping. Enable agent reconstruction with `--agent` if both candidates fail verification.
2. **Verify the behavior.** Target tests must pass on the healthy revision, fail on the task and pass again after restoration. Regression tests must pass throughout.
3. **Use the result.** Replay a published pair or [export a solver workspace](./evaluation/change2task/README.md#replay-and-verify-a-published-task) for Django or Towncrier. Keep the tests and restoration patch with the evaluator.

<p align="center">
  <a name="environment-engineering-for-coding-agents"></a>
  <strong>Environment Engineering for Coding&nbsp;Agents</strong> <sub>·&nbsp;Part&nbsp;2&nbsp;of&nbsp;3</sub>
</p>

<p align="center">
  <a href="https://github.com/microsoft/RepoLaunch/tree/main"><img width="32%" src="./assets/repolaunch.svg" alt="Part 1 · RepoLaunch. Set up dependencies, build the project, and run its tests."></a>
  <a href="./curation/change2task/README.md#how-it-works"><img width="32%" src="./assets/change2task.svg" alt="Part 2 · Change2Task · You are here. Turn merged pull requests into executable tasks with patches."></a>
  <a href="https://github.com/HarminChee/SWE-SessionSift/tree/main#environment-engineering-for-coding-agents"><img width="32%" src="./assets/swe-sessionsift.svg" alt="Part 3 · SWE-SessionSift. Build tasks from real sessions and study agent performance."></a>
</p>

[Launch from Git](./curation/change2task/README.md#launch-from-git) · [Batch construction](./curation/change2task/docs/getting-started.md#batch-construction) · [Replay and verify](./evaluation/change2task/README.md) · [Public dataset](https://huggingface.co/datasets/HarminChee/Change2Task)

### Collaboration

We welcome external collaborators to help us create more SWE tasks each month, and improve the curation and RepoLaunch source code. Please feel free to raise issues, open discussions and contribute pull requests to this repository and to the [RepoLaunch](https://github.com/microsoft/RepoLaunch) repository to help us improve.


## 📚 Citation

If you refer to the SWE task creation pipeline of SWE-bench-Live, or SWE-bench-Live/SWE-bench-Live (Python only tasks), please cite

```bibtex

@article{zhang2025swebenchgoeslive,
  title={SWE-bench Goes Live!},
  author={Linghao Zhang and Shilin He and Chaoyun Zhang and Yu Kang and Bowen Li and Chengxing Xie and Junhao Wang and Maoquan Wang and Yufan Huang and Shengyu Fu and Elsie Nallipogu and Qingwei Lin and Yingnong Dang and Saravan Rajmohan and Dongmei Zhang},
  journal={Advances in Neural Information Processing Systems},
  volume={38},
  year={2025}
}

```

If you refer to the automated build and test tool _RepoLaunch_, SWE benchmarking/training/RFT/RL environment build, SWE-bench-Live/Multi-Language or SWE-bench-Live/Windows, please cite

```bibtex
@article{li2026repolaunch,
  title={RepoLaunch: Automating Build and Management of Code Repositories across Languages and Platforms},
  author={Kenan Li and Rongzhi Li and Linghao Zhang and Qirui Jin and Liao Zhu and Xiaosong Huang and Geng Zhang and Yikai Zhang and Shilin He and Chengxing Xie and Xin Zhang and Zijian Jin and Bowen Li and Chaoyun Zhang and Yu Kang and Yufan Huang and Elsie Nallipogu and Saravan Rajmohan and Qingwei Lin and Dongmei Zhang},
  journal={arXiv preprint arXiv:2603.05026},
  year={2026}
}
```

If you refer to the SWE task creation method Change2Task, which creates tasks by reversing historical changes in a working repository, or its dataset, please cite

```bibtex
@article{qi2026change2task,
  title={{Change2Task}: From Repository Changes to Executable Coding Agent Tasks and Environments},
  author={Haomin Qi and Xingliang Wang and Xuanqi Gao and Baihui Sang and Xin Zhang and Minghua Ma and Pengfei Gao and Yu Kang and Qingwei Lin and Saravan Rajmohan and Dongmei Zhang and Qi Zhang},
  journal={arXiv preprint arXiv:2607.28591},
  year={2026},
  url={https://arxiv.org/abs/2607.28591}
}
```


## Contributing

This project welcomes contributions and suggestions.  Most contributions require you to agree to a
Contributor License Agreement (CLA) declaring that you have the right to, and actually do, grant us
the rights to use your contribution. For details, visit https://cla.opensource.microsoft.com.

When you submit a pull request, a CLA bot will automatically determine whether you need to provide
a CLA and decorate the PR appropriately (e.g., status check, comment). Simply follow the instructions
provided by the bot. You will only need to do this once across all repos using our CLA.

This project has adopted the [Microsoft Open Source Code of Conduct](https://opensource.microsoft.com/codeofconduct/).
For more information see the [Code of Conduct FAQ](https://opensource.microsoft.com/codeofconduct/faq/) or
contact [opencode@microsoft.com](mailto:opencode@microsoft.com) with any additional questions or comments.

## Trademarks

This project may contain trademarks or logos for projects, products, or services. Authorized use of Microsoft 
trademarks or logos is subject to and must follow 
[Microsoft's Trademark & Brand Guidelines](https://www.microsoft.com/en-us/legal/intellectualproperty/trademarks/usage/general).
Use of Microsoft trademarks or logos in modified versions of this project must not cause confusion or imply Microsoft sponsorship.
Any use of third-party trademarks or logos are subject to those third-party's policies.
