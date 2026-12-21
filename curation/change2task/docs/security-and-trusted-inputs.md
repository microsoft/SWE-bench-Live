# Security and trusted inputs

Change2Task executes repository code and commands declared by `TaskCase`.
Run it only in a disposable, access-controlled environment. The
[construction](getting-started.md#install) and [evaluation](../../../evaluation/change2task/README.md)
guides both run the CLI from `curation/change2task`. Use `--repo` to select
a trusted target checkout for `launch`, `replay` or `verify`. For `build-case`,
use `--repository-cache`.

## Trust boundaries

- Treat `TaskCase` JSON as trusted executable input.
- Treat repository files, commit messages, issue text, and tool output as
  untrusted data.
- Do not expose production credentials to the construction worktree.
- Prefer argument-array commands; enable shell execution only when necessary.
- Pin the repository and modern commit before construction.

## Public examples and batches

`replay` exports a challenge without the Git history or a restoration patch.
The export still contains the project's own files and tests. Review these
before exposing them to a solver. `verify` with explicit commands, `launch`,
and `batch` run trusted local tools with the caller's environment. Use a
disposable environment without credentials. Review every manifest line.
By default, PR lookup reads public metadata anonymously. The optional
`--github-cli` flag uses the GitHub CLI login and cache. Task subprocesses
drop inherited `GH_TOKEN` and `GITHUB_TOKEN` values. Use a separate clean
account or container to keep local credential stores out of reach.

The two named examples verify pinned source and family file digests. They
install project dependencies in a temporary environment. Their test processes
use a fresh home directory and an explicit environment. Source and dependency
installation still require trust in upstream projects and the package index.

## Stored artifacts

Task and restoration patches are required method outputs. Raw prompts, model
responses, stdout, and stderr may contain source code or secrets and are not
stored by default. Enabling `CHANGE2TASK_CAPTURE_AGENT_IO` or
`CHANGE2TASK_CAPTURE_COMMAND_OUTPUT` is an explicit privacy decision.
Environment-variable values attached to checks are redacted before the case is
written to the construction ledger.

The default output directory for these examples is
`curation/change2task/.change2task/`. Keep run files separate from the
public corpus in [`datasets/`](../datasets/). Do not commit run files
or publish them without a separate review.

## Agent execution

The bundled Claude Code backend defaults to `acceptEdits` inside a case-specific
detached Git worktree. Fully bypassing permission checks requires explicit
configuration. In either mode, the checkout must itself be sandboxed; worktree
isolation is not a substitute for operating-system or container isolation.
