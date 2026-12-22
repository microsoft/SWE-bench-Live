# L3 provider configuration

The public release defines a small `ConstructionAgentBackend` protocol. The
included `ClaudeCodeBackend` runs an installed Claude Code CLI inside the
isolated construction worktree.

Follow the [installation guide](getting-started.md#install) and run the CLI
from `curation/change2task`. Change2Task reads `.env` from the current working
directory. Use [`.env.example`](../.env.example) as a template for
`curation/change2task/.env` or set `CHANGE2TASK_*` environment variables.
The default run directory is `curation/change2task/.change2task/`.

```dotenv
CHANGE2TASK_L3_MODEL=claude-opus-4.8
CHANGE2TASK_L3_EXECUTABLE=claude
CHANGE2TASK_L3_PERMISSION_MODE=acceptEdits
CHANGE2TASK_L3_TIMEOUT_SECONDS=1800
CHANGE2TASK_L3_MAX_ATTEMPTS=4
CHANGE2TASK_L3_CANDIDATES_PER_ROUND=1
```

Run `change2task doctor --agent` to check for the executable. `launch` and
`batch` require `--agent` to call a provider. The prepared-case command
`build-case` uses L3 by default. Pass `--no-agent` to disable it.

To compare two proposals per round, set `CHANGE2TASK_L3_CANDIDATES_PER_ROUND=2`.
The four-call budget then allows two full rounds. The last round uses the
remaining calls. Each proposal starts from a clean tree. After qualification,
scope and fidelity checks, higher fidelity wins. Fewer changed lines and then
generation order break ties. The best candidate runs the full lifecycle.
Other qualified proposals have status `generated` and no lifecycle. Use
`accepted_attempt_id` to locate the winning attempt in the ledger. A failed
agent process cannot supply a winning patch.

An optional `CHANGE2TASK_L3_PROVIDER_BASE_URL` is passed to Claude Code as
`ANTHROPIC_BASE_URL`. Authentication remains the responsibility of the CLI or
the caller's environment. This project does not read keychains, ship tokens, or
contain organization-specific routes.

The default permission mode is `acceptEdits`. `bypassPermissions` must be an
explicit configuration choice and should be used only inside a disposable,
access-controlled sandbox.

To use another coding agent, implement `ConstructionAgentBackend.run(...)` and
pass the backend to `CaseBuilder`. The backend must either edit the supplied
worktree or return an applicable unified diff.

Record the exact model and backend used when publishing derived datasets.
