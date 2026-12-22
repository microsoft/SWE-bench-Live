# Method

Change2Task accepts a normalized historical change and reconstructs an
executable task on a healthy modern revision of the same repository.

[Construction](../src/change2task/workflow/construction/) and
[verification](../../../evaluation/change2task/README.md) share a single CLI.
Follow the [installation guide](getting-started.md#install) and run examples
from `curation/change2task`. Both paths use the same
[lifecycle validator](../src/change2task/workflow/lifecycle.py).

## Escalation policy

1. **L1 Patch Reversal** reverse-applies the historical forward maintenance
   patch to the modern revision.
2. **L2 Code Mapping** maps unique historical post-change blocks to their
   pre-change forms. It skips pure insertions, deletions and import-only
   blocks. Each remaining edit needs one match, exact or after indentation
   adjustment. An ambiguous match or no eligible pair stops this route.
3. **L3 Agent Reconstruction** asks a pluggable construction agent to recreate
   the unresolved behavior. Failed gates produce structured feedback for the
   next attempt. The published protocol permits at most four L3 attempts.

L1 and L2 are deterministic. L3 is reached only after both deterministic
routes fail. With a [multi-candidate configuration](provider-configuration.md),
the builder runs gates 1 through 4 on each proposal and runs the lifecycle
on the highest-ranked qualifying candidate in each round.

## Shared gates

Before L1, the builder runs the target and regression checks on the frozen
commit at least twice. A failed preflight leaves an outcome with zero
construction attempts. All three routes share these gates.

1. clean patch application on the pinned modern commit;
2. `git diff --check`, basic reparsing, and optional qualification commands;
3. task-family scope enforcement and explicit allowed paths;
4. six-component source-to-modern fidelity;
5. repeated healthy/challenge/restored lifecycle validation.

The lifecycle contract is:

- target checks: pass on healthy, fail on challenge, pass on restored;
- regression checks: pass in all three states;
- repeated observations: stable result, test count, return code and timeout state.

The verifier reads pytest and unittest summaries before discarding console
output. Every selected test in a target group must fail on the challenge.
Collection errors, missing imports, fixture errors, empty runs, skips and
timeouts cannot verify a task. Counts must match across states. Keep normal
runner summaries enabled. For grouped checks, `expected_tests` can pin the
exact selectors reported by verbose pytest and unittest. Both real examples
use this check. The verifier checks the Git revision and diff after each
round and requires a clean restoration. In Towncrier, the CLI should create
`foo/frontend/newsfragments`. Only the reviewed target that lists that output
directory can use its absence as a failure signal on the challenge.

For other tools, use a focused probe that returns 0 on success, 1 only on a
behavioral mismatch and another code on infrastructure failure. An arbitrary
wrapper can hide an execution error. Test its error paths before relying on
its exit status.

An accepted construction records machine checks. Expert judgement of intent
and solver performance require separate evidence. Public pair verification
runs the behavioral checks on an existing patch without recalculating the
historical fidelity profile or rerunning a construction agent.

## Task families

- **Bug Fix:** reconstruct the historical defect.
- **Feature Addition:** remove or disable the requested capability.
- **Test Generation:** construct an implementation failure while evaluation is
  restricted to tests.
- **API Migration:** reintroduce the obsolete API usage.
- **Security Repair:** reconstruct the vulnerable behavior without weakening
  the oracle or adjacent safeguards.

## Fidelity

The fidelity gate compares the historical forward patch with the modern
restoration patch across changed files, hunks, changed lines, symbols, target
checks, and regression checks. It rejects underspecified or excessively broad
modern reconstructions.

The weights are 0.18, 0.20, 0.28, 0.10, 0.12 and 0.12 in that order. The
weighted score must reach 0.65. File, hunk and changed-line counts must
each retain at least half the source count. Lines may grow to 2.5 times
the source count and regression checks must retain at least one quarter.
See [the implementation](../src/change2task/workflow/fidelity.py).

For inferred Python checks, `launch` counts historical tests before matching
them to the modern checkout. It stops if a target loses its mapping.
Explicit commands define both sides of the comparison by default. Use
[a prepared case](task-case-schema.md) for independently recorded historical
IDs or grouped commands. Each distinct selector in `expected_tests` counts
once. A command with no declared selectors counts as one probe.

## What you can reproduce

| Question | Evidence available here |
| --- | --- |
| Can I build a task from a new change? | `launch` or `batch` with a provisioned environment, a trusted Git checkout and executable checks. L3 needs a configured agent. |
| Does an existing task exhibit the expected behavior? | `verify` applies a released patch and checks all three states. Django and Towncrier include automatic setup and reviewed solver views. |
| Can I evaluate a generated test? | `verify --generated-test` checks one reviewed Python test file against the challenge and hidden restoration after lifecycle verification. |
| Which quantities can I count in the release? | `inspect-data --audit` reports repository identifiers, pinned revisions, patch coverage and records needing review. |

Run this from the package root. It reads metadata without executing any
commands from the corpus.

```bash
change2task inspect-data datasets --audit --limit 0
```

The public v1 release contains 900 pairs. Of these, 860 embed reconstructed
patches and 597 include the historical solution patch. For 195 embedded
pairs at least one selector group is empty. Use the [family-specific
verification inputs](dataset.md#use-a-modern-task). The audit also flags
duplicate selectors, target and regression overlap and edits to protected
paths. Review those records before running checks. The audit leaves the
released records and path policy intact.

A repository slug identifies an upstream project. A modern revision is a
distinct `(slug, base_commit)` pair. The same revision can serve several
families. Measuring image reuse requires the build log and environment
configuration. The CLI reuses a provisioned environment across worktrees.
Use a disposable container or VM for isolation, including security probes.

An accepted run records executable evidence for a candidate. Reproducing
the study's selection rates, semantic decisions, agent comparisons and
resource costs also requires the candidate lists, review labels, run logs
and build measurements. These records and private repositories are outside
the public pair release. The public L3 budget is four attempts. The second
private deployment's ten-attempt policy applies to that study only.
