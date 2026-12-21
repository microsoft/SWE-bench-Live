# Method

Change2Task accepts a normalized historical change and reconstructs an
executable task on a healthy modern revision of the same repository.

[Construction](../src/change2task/workflow/construction/) and
[verification](../../../evaluation/change2task/README.md) share a single CLI.
Follow the [installation guide](getting-started.md#install) and run examples
from `curation/change2task`. Both paths use the same
[lifecycle validator](../../../evaluation/change2task/workflow/lifecycle.py).

## Escalation policy

1. **L1 Patch Reversal** reverse-applies the historical forward maintenance
   patch to the modern revision.
2. **L2 Code Mapping** maps unique historical post-change blocks to their
   pre-change forms. Ambiguous mappings and pure additions/deletions fail
   explicitly.
3. **L3 Agent Reconstruction** asks a pluggable construction agent to recreate
   the unresolved behavior. Failed gates produce structured feedback for the
   next attempt. The published protocol permits at most four L3 attempts.

L1 and L2 are deterministic. L3 is reached only after both deterministic
routes fail. With a [multi-candidate configuration](provider-configuration.md),
the builder runs gates 1 through 4 on each proposal and runs the lifecycle
on the highest-ranked qualifying candidate in each round.

## Shared gates

Every accepted candidate passes the same gates.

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
use this check. The verifier also checks for a clean restoration.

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
