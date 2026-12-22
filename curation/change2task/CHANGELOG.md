# Changelog

## Unreleased

- Package construction and verification together, including the agent skill.
- Run the demo with uvx or the temporary pip installer. Verify both distributions in CI.
- Download pinned SWE-bench-Live or Hugging Face task pairs and keep explicit legacy revisions.
- Support cached GitHub CLI lookups for merged PRs and a fresh pip environment if uv fails.

## 0.3.0

- Reproduce Towncrier #603 and Django #14765 with `demo --example`.
  Verify pinned inputs, exact selectors and repeated restoration behavior.
- Export a public challenge with `replay` or run checks with `verify`.
- Add `--version`, `doctor`, merged GitHub PR lookup and JSONL `batch` runs.
- Separate test failures from infrastructure errors, check restoration cleanliness,
  and record test counts and per-selector results for pinned suites.
- Separate construction and solver permissions in Test Generation. Preserve
  implementation paths containing `pytest`, `fsspec` or `msgspec`.
- Preserve final hunk whitespace, capture staged edits, reject failed agents
  and support ranked L3 rounds within the existing four-call budget.

- Move the public v1 corpus to [`datasets/`](./datasets/). The CLI can also
  read earlier checkouts and download snapshots from before the move.
- Launch directly from Git history, including first-parent merge diffs, Python
  test discovery, command overrides and a read-only plan.
- Bundle the skill with the Python package for Codex, Claude Code and Cursor.
- Expose the dataset downloader through the CLI and support `python -m change2task`.
- Reject pytest collection and usage errors as evidence of a reproduced bug.
- Add a runnable local demonstration, a data browser and a verified download
  script for the public v1 corpus.
- Support deterministic construction with `build-case --no-agent`.
- Preserve protected dot paths and non-ASCII file names in scope checks.
  Reject ambiguous check identifiers, incorrect check kinds and code mapping
  through symbolic links.
- Document replay, per-family verification inputs and patch availability.
  The five public task files are unchanged.

## 0.2.0 — 2026-10-09

- Promote Change2Task to a clean standalone repository root.
- Rename the legacy Python package to `change2task`.
- Add the paper workflow figure and redesign the public project README.
- Add an auto-discoverable Agent Skill, `AGENTS.md`, one-command Skill
  installation, and root-level Make targets.
- Remove inherited RepoLaunch implementation, examples, documentation, tests,
  publishing workflow, and package configuration from the branch tree.

## 0.1.0 — 2026-09-30

- Publish the canonical L1/L2/L3 Change2Task construction cascade.
- Include five task-family adapters and repeated H/C/R lifecycle validation.
- Add a provider-neutral L3 backend protocol with a Claude Code implementation.
- Add strict schema, validation, build commands, synthetic examples, and tests.
- Release 900 sanitized task-pair records with provenance, license inventory,
  privacy review, and complete checksums; evaluation outputs remain excluded.
- Exclude all experiment inputs, outputs, statistics, receipts, and run metadata.
