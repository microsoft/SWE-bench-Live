# Contributing to Change2Task

Change2Task welcomes bug fixes, task-family adapters, verifier improvements,
documentation, and reproducibility work.

## Development setup

Start at the SWE-bench-Live root with Python 3.11+ and Git. The standalone
package owns the CLI and shared verification code. The [evaluation modules](../../evaluation/change2task/README.md)
re-export that API. Keep these imports working when changing the package.

```bash
cd curation/change2task
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
```

From `curation/change2task`, run `make validate` or the individual commands
below. The tests exercise both construction and evaluation, including replay
and verification against a temporary Git repository.

```bash
python -m pytest -q
python -m ruff check .
python scripts/validate_public_dataset.py datasets
(cd datasets && shasum -a 256 -c CHECKSUMS.sha256)
```

On systems with GNU coreutils, `sha256sum -c CHECKSUMS.sha256` also works
inside `datasets/`. The inventory covers `datasets/README.md` as well as the
task files. Refresh the affected entry after an intentional edit.

Run `uv build` to build a source archive and a wheel from it. The
[Change2Task workflow](../../.github/workflows/change2task.yml) tests both
packages outside the checkout. Pushes to `pr-injector` and `main` and manual
runs also verify the two network examples.

## Change guidelines

- Preserve the L1 → L2 → bounded L3 escalation policy.
- Apply identical qualification, scope, fidelity, and lifecycle gates at every
  construction level.
- Treat infrastructure failures separately from task failures.
- Do not commit credentials, local paths, model transcripts, or evaluation
  results.
- Keep public task records task-only. Agent outcomes, telemetry, and statistics
  belong outside this repository.
- Update schemas, examples, documentation, tests, and checksums with any public
  data-format change.
- Respect source benchmark terms and upstream repository licenses.

## Pull requests

Keep changes focused and describe:

1. the behavior or contract being changed;
2. the validation performed;
3. any compatibility, provenance, privacy, or licensing impact.

Most contributions require agreeing to the
[Microsoft Contributor License Agreement](https://cla.microsoft.com).
This project follows the
[Microsoft Open Source Code of Conduct](CODE_OF_CONDUCT.md).
