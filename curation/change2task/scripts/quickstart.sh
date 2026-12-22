#!/usr/bin/env bash
# Run a demo using the local checkout and pip's configured package index.
set -euo pipefail

root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
python_bin=${PYTHON:-python3.12}
if [[ -z ${PYTHON:-} ]] && ! command -v "$python_bin" >/dev/null; then
  python_bin=python3
fi
"$python_bin" -c 'import sys
if sys.version_info < (3, 11):
    sys.exit("Change2Task needs Python 3.11+. Set PYTHON to a Python 3.12 executable.")'

work=$(mktemp -d "${TMPDIR:-/tmp}/change2task-demo.XXXXXXXX")
trap 'rm -rf -- "$work"' EXIT
"$python_bin" -m venv "$work/env"
"$work/env/bin/python" -m pip install --quiet "$root"
CHANGE2TASK_INSTALLER="${CHANGE2TASK_INSTALLER:-pip}" "$work/env/bin/change2task" demo "$@"
