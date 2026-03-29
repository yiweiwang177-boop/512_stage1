#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
VENV_DIR="${VENV_DIR:-${REPO_ROOT}/.venv}"
RUNTIME_DIR="${REPO_ROOT}/.runtime"

export OCT_DATA_ROOT="${OCT_DATA_ROOT:-${REPO_ROOT}/data}"
export OCT_WEIGHTS_ROOT="${OCT_WEIGHTS_ROOT:-${REPO_ROOT}/weights}"
export OCT_OUTPUT_ROOT="${OCT_OUTPUT_ROOT:-${REPO_ROOT}/runs}"

mkdir -p "${RUNTIME_DIR}" "${OCT_OUTPUT_ROOT}"

if [[ ! -d "${VENV_DIR}" ]]; then
  python3 -m venv "${VENV_DIR}"
fi

# shellcheck disable=SC1091
source "${VENV_DIR}/bin/activate"

python -m pip install --upgrade pip setuptools wheel
python -m pip install -r "${REPO_ROOT}/requirements.txt"

echo "repo root: ${REPO_ROOT}"
echo "data root: ${OCT_DATA_ROOT}"
echo "weights root: ${OCT_WEIGHTS_ROOT}"
echo "output root: ${OCT_OUTPUT_ROOT}"

if [[ ! -d "${OCT_DATA_ROOT}" ]]; then
  echo "ERROR: OCT_DATA_ROOT does not exist: ${OCT_DATA_ROOT}" >&2
  exit 1
fi

if [[ ! -d "${OCT_WEIGHTS_ROOT}" ]]; then
  echo "ERROR: OCT_WEIGHTS_ROOT does not exist: ${OCT_WEIGHTS_ROOT}" >&2
  exit 1
fi

python - <<'PY'
import sys

try:
    import torch
except Exception as exc:  # pragma: no cover
    raise SystemExit(f"ERROR: failed to import torch: {exc}")

print(f"python: {sys.version.split()[0]}")
print(f"torch: {torch.__version__}")
print(f"cuda_available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"cuda_device_count: {torch.cuda.device_count()}")
    print(f"cuda_device_name: {torch.cuda.get_device_name(0)}")
PY
