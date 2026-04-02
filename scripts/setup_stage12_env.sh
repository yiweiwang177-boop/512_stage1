#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
VENV_DIR="${VENV_DIR:-${REPO_ROOT}/.venv}"
PYTHON_BIN="${PYTHON_BIN:-python3}"

echo "repo root: ${REPO_ROOT}"
echo "venv dir: ${VENV_DIR}"
echo "python bin: ${PYTHON_BIN}"

if ! command -v "${PYTHON_BIN}" >/dev/null 2>&1; then
  echo "ERROR: python executable not found: ${PYTHON_BIN}" >&2
  exit 1
fi

if [[ ! -d "${VENV_DIR}" ]]; then
  echo "creating virtual environment..."
  "${PYTHON_BIN}" -m venv "${VENV_DIR}"
else
  echo "reusing existing virtual environment"
fi

# shellcheck disable=SC1091
source "${VENV_DIR}/bin/activate"

echo "upgrading pip/setuptools/wheel..."
python -m pip install --upgrade pip setuptools wheel

echo "installing Stage1/2 runtime dependencies..."
python -m pip install -r "${REPO_ROOT}/requirements.txt"

echo "installing repo in editable mode..."
python -m pip install -e "${REPO_ROOT}"

echo "verifying imports..."
python - <<'PY'
import sys

modules = [
    ("numpy", "numpy"),
    ("pydicom", "pydicom"),
    ("matplotlib", "matplotlib"),
    ("openpyxl", "openpyxl"),
    ("torch", "torch"),
    ("nnunetv2", "nnunetv2"),
    ("oct_onh", "oct_onh"),
]

for module_name, label in modules:
    try:
        module = __import__(module_name)
    except Exception as exc:  # pragma: no cover
        raise SystemExit(f"ERROR: failed to import {label}: {exc}")
    version = getattr(module, "__version__", "n/a")
    print(f"{label}: {version}")

print(f"python: {sys.version.split()[0]}")
print("stage1/2 environment setup complete")
PY
