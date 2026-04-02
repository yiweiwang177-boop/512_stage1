#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
VENV_DIR="${VENV_DIR:-${REPO_ROOT}/.venv}"
PYTHON_BIN="${PYTHON_BIN:-${VENV_DIR}/bin/python}"
CONFIG_PATH="${CONFIG_PATH:-${REPO_ROOT}/configs/stage1_512.example.json}"

export OCT_DATA_ROOT="${OCT_DATA_ROOT:-${REPO_ROOT}/data}"
export OCT_WEIGHTS_ROOT="${OCT_WEIGHTS_ROOT:-${REPO_ROOT}/weights}"
export OCT_OUTPUT_ROOT="${OCT_OUTPUT_ROOT:-${REPO_ROOT}/runs}"
export nnUNet_results="${OCT_WEIGHTS_ROOT}"
export nnUNet_raw="${OCT_OUTPUT_ROOT}/.runtime/nnunet_raw"
export nnUNet_preprocessed="${OCT_OUTPUT_ROOT}/.runtime/nnunet_preprocessed"

EXTRA_ARGS=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --config)
      [[ $# -ge 2 ]] || { echo "ERROR: --config requires a value" >&2; exit 1; }
      CONFIG_PATH="$2"
      shift 2
      ;;
    *)
      EXTRA_ARGS+=("$1")
      shift
      ;;
  esac
done

if [[ ! -x "${PYTHON_BIN}" ]]; then
  echo "python executable not found: ${PYTHON_BIN}" >&2
  echo "Run scripts/setup_stage12_env.sh first or set PYTHON_BIN." >&2
  exit 1
fi

if [[ ! -f "${CONFIG_PATH}" ]]; then
  echo "ERROR: config file not found: ${CONFIG_PATH}" >&2
  exit 1
fi

mkdir -p "${OCT_OUTPUT_ROOT}" "${nnUNet_raw}" "${nnUNet_preprocessed}"

echo "repo root: ${REPO_ROOT}"
echo "python bin: ${PYTHON_BIN}"
echo "config path: ${CONFIG_PATH}"
echo "data root: ${OCT_DATA_ROOT}"
echo "weights root: ${OCT_WEIGHTS_ROOT}"
echo "output root: ${OCT_OUTPUT_ROOT}"
echo "canonical handoff artifact per case: onh3d_case.json"

exec "${PYTHON_BIN}" "${REPO_ROOT}/run_stage1.py" --config "${CONFIG_PATH}" "${EXTRA_ARGS[@]}"
