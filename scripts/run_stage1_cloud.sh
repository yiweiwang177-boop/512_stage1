#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
VENV_DIR="${VENV_DIR:-${REPO_ROOT}/.venv}"
PYTHON_BIN="${PYTHON_BIN:-${VENV_DIR}/bin/python}"

export OCT_DATA_ROOT="${OCT_DATA_ROOT:-${REPO_ROOT}/data}"
export OCT_WEIGHTS_ROOT="${OCT_WEIGHTS_ROOT:-${REPO_ROOT}/weights}"
export OCT_OUTPUT_ROOT="${OCT_OUTPUT_ROOT:-${REPO_ROOT}/runs}"
NNUNET_RESULTS_ROOT="${OCT_WEIGHTS_ROOT}"
NNUNET_RUNTIME_ROOT="${OCT_OUTPUT_ROOT}/.runtime"
NNUNET_RAW_ROOT="${NNUNET_RUNTIME_ROOT}/nnunet_raw"
NNUNET_PREPROCESSED_ROOT="${NNUNET_RUNTIME_ROOT}/nnunet_preprocessed"
export nnUNet_results="${NNUNET_RESULTS_ROOT}"
export nnUNet_raw="${NNUNET_RAW_ROOT}"
export nnUNet_preprocessed="${NNUNET_PREPROCESSED_ROOT}"

EXCEL_FILE_ARGS=()
EXCEL_DIR=""
OUTPUT_ROOT="${OCT_OUTPUT_ROOT}"
CONFIG_PATH=""
FORCE=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --excel-file)
      [[ $# -ge 2 ]] || { echo "ERROR: --excel-file requires a value" >&2; exit 1; }
      EXCEL_FILE_ARGS+=("--excel-file" "$2")
      shift 2
      ;;
    --excel-dir)
      [[ $# -ge 2 ]] || { echo "ERROR: --excel-dir requires a value" >&2; exit 1; }
      EXCEL_DIR="$2"
      shift 2
      ;;
    --output-root)
      [[ $# -ge 2 ]] || { echo "ERROR: --output-root requires a value" >&2; exit 1; }
      OUTPUT_ROOT="$2"
      shift 2
      ;;
    --config)
      [[ $# -ge 2 ]] || { echo "ERROR: --config requires a value" >&2; exit 1; }
      CONFIG_PATH="$2"
      shift 2
      ;;
    --force)
      FORCE=1
      shift
      ;;
    *)
      echo "ERROR: unknown argument: $1" >&2
      exit 1
      ;;
  esac
done

if [[ ${#EXCEL_FILE_ARGS[@]} -eq 0 && -z "${EXCEL_DIR}" ]]; then
  echo "ERROR: provide at least one --excel-file or one --excel-dir" >&2
  exit 1
fi

if [[ ! -x "${PYTHON_BIN}" ]]; then
  echo "ERROR: python executable not found: ${PYTHON_BIN}" >&2
  exit 1
fi

if [[ ! -d "${OCT_DATA_ROOT}" ]]; then
  echo "ERROR: OCT_DATA_ROOT does not exist: ${OCT_DATA_ROOT}" >&2
  exit 1
fi

if [[ ! -d "${OCT_WEIGHTS_ROOT}" ]]; then
  echo "ERROR: OCT_WEIGHTS_ROOT does not exist: ${OCT_WEIGHTS_ROOT}" >&2
  exit 1
fi

mkdir -p "${OUTPUT_ROOT}" "${NNUNET_RAW_ROOT}" "${NNUNET_PREPROCESSED_ROOT}"

CMD=(
  "${PYTHON_BIN}" "${REPO_ROOT}/run_stage1.py"
  "--group-root" "${OCT_DATA_ROOT}"
  "--nnunet-results-root" "${OCT_WEIGHTS_ROOT}"
  "--stage1-root-template" "${OUTPUT_ROOT}/stage1/{case_id}"
  "--stage2-root-template" "${OUTPUT_ROOT}/stage2/{case_id}"
)

if [[ -n "${CONFIG_PATH}" ]]; then
  CMD+=("--config" "${CONFIG_PATH}")
fi

if [[ -n "${EXCEL_DIR}" ]]; then
  CMD+=("--excel-dir" "${EXCEL_DIR}")
fi

if [[ ${#EXCEL_FILE_ARGS[@]} -gt 0 ]]; then
  CMD+=("${EXCEL_FILE_ARGS[@]}")
fi

if [[ ${FORCE} -eq 1 ]]; then
  CMD+=("--force")
fi

echo "repo root: ${REPO_ROOT}"
echo "data root: ${OCT_DATA_ROOT}"
echo "weights root: ${OCT_WEIGHTS_ROOT}"
echo "nnUNet results root: ${NNUNET_RESULTS_ROOT}"
echo "output root: ${OUTPUT_ROOT}"
echo "nnUNet_raw: ${nnUNet_raw}"
echo "nnUNet_preprocessed: ${nnUNet_preprocessed}"
echo "nnUNet_results: ${nnUNet_results}"
exec "${CMD[@]}"
