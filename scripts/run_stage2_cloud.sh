#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
VENV_DIR="${VENV_DIR:-${REPO_ROOT}/.venv}"
PYTHON_BIN="${PYTHON_BIN:-${VENV_DIR}/bin/python}"

export OCT_OUTPUT_ROOT="${OCT_OUTPUT_ROOT:-${REPO_ROOT}/runs}"
export OCT_WEIGHTS_ROOT="${OCT_WEIGHTS_ROOT:-${REPO_ROOT}/weights}"
NNUNET_RESULTS_ROOT="${OCT_WEIGHTS_ROOT}"
NNUNET_RUNTIME_ROOT="${OCT_OUTPUT_ROOT}/.runtime"
NNUNET_RAW_ROOT="${NNUNET_RUNTIME_ROOT}/nnunet_raw"
NNUNET_PREPROCESSED_ROOT="${NNUNET_RUNTIME_ROOT}/nnunet_preprocessed"
export nnUNet_results="${NNUNET_RESULTS_ROOT}"
export nnUNet_raw="${NNUNET_RAW_ROOT}"
export nnUNet_preprocessed="${NNUNET_PREPROCESSED_ROOT}"

CASE_ROOT=""
STAGE1_ROOT=""
OUTPUT_ROOT="${OCT_OUTPUT_ROOT}"
REVIEW_BUNDLE_DIR=""
CONFIG_PATH=""
FORCE=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --case-root)
      [[ $# -ge 2 ]] || { echo "ERROR: --case-root requires a value" >&2; exit 1; }
      CASE_ROOT="$2"
      shift 2
      ;;
    --stage1-root)
      [[ $# -ge 2 ]] || { echo "ERROR: --stage1-root requires a value" >&2; exit 1; }
      STAGE1_ROOT="$2"
      shift 2
      ;;
    --output-root)
      [[ $# -ge 2 ]] || { echo "ERROR: --output-root requires a value" >&2; exit 1; }
      OUTPUT_ROOT="$2"
      shift 2
      ;;
    --review-bundle-dir)
      [[ $# -ge 2 ]] || { echo "ERROR: --review-bundle-dir requires a value" >&2; exit 1; }
      REVIEW_BUNDLE_DIR="$2"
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

if [[ -z "${CASE_ROOT}" && -z "${STAGE1_ROOT}" ]]; then
  echo "ERROR: provide --case-root or --stage1-root" >&2
  exit 1
fi

if [[ ! -x "${PYTHON_BIN}" ]]; then
  echo "ERROR: python executable not found: ${PYTHON_BIN}" >&2
  exit 1
fi

if [[ -n "${CASE_ROOT}" ]]; then
  STAGE1_ROOT="${CASE_ROOT}"
fi

STAGE1_ROOT="$(cd "${STAGE1_ROOT}" && pwd)"
CASE_ID="$(basename "${STAGE1_ROOT}")"
STAGE2_ROOT="${OUTPUT_ROOT}/stage2/${CASE_ID}"

mkdir -p "${STAGE2_ROOT}" "${NNUNET_RAW_ROOT}" "${NNUNET_PREPROCESSED_ROOT}"

CMD=(
  "${PYTHON_BIN}" "${REPO_ROOT}/run_stage2.py"
  "--stage1-root" "${STAGE1_ROOT}"
  "--stage2-root" "${STAGE2_ROOT}"
  "--review-complete"
)

if [[ -n "${CONFIG_PATH}" ]]; then
  CMD+=("--config" "${CONFIG_PATH}")
fi

if [[ -n "${REVIEW_BUNDLE_DIR}" ]]; then
  CMD+=("--review-bundle-dir" "${REVIEW_BUNDLE_DIR}")
fi

if [[ ${FORCE} -eq 1 ]]; then
  CMD+=("--force")
fi

echo "repo root: ${REPO_ROOT}"
echo "stage1 root: ${STAGE1_ROOT}"
echo "stage2 root: ${STAGE2_ROOT}"
echo "output root: ${OUTPUT_ROOT}"
echo "nnUNet results root: ${NNUNET_RESULTS_ROOT}"
echo "nnUNet_raw: ${nnUNet_raw}"
echo "nnUNet_preprocessed: ${nnUNet_preprocessed}"
echo "nnUNet_results: ${nnUNet_results}"
exec "${CMD[@]}"
