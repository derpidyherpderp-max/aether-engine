#!/usr/bin/env bash
set -euo pipefail

# Aether Engine — Visual Regression & Workspace CI Script
# Runs clippy, workspace tests, builds aether-runtime, executes headless
# visual regression rendering, verifies report + PNG artifacts, and prints
# a concise summary.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
TARGET_DIR="${CARGO_TARGET_DIR:-${REPO_ROOT}/target}"

SKIP_CHECKS=0
REF_DIR=""
OUT_DIR="${TARGET_DIR}/visual-regression"

usage() {
  cat <<'EOF'
Usage: scripts/visual_regression.sh [OPTIONS]

Options:
  --out-dir <dir>   Output directory for report and PNG captures
                    (default: ${CARGO_TARGET_DIR:-target}/visual-regression)
  --ref-dir <dir>   Optional baseline reference PNG directory for comparison
  --skip-checks     Skip cargo clippy and cargo test steps
  -h, --help        Show this help message and exit
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --skip-checks)
      SKIP_CHECKS=1
      shift
      ;;
    --out-dir)
      if [[ $# -lt 2 ]]; then
        echo "error: --out-dir requires a directory path" >&2
        exit 2
      fi
      OUT_DIR="$2"
      shift 2
      ;;
    --ref-dir)
      if [[ $# -lt 2 ]]; then
        echo "error: --ref-dir requires a directory path" >&2
        exit 2
      fi
      REF_DIR="$2"
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "error: unknown option '$1' (try --help)" >&2
      exit 2
      ;;
  esac
done

START_TS="$(date +%s)"
cd "${REPO_ROOT}"

echo "==> Aether Engine Visual Regression CI"
echo "    repo:    ${REPO_ROOT}"
echo "    out-dir: ${OUT_DIR}"
if [[ -n "${REF_DIR}" ]]; then
  echo "    ref-dir: ${REF_DIR}"
fi

if [[ "${SKIP_CHECKS}" -eq 0 ]]; then
  echo "==> [1/4] Running cargo clippy --workspace --all-targets -- -D warnings"
  cargo clippy --workspace --all-targets -- -D warnings

  echo "==> [2/4] Running cargo test --workspace"
  cargo test --workspace
else
  echo "==> [1/4] Skipping cargo clippy (--skip-checks)"
  echo "==> [2/4] Skipping cargo test (--skip-checks)"
fi

echo "==> [3/4] Building aether-runtime (debug)"
cargo build -p aether-runtime

RUNTIME_BIN="${TARGET_DIR}/debug/aether-runtime"
if [[ ! -x "${RUNTIME_BIN}" ]]; then
  echo "error: expected runtime binary not found or not executable: ${RUNTIME_BIN}" >&2
  exit 1
fi

mkdir -p "${OUT_DIR}"

echo "==> [4/4] Running headless visual regression suite"
"${RUNTIME_BIN}" --visual-regression "${OUT_DIR}"

REPORT_FILE="${OUT_DIR}/visual_regression_report.ron"
if [[ ! -s "${REPORT_FILE}" ]]; then
  echo "error: missing or empty visual regression report: ${REPORT_FILE}" >&2
  exit 1
fi

shopt -s nullglob
PNG_FILES=("${OUT_DIR}"/*.png)
shopt -u nullglob

if [[ "${#PNG_FILES[@]}" -eq 0 ]]; then
  echo "error: no PNG screenshots produced in ${OUT_DIR}" >&2
  exit 1
fi

REF_SUMMARY="skipped (no --ref-dir specified)"
if [[ -n "${REF_DIR}" ]]; then
  if [[ ! -d "${REF_DIR}" ]]; then
    echo "error: reference directory does not exist: ${REF_DIR}" >&2
    exit 1
  fi
  MATCHED=0
  DIFFED=0
  MISSING=0
  for png in "${PNG_FILES[@]}"; do
    base="$(basename "${png}")"
    ref="${REF_DIR}/${base}"
    if [[ ! -f "${ref}" ]]; then
      echo "    [ref] missing baseline: ${base}"
      MISSING=$((MISSING + 1))
    elif cmp -s "${png}" "${ref}"; then
      MATCHED=$((MATCHED + 1))
    else
      echo "    [ref] byte-diff detected: ${base} (inspect perceptual metrics in report)"
      DIFFED=$((DIFFED + 1))
    fi
  done
  REF_SUMMARY="${MATCHED} exact match, ${DIFFED} byte-diff, ${MISSING} missing baseline"
fi

ELAPSED="$(( $(date +%s) - START_TS ))"
REPORT_BYTES="$(wc -c < "${REPORT_FILE}" | tr -d ' ')"

echo ""
echo "=== Visual Regression Summary ==="
echo "Status:      PASS"
echo "Duration:    ${ELAPSED}s"
echo "Report:      ${REPORT_FILE} (${REPORT_BYTES} bytes)"
echo "Screenshots: ${#PNG_FILES[@]} PNG file(s)"
for png in "${PNG_FILES[@]}"; do
  size_bytes="$(wc -c < "${png}" | tr -d ' ')"
  echo "  - $(basename "${png}") (${size_bytes} bytes)"
done
echo "Baseline:    ${REF_SUMMARY}"
