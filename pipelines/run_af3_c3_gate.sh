#!/usr/bin/env bash
set -euo pipefail

# Stage 2: AlphaFold 3 multi-state (C1/C2/C3/C4) C3 structural screening and calibrated hard gate.
#
# Required:
#   INPUT_FASTA=/path/to/sequence_only.keep.fasta
# Optional:
#   OUT_DIR=./outputs/af3_c3_gate
#   CONFIG_JSON=./configs/calibrated_hard_gate_v1.json
#   RUN_AF3=0|1 (if 1, set RUN_AF3_SCRIPT to your local AlphaFold 3 batch launcher)
#   TARGET_COMPLEX_DIR=/path/to/reference_backbones (optional reference RMSD diagnostics)

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

PYTHON_BIN="${PYTHON_BIN:-python3}"
INPUT_FASTA="${INPUT_FASTA:?Set INPUT_FASTA=/path/to/sequence_only.keep.fasta}"
OUT_DIR="${OUT_DIR:-${REPO_ROOT}/outputs/af3_c3_gate}"
CONFIG_JSON="${CONFIG_JSON:-${REPO_ROOT}/configs/calibrated_hard_gate_v1.json}"
RUN_AF3="${RUN_AF3:-0}"
TARGET_COMPLEX_DIR="${TARGET_COMPLEX_DIR:-}"
MODEL_SEED="${MODEL_SEED:-1}"
TIMEOUT_C1="${TIMEOUT_C1:-10800}"
TIMEOUT_C2="${TIMEOUT_C2:-10800}"
TIMEOUT_C3="${TIMEOUT_C3:-10800}"
TIMEOUT_C4="${TIMEOUT_C4:-10800}"

TABLE_DIR="${OUT_DIR}/tables"
ID_DIR="${OUT_DIR}/ids"
AF3_IN="${OUT_DIR}/af3_inputs"
AF3_OUT="${OUT_DIR}/af3_outputs"
AF3_LOG="${OUT_DIR}/af3_logs"
C3_MODEL_DIR="${OUT_DIR}/level4_c3_models"

mkdir -p "${TABLE_DIR}" "${ID_DIR}" \
  "${AF3_IN}/c1" "${AF3_IN}/c2" "${AF3_IN}/c3" "${AF3_IN}/c4" \
  "${AF3_OUT}/c1" "${AF3_OUT}/c2" "${AF3_OUT}/c3" "${AF3_OUT}/c4" \
  "${AF3_LOG}/c1" "${AF3_LOG}/c2" "${AF3_LOG}/c3" "${AF3_LOG}/c4"

echo "[1/6] Build AF3 JSON inputs for C1/C2/C3/C4"
for state_copy in "c1:1" "c2:2" "c3:3" "c4:4"; do
  state="${state_copy%%:*}"
  copies="${state_copy#*:}"
  find "${AF3_IN}/${state}" -maxdepth 1 -type f -name '*.json' -delete
  "${PYTHON_BIN}" "${REPO_ROOT}/scripts/af3_gate/make_af3_multistate_inputs.py" \
    --fasta "${INPUT_FASTA}" \
    --out-dir "${AF3_IN}/${state}" \
    --state-name "${state}" \
    --copy-count "${copies}" \
    --model-seed "${MODEL_SEED}"
done

if [[ "${RUN_AF3}" == "1" ]]; then
  echo "[2/6] Run AlphaFold 3 for C1/C2/C3/C4"
  bash "${SCRIPT_DIR}/run_af3_multi_gpu.sh" "${AF3_IN}/c1" "${AF3_OUT}/c1" "${AF3_LOG}/c1" "${TIMEOUT_C1}"
  bash "${SCRIPT_DIR}/run_af3_multi_gpu.sh" "${AF3_IN}/c2" "${AF3_OUT}/c2" "${AF3_LOG}/c2" "${TIMEOUT_C2}"
  bash "${SCRIPT_DIR}/run_af3_multi_gpu.sh" "${AF3_IN}/c3" "${AF3_OUT}/c3" "${AF3_LOG}/c3" "${TIMEOUT_C3}"
  bash "${SCRIPT_DIR}/run_af3_multi_gpu.sh" "${AF3_IN}/c4" "${AF3_OUT}/c4" "${AF3_LOG}/c4" "${TIMEOUT_C4}"
else
  echo "[2/6] RUN_AF3=0; reusing existing AF3 outputs in ${AF3_OUT}"
fi

echo "[3/6] Collect AF3 state metrics (pLDDT, ipAE, chain checks)"
C1_TSV="${TABLE_DIR}/state_c1_metrics.tsv"
C2_TSV="${TABLE_DIR}/state_c2_metrics.tsv"
C3_TSV="${TABLE_DIR}/state_c3_metrics.tsv"
C4_TSV="${TABLE_DIR}/state_c4_metrics.tsv"
"${PYTHON_BIN}" "${REPO_ROOT}/scripts/af3_gate/collect_af3_state_metrics.py" --af3-out "${AF3_OUT}/c1" --state-name c1 --copy-count 1 --out "${C1_TSV}"
"${PYTHON_BIN}" "${REPO_ROOT}/scripts/af3_gate/collect_af3_state_metrics.py" --af3-out "${AF3_OUT}/c2" --state-name c2 --copy-count 2 --out "${C2_TSV}"
"${PYTHON_BIN}" "${REPO_ROOT}/scripts/af3_gate/collect_af3_state_metrics.py" --af3-out "${AF3_OUT}/c3" --state-name c3 --copy-count 3 --out "${C3_TSV}"
"${PYTHON_BIN}" "${REPO_ROOT}/scripts/af3_gate/collect_af3_state_metrics.py" --af3-out "${AF3_OUT}/c4" --state-name c4 --copy-count 4 --out "${C4_TSV}"

REF_ARGS=()
if [[ -n "${TARGET_COMPLEX_DIR}" && -d "${TARGET_COMPLEX_DIR}" ]]; then
  echo "[4/6] Optional reference-aware C3 complex CA RMSD check"
  C3_REF_TSV="${TABLE_DIR}/level2_c3_reference.tsv"
  "${PYTHON_BIN}" "${REPO_ROOT}/scripts/af3_gate/evaluate_c3_reference.py" \
    --target-complex-dir "${TARGET_COMPLEX_DIR}" \
    --af3-complex-out "${AF3_OUT}/c3" \
    --af3-monomer-out "${AF3_OUT}/c1" \
    --require-same-length \
    --out "${C3_REF_TSV}" \
    --out-prefix "${ID_DIR}/level2_c3_reference"
  REF_ARGS=(--c3-reference-tsv "${C3_REF_TSV}")
else
  echo "[4/6] No TARGET_COMPLEX_DIR provided; skipping optional reference RMSD check"
fi

echo "[5/6] Run multi-state C3 specificity screen (Level 1.5 / 2 / 3)"
STATE_SCREEN_TSV="${TABLE_DIR}/level3_c3_state_screen.tsv"
"${PYTHON_BIN}" "${REPO_ROOT}/scripts/af3_gate/screen_c3_states.py" \
  --config "${CONFIG_JSON}" \
  --c1-tsv "${C1_TSV}" \
  --c3-tsv "${C3_TSV}" \
  --alt-state "c2=${C2_TSV}" \
  --alt-state "c4=${C4_TSV}" \
  --out "${STATE_SCREEN_TSV}" \
  --level1p5-prefix "${ID_DIR}/level1p5_c1" \
  --level2-prefix "${ID_DIR}/level2_c3" \
  --level3-prefix "${ID_DIR}/level3_c3_specific" \
  "${REF_ARGS[@]}"

echo "[6/6] Run Level 4 C3 assembly quality filter and final summary"
LEVEL3_KEEP="${ID_DIR}/level3_c3_specific.keep_ids.txt"
LEVEL4_TSV="${TABLE_DIR}/level4_c3_assembly.tsv"
FINAL_SUMMARY_TSV="${TABLE_DIR}/final_c3_summary.tsv"

if [[ -s "${LEVEL3_KEEP}" ]]; then
  rm -rf "${C3_MODEL_DIR}"
  mkdir -p "${C3_MODEL_DIR}"
  "${PYTHON_BIN}" "${REPO_ROOT}/scripts/af3_gate/collect_c3_models.py" \
    --keep-ids "${LEVEL3_KEEP}" \
    --af3-complex-out "${AF3_OUT}/c3" \
    --out-dir "${C3_MODEL_DIR}"

  "${PYTHON_BIN}" "${REPO_ROOT}/scripts/af3_gate/filter_c3_assembly.py" \
    --config "${CONFIG_JSON}" \
    --pdb-dir "${C3_MODEL_DIR}" \
    --glob "*.cif" \
    --keep-ids "${LEVEL3_KEEP}" \
    --out "${LEVEL4_TSV}" \
    --out-prefix "${ID_DIR}/level4_c3_assembly"
else
  echo "No candidates passed Level 3; skipping Level 4 assembly filter"
  rm -f "${LEVEL4_TSV}" "${ID_DIR}/level4_c3_assembly.keep_ids.txt" "${ID_DIR}/level4_c3_assembly.drop_ids.txt"
fi

"${PYTHON_BIN}" "${REPO_ROOT}/scripts/af3_gate/summarize_c3_final.py" \
  --state-screen-tsv "${STATE_SCREEN_TSV}" \
  --level4-tsv "${LEVEL4_TSV}" \
  --out "${FINAL_SUMMARY_TSV}" \
  --out-prefix "${ID_DIR}/final_c3"

echo "Stage 2 AF3 C3 hard-gate pipeline complete:"
echo "  final summary : ${FINAL_SUMMARY_TSV}"
echo "  final keep IDs: ${ID_DIR}/final_c3.keep_ids.txt"
