#!/usr/bin/env bash
set -euo pipefail

# Stage 1: Sequence-only C3 screening wrapper.
# Supports either:
#   - Direct input FASTA via INPUT_FASTA=/path/to/candidates.fasta
#   - Or ProteinMPNN FASTA directory via MPNN_SEQ_DIR=/path/to/mpnn/seqs (merges + optional global_score pre-filter)

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

PYTHON_BIN="${PYTHON_BIN:-python3}"
CHECKPOINT="${CHECKPOINT:?Set CHECKPOINT=/path/to/best_model.pt (or best_mlp_head.pt)}"
OUT_DIR="${OUT_DIR:-${REPO_ROOT}/outputs/sequence_screen}"
INPUT_FASTA="${INPUT_FASTA:-}"
MPNN_SEQ_DIR="${MPNN_SEQ_DIR:-}"
KEEP_FRAC="${KEEP_FRAC:-0.5}"
PREFER_SCORE="${PREFER_SCORE:-global_score}"
LOWER_IS_BETTER="${LOWER_IS_BETTER:-1}"
THRESHOLD="${THRESHOLD:-0.5}"
ESM_MODEL_NAME="${ESM_MODEL_NAME:-esm2_t30_150M_UR50D}"
ESM_EMBED_DIM="${ESM_EMBED_DIM:-640}"
BATCH_SIZE="${BATCH_SIZE:-8}"
DEVICE="${DEVICE:-cpu}"

mkdir -p "${OUT_DIR}"

if [[ -z "${INPUT_FASTA}" ]]; then
  if [[ -z "${MPNN_SEQ_DIR}" ]]; then
    echo "Provide either INPUT_FASTA=/path/to/seqs.fasta or MPNN_SEQ_DIR=/path/to/mpnn/seqs" >&2
    exit 1
  fi
  MERGED_FASTA="${OUT_DIR}/mpnn_merged.fa"
  LEVEL1_PREFIX="${OUT_DIR}/level1_global_score"
  echo "[1/2] Merge and pre-filter ProteinMPNN FASTAs from ${MPNN_SEQ_DIR}"
  "${PYTHON_BIN}" "${REPO_ROOT}/scripts/sequence/merge_mpnn_fastas.py" \
    --in-dir "${MPNN_SEQ_DIR}" \
    --out "${MERGED_FASTA}"

  FILTER_ARGS=()
  if [[ "${LOWER_IS_BETTER}" == "1" ]]; then
    FILTER_ARGS+=(--lower-is-better)
  fi
  "${PYTHON_BIN}" "${REPO_ROOT}/scripts/sequence/filter_mpnn_score.py" \
    --fasta "${MERGED_FASTA}" \
    --keep-frac "${KEEP_FRAC}" \
    --prefer "${PREFER_SCORE}" \
    --out-prefix "${LEVEL1_PREFIX}" \
    "${FILTER_ARGS[@]}"
  INPUT_FASTA="${LEVEL1_PREFIX}.kept.fasta"
fi

echo "[2/2] Run ESM-C3 sequence-only inference on ${INPUT_FASTA}"
"${PYTHON_BIN}" "${REPO_ROOT}/scripts/sequence/predict_fasta.py" \
  --fasta "${INPUT_FASTA}" \
  --checkpoint "${CHECKPOINT}" \
  --model-name "${ESM_MODEL_NAME}" \
  --embed-dim "${ESM_EMBED_DIM}" \
  --threshold "${THRESHOLD}" \
  --batch-size "${BATCH_SIZE}" \
  --device "${DEVICE}" \
  --out-csv "${OUT_DIR}/sequence_only_predictions.csv" \
  --out-keep-fasta "${OUT_DIR}/sequence_only.keep.fasta" \
  --out-keep-ids "${OUT_DIR}/sequence_only.keep_ids.txt" \
  --out-drop-ids "${OUT_DIR}/sequence_only.drop_ids.txt"

echo "Stage 1 sequence-only screen complete:"
echo "  predictions : ${OUT_DIR}/sequence_only_predictions.csv"
echo "  keep FASTA  : ${OUT_DIR}/sequence_only.keep.fasta"
