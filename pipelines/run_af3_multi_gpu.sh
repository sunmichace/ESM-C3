#!/usr/bin/env bash
set -euo pipefail

# Configurable multi-GPU AlphaFold 3 batch launcher.
# Requires RUN_AF3_SCRIPT to point to your local AlphaFold 3 batch runner script that accepts:
#   INPUT_DIR, OUTPUT_BASE, LOG_DIR, CUDA_DEVICE, TIMEOUT

if [[ $# -lt 3 ]]; then
  echo "Usage: RUN_AF3_SCRIPT=/path/to/af3_batch_runner.sh $0 <input_dir> <output_base> <log_base> [timeout_seconds]" >&2
  exit 1
fi

INPUT_DIR="$1"
OUTPUT_BASE="$2"
LOG_BASE="$3"
TIMEOUT_SECONDS="${4:-10800}"

PYTHON_BIN="${PYTHON_BIN:-python3}"
RUN_AF3_SCRIPT="${RUN_AF3_SCRIPT:?Set RUN_AF3_SCRIPT=/path/to/your_af3_batch_runner.sh}"
GPU_LIST="${GPU_LIST:-0}"
SKIP_SUCCESSFUL="${SKIP_SUCCESSFUL:-1}"
REUSE_C1_DATA_FOR_HOMOMER_INPUTS="${REUSE_C1_DATA_FOR_HOMOMER_INPUTS:-1}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

read -r -a GPUS <<< "${GPU_LIST}"
if [[ ${#GPUS[@]} -eq 0 ]]; then
  echo "GPU_LIST is empty" >&2
  exit 2
fi

INPUT_DIR="$(cd "${INPUT_DIR}" && pwd)"
mkdir -p "${OUTPUT_BASE}" "${LOG_BASE}"
OUTPUT_BASE="$(cd "${OUTPUT_BASE}" && pwd)"
LOG_BASE="$(cd "${LOG_BASE}" && pwd)"

for gpu in "${GPUS[@]}"; do
  mkdir -p "${LOG_BASE}/inputs_gpu${gpu}" "${LOG_BASE}/gpu${gpu}"
  find "${LOG_BASE}/inputs_gpu${gpu}" -type f -name '*.json' -delete
done

# Optionally reuse C1 *_data.json MSAs/templates when building C2/C3/C4 inputs
state_name="$(basename "${INPUT_DIR}")"
if [[ "${REUSE_C1_DATA_FOR_HOMOMER_INPUTS}" == "1" ]]; then
  copy_count=""
  case "${state_name}" in
    c2) copy_count=2 ;;
    c3) copy_count=3 ;;
    c4) copy_count=4 ;;
  esac
  if [[ -n "${copy_count}" ]]; then
    c1_out="$(dirname "${OUTPUT_BASE}")/c1"
    reuse_script="${REPO_ROOT}/scripts/af3_gate/make_multistate_inputs_from_c1_data.py"
    current_inputs=$(find "${INPUT_DIR}" -maxdepth 1 -type f -name '*.json' ! -name '*report*' | wc -l | tr -d ' ')
    c1_data=$(find "${c1_out}" -path '*_monomer_results/*_monomer/*_monomer_data.json' -type f 2>/dev/null | wc -l | tr -d ' ')
    if [[ -f "${reuse_script}" && "${current_inputs}" -gt 0 && "${c1_data}" -ge "${current_inputs}" ]]; then
      echo "Rebuilding ${state_name} AF3 inputs from C1 precomputed MSA/template data (${c1_data}/${current_inputs})"
      "${PYTHON_BIN}" "${reuse_script}" \
        --c1-out "${c1_out}" \
        --out-dir "${INPUT_DIR}" \
        --copy-count "${copy_count}" \
        --model-seed 1 \
        --clear-existing
    fi
  fi
fi

INPUT_DIR_ENV="${INPUT_DIR}" LOG_BASE_ENV="${LOG_BASE}" GPU_LIST_ENV="${GPU_LIST}" SKIP_SUCCESSFUL_ENV="${SKIP_SUCCESSFUL}" "${PYTHON_BIN}" - <<'PY'
import os
import shutil
from pathlib import Path

inp = Path(os.environ["INPUT_DIR_ENV"])
log_base = Path(os.environ["LOG_BASE_ENV"])
gpus = os.environ["GPU_LIST_ENV"].split()
skip_successful = os.environ.get("SKIP_SUCCESSFUL_ENV", "1") == "1"
split_dirs = [log_base / f"inputs_gpu{gpu}" for gpu in gpus]
successful = set()

if skip_successful:
    result_logs = [log_base / "results.log", log_base / "results_merged.log"]
    result_logs.extend(sorted(log_base.glob("gpu*/results.log")))
    for path in result_logs:
        if not path.is_file():
            continue
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                fields = line.rstrip("\n").split(":")
                if len(fields) >= 2 and fields[0] == "SUCCESS":
                    successful.add(fields[1])

files = sorted(p for p in inp.glob("*.json") if "report" not in p.name)
if not files:
    raise SystemExit(f"No JSON files found in {inp}")
pending = [p for p in files if p.stem not in successful]
for idx, src in enumerate(pending):
    shutil.copy2(src, split_dirs[idx % len(split_dirs)] / src.name)

with (log_base / "split_manifest.tsv").open("w", encoding="utf-8") as out:
    out.write("seq_id\tstatus\tgpu\n")
    for src in files:
        if src.stem in successful:
            out.write(f"{src.stem}\tskipped_success\t\n")
    for idx, src in enumerate(pending):
        out.write(f"{src.stem}\tpending\t{gpus[idx % len(gpus)]}\n")

print(f"Split {len(pending)} pending AF3 inputs across {len(gpus)} GPU(s); skipped {len(files) - len(pending)} completed")
PY

pids=()
for gpu in "${GPUS[@]}"; do
  split_dir="${LOG_BASE}/inputs_gpu${gpu}"
  gpu_log="${LOG_BASE}/gpu${gpu}"
  count=$(find "${split_dir}" -maxdepth 1 -type f -name '*.json' | wc -l | tr -d ' ')
  echo "GPU${gpu} jobs: ${count}"
  if [[ "${count}" == "0" ]]; then
    continue
  fi
  (
    INPUT_DIR="${split_dir}" \
    OUTPUT_BASE="${OUTPUT_BASE}" \
    LOG_DIR="${gpu_log}" \
    MODE="sequential" \
    MAX_WORKERS="1" \
    AUTO_GPU_SELECT="0" \
    CUDA_DEVICE="${gpu}" \
    TIMEOUT="${TIMEOUT_SECONDS}" \
    bash "${RUN_AF3_SCRIPT}"
  ) > "${gpu_log}/launcher.log" 2>&1 &
  pids+=("$!:${gpu}")
done

if [[ ${#pids[@]} -gt 0 ]]; then
  failed=0
  for pid_gpu in "${pids[@]}"; do
    pid="${pid_gpu%%:*}"
    gpu="${pid_gpu#*:}"
    if wait "${pid}"; then
      echo "GPU${gpu} runner finished"
    else
      echo "GPU${gpu} runner failed" >&2
      failed=1
    fi
  done
  if [[ "${failed}" != "0" ]]; then
    exit 1
  fi
fi

LOG_BASE_ENV="${LOG_BASE}" GPU_LIST_ENV="${GPU_LIST}" "${PYTHON_BIN}" - <<'PY'
import os
from pathlib import Path

log_base = Path(os.environ["LOG_BASE_ENV"])
gpus = os.environ["GPU_LIST_ENV"].split()
paths = [log_base / "results.log", log_base / "results_merged.log"]
paths.extend(log_base / f"gpu{gpu}" / "results.log" for gpu in gpus)
records = {}
order = []
for path in paths:
    if not path.is_file():
        continue
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.rstrip("\n")
            fields = line.split(":")
            if len(fields) < 2:
                continue
            key = fields[1]
            if key not in records:
                order.append(key)
            records[key] = line
merged = log_base / "results_merged.log"
with merged.open("w", encoding="utf-8") as out:
    for key in order:
        out.write(records[key] + "\n")
print(f"Merged {len(order)} AF3 result records into {merged}")
PY

echo "Multi-GPU AF3 stage finished for input: ${INPUT_DIR}"
