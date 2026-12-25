#!/usr/bin/env bash
# =====================================================================
#  common.sh - biến dùng chung + hàm chạy song song nhiều job trên GPU.
#  Được "source" bởi các script khác, không chạy trực tiếp.
#
#  Có thể ghi đè bằng biến môi trường khi gọi, ví dụ:
#     GPUS="0 1" JOBS_PER_GPU=2 bash scripts/10_baseline.sh
# =====================================================================
set -o pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

# ---- môi trường Python (venv do 00_setup_env.sh tạo) ----
if [ -z "${NO_VENV:-}" ] && [ -f "$ROOT/.venv/bin/activate" ]; then
  source "$ROOT/.venv/bin/activate"
fi
PY="${PY:-python}"

# ---- dữ liệu và trọng số ----
export CARGO_DIR="${CARGO_DIR:-$ROOT/datasets/CARGO}"
PRETRAIN_PATH="${PRETRAIN_PATH:-$ROOT/pretrained/jx_vit_base_p16_224-80ecf9dd.pth}"

# ---- GPU ----
GPUS=(${GPUS:-0})                  # danh sách GPU, ví dụ GPUS="0 1"
JOBS_PER_GPU="${JOBS_PER_GPU:-2}"  # số job chạy song song trên MỖI GPU
MAX_PARALLEL=$(( ${#GPUS[@]} * JOBS_PER_GPU ))

# ---- siêu tham số huấn luyện (mặc định = cấu hình gốc bài báo VDT) ----
IMS_PER_BATCH="${IMS_PER_BATCH:-128}"
BASE_LR="${BASE_LR:-0.008}"
MAX_EPOCH="${MAX_EPOCH:-120}"
NUM_WORKERS="${NUM_WORKERS:-8}"
EVAL_PERIOD="${EVAL_PERIOD:-20}"
AMP="${AMP:-True}"
DEVICE="${DEVICE:-cuda:0}"       # "cpu" chỉ để kiểm thử

LOG_ROOT="${LOG_ROOT:-logs/CARGO}"
TESTS_4='("CARGO","CARGO_GG","CARGO_AA","CARGO_AG")'

check_inputs() {
  [ -d "$CARGO_DIR/train" ] || { echo "[LOI] Khong thay CARGO tai $CARGO_DIR (chay scripts/01_download_data.sh)"; exit 1; }
  [ -f "$PRETRAIN_PATH" ] || { echo "[LOI] Khong thay $PRETRAIN_PATH (chay scripts/00_setup_env.sh)"; exit 1; }
}

# ---------------------------------------------------------------------
# train_eval NAME CONFIG [OPTS...]
#   Huấn luyện (resume được) rồi đánh giá 4 giao thức, có và không re-ranking.
#   Kết quả: $LOG_ROOT/NAME/eval_noRR.json, eval_RR.json, train.log
# ---------------------------------------------------------------------
train_eval() {
  local name="$1" cfg="$2"; shift 2
  local out="$LOG_ROOT/$name"
  mkdir -p "$out"
  echo "[$(date '+%F %T')] BAT DAU $name (GPU $CUDA_VISIBLE_DEVICES)"

  $PY tools/train_server.py --config-file "$cfg" --resume \
      MODEL.DEVICE "$DEVICE" \
      MODEL.BACKBONE.PRETRAIN_PATH "$PRETRAIN_PATH" \
      SOLVER.IMS_PER_BATCH "$IMS_PER_BATCH" SOLVER.BASE_LR "$BASE_LR" \
      SOLVER.MAX_EPOCH "$MAX_EPOCH" SOLVER.AMP.ENABLED "$AMP" \
      SOLVER.CHECKPOINT_PERIOD "$EVAL_PERIOD" TEST.EVAL_PERIOD "$EVAL_PERIOD" \
      DATALOADER.NUM_WORKERS "$NUM_WORKERS" \
      DATASETS.TESTS '("CARGO",)' \
      OUTPUT_DIR "$out" "$@" >> "$out/train.log" 2>&1 || return 1

  local w="$out/model_final.pth"; [ -f "$w" ] || w="$out/model_last.pth"
  evaluate "$name" "$cfg" "$w" "$@" || return 1
  echo "[$(date '+%F %T')] XONG $name"
}

# evaluate NAME CONFIG WEIGHTS [OPTS...]  -> eval_noRR.json và eval_RR.json
evaluate() {
  local name="$1" cfg="$2" w="$3"; shift 3
  local out="$LOG_ROOT/$name"
  local modes="False True"; [ -n "${SKIP_RR:-}" ] && modes="False"   # SKIP_RR=1: bỏ re-ranking (GPU nhỏ)
  for rr in $modes; do
    local tag=noRR; [ "$rr" = True ] && tag=RR
    $PY tools/train_server.py --config-file "$cfg" --eval-only \
        --result-name "eval_${tag}.json" \
        MODEL.DEVICE "$DEVICE" MODEL.WEIGHTS "$w" \
        TEST.IMS_PER_BATCH 256 DATALOADER.NUM_WORKERS "$NUM_WORKERS" \
        DATASETS.TESTS "$TESTS_4" TEST.RERANK.ENABLED "$rr" \
        OUTPUT_DIR "$out" "$@" >> "$out/eval.log" 2>&1 || return 1
  done
}

# ---------------------------------------------------------------------
# Hàng đợi job: add_job NAME CONFIG [OPTS...]; sau đó run_jobs.
# Chạy tối đa MAX_PARALLEL job cùng lúc, chia vòng tròn lên các GPU.
# ---------------------------------------------------------------------
JOB_SPECS=()
add_job() { JOB_SPECS+=("$(printf '%q ' "$@")"); }

run_jobs() {
  echo "=== ${#JOB_SPECS[@]} job | GPU: ${GPUS[*]} | toi da $MAX_PARALLEL job song song ==="
  local i=0 fail=0 pids=() names=()
  for spec in "${JOB_SPECS[@]}"; do
    eval "set -- $spec"
    local gpu="${GPUS[$(( i % ${#GPUS[@]} ))]}"
    ( export CUDA_VISIBLE_DEVICES="$gpu"; "${JOB_FN:-train_eval}" "$@" ) &
    pids+=($!); names+=("$1")
    echo "  -> khoi dong $1 tren GPU $gpu (PID $!) | log: $LOG_ROOT/$1/train.log"
    i=$(( i + 1 ))
    # đủ số slot thì chờ 1 job xong mới chạy tiếp
    while [ "$(jobs -rp | wc -l)" -ge "$MAX_PARALLEL" ]; do wait -n || true; done
  done
  for k in "${!pids[@]}"; do
    if ! wait "${pids[$k]}"; then
      echo "  [LOI] ${names[$k]} that bai - xem $LOG_ROOT/${names[$k]}/train.log"; fail=1
    fi
  done
  JOB_SPECS=()
  return $fail
}
