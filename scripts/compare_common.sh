#!/usr/bin/env bash
# compare_common.sh - cấu hình từng mô hình cho 04_smoke_compare.sh và 40_compare.sh.
# Được "source", không chạy trực tiếp.
JOBS_PER_GPU="${JOBS_PER_GPU:-1}"   # ViSA nặng, mặc định 1 job/GPU
_USER_BATCH="${IMS_PER_BATCH:-}"; _USER_LR="${BASE_LR:-}"; _USER_EPOCH="${MAX_EPOCH:-}"
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
LOG_ROOT="${COMPARE_ROOT:-logs/compare}"
JOB_FN=compare_job

# Siêu tham số mặc định = mã tác giả công bố. Ghi đè chung bằng IMS_PER_BATCH, BASE_LR, MAX_EPOCH.
model_settings() {
  case "$1" in
    vdt)     REPO=.                CFG=configs/CARGO/VDT.yml                       BATCH=128 LR=0.008 EPOCH=120 ;;
    visa)    REPO=external/ViSA    CFG=external/ViSA/configs/CARGO/visa.yml        BATCH=256 LR=0.008 EPOCH=120 ;;
    gsalign) REPO=external/GSAlign CFG=external/GSAlign/configs/CARGO/gsalign.yml  BATCH=128 LR=0.008 EPOCH=150 ;;
    *) echo "[LOI] Khong biet mo hinh '$1' (chon: vdt visa gsalign)"; return 1 ;;
  esac
  [ -f "$CFG" ] || { echo "[LOI] Thieu $CFG, chay: bash scripts/03_setup_external.sh"; return 1; }
  BATCH="${_USER_BATCH:-$BATCH}"; LR="${_USER_LR:-$LR}"; EPOCH="${_USER_EPOCH:-$EPOCH}"
}

# compare_job TÊN_JOB MÔ_HÌNH SEED : huấn luyện -> trích đặc trưng -> chấm chung
compare_job() {
  local name="$1" model="$2" seed="$3" out="$LOG_ROOT/$1"
  model_settings "$model" || return 1
  mkdir -p "$out"
  echo "[$(date '+%F %T')] BAT DAU $name (GPU $CUDA_VISIBLE_DEVICES, batch $BATCH, lr $LR, $EPOCH epoch)"
  export FASTREID_ROOT="$REPO" SEED="$seed"

  $PY tools/train_server.py --config-file "$CFG" --resume --no-eval \
      MODEL.DEVICE "$DEVICE" MODEL.BACKBONE.PRETRAIN_PATH "$PRETRAIN_PATH" \
      SOLVER.IMS_PER_BATCH "$BATCH" SOLVER.BASE_LR "$LR" SOLVER.MAX_EPOCH "$EPOCH" \
      SOLVER.AMP.ENABLED "$AMP" DATALOADER.NUM_WORKERS "$NUM_WORKERS" \
      DATASETS.TESTS '("CARGO",)' OUTPUT_DIR "$out" >> "$out/train.log" 2>&1 \
    || { echo "  [LOI] $name hong khi huan luyen, xem $out/train.log"; return 1; }

  $PY tools/extract_features.py --config-file "$CFG" --out "$out/features.npz" \
      MODEL.DEVICE "$DEVICE" MODEL.WEIGHTS "$out/model_last.pth" \
      TEST.IMS_PER_BATCH "${TEST_BATCH:-256}" DATALOADER.NUM_WORKERS "$NUM_WORKERS" >> "$out/eval.log" 2>&1 \
    && $PY tools/eval_common.py "$out/features.npz" >> "$out/eval.log" 2>&1 \
    || { echo "  [LOI] $name hong khi cham diem, xem $out/eval.log"; return 1; }
  echo "[$(date '+%F %T')] XONG $name"
}
