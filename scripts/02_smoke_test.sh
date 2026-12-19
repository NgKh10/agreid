#!/usr/bin/env bash
# =====================================================================
#  02_smoke_test.sh - chạy thử 1 epoch để kiểm tra toàn bộ quy trình
#  (huấn luyện -> lưu checkpoint -> đánh giá 4 giao thức -> re-ranking).
#  Chạy cho cả baseline và bản có tăng cường UAV. Mất khoảng 10-30 phút.
#
#  Dùng:   bash scripts/02_smoke_test.sh
#  Colab:  NO_VENV=1 IMS_PER_BATCH=64 BASE_LR=0.004 NUM_WORKERS=2 bash scripts/02_smoke_test.sh
#  Kết quả: logs/smoke/*/eval_noRR.json, eval_RR.json (mAP sau 1 epoch còn thấp, chỉ cần khác 0)
# =====================================================================
source "$(dirname "$0")/common.sh"
check_inputs

MAX_EPOCH=1 EVAL_PERIOD=1 LOG_ROOT=logs/smoke
export CUDA_VISIBLE_DEVICES="${GPUS[0]}"
rm -rf logs/smoke

fail=0
train_eval smoke_baseline configs/CARGO/VDT.yml || fail=1
train_eval smoke_uavaug   configs/CARGO/VDT_UAVAug.yml || fail=1

$PY tools/collect_results.py --log-root logs/smoke --out results/smoke
[ $fail -eq 0 ] && echo "=== SMOKE TEST OK ===" || { echo "=== SMOKE TEST LOI: xem logs/smoke/*/train.log, eval.log ==="; exit 1; }
