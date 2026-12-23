#!/usr/bin/env bash
# =====================================================================
#  02_smoke_test.sh - chạy thử 1 epoch để kiểm tra toàn bộ quy trình
#  (huấn luyện -> lưu checkpoint -> đánh giá 4 giao thức -> re-ranking).
#  Chạy cho cả baseline và bản có tăng cường UAV. Mất khoảng 10-30 phút.
#
#  Dùng:   bash scripts/02_smoke_test.sh
#  Colab:  xem colab/smoke_test_colab.ipynb (batch 64, LR 0.004, NO_VENV=1)
#  Tùy chọn: SMOKE_JOBS="baseline" (chỉ baseline), SKIP_RR=1 (bỏ re-ranking nếu GPU thiếu bộ nhớ)
#  Kết quả: logs/smoke/*/eval_noRR.json, eval_RR.json (mAP sau 1 epoch còn thấp, chỉ cần khác 0)
# =====================================================================
source "$(dirname "$0")/common.sh"
check_inputs

MAX_EPOCH=1 EVAL_PERIOD=1 LOG_ROOT=logs/smoke
export CUDA_VISIBLE_DEVICES="${GPUS[0]}"
rm -rf logs/smoke results/smoke.*

# SMOKE_JOBS="baseline" để chỉ chạy baseline (nhanh gấp đôi), mặc định chạy cả hai
SMOKE_JOBS="${SMOKE_JOBS:-baseline uavaug}"
fail=0
for j in $SMOKE_JOBS; do
  case $j in
    baseline) train_eval smoke_baseline configs/CARGO/VDT.yml || fail=1 ;;
    uavaug)   train_eval smoke_uavaug   configs/CARGO/VDT_UAVAug.yml || fail=1 ;;
  esac
done

$PY tools/collect_results.py --log-root logs/smoke --out results/smoke
[ $fail -eq 0 ] && echo "=== SMOKE TEST OK ===" || { echo "=== SMOKE TEST LOI: xem logs/smoke/*/train.log, eval.log ==="; exit 1; }
