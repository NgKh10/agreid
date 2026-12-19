#!/usr/bin/env bash
# =====================================================================
#  30_eval_all.sh - đánh giá lại MỌI mô hình đã huấn luyện trong logs/CARGO
#  (4 giao thức, có và không re-ranking) rồi gom bảng kết quả.
#  Dùng khi muốn đánh giá lại, ví dụ sau khi đổi tham số re-ranking:
#     RR_OPTS="TEST.RERANK.K1 30 TEST.RERANK.LAMBDA 0.2" bash scripts/30_eval_all.sh
# =====================================================================
source "$(dirname "$0")/common.sh"
export CUDA_VISIBLE_DEVICES="${GPUS[0]}"

for out in "$LOG_ROOT"/*/; do
  name=$(basename "$out")
  w="$out/model_final.pth"; [ -f "$w" ] || w="$out/model_last.pth"
  [ -f "$w" ] || continue
  cfg=$out/config.yaml   # fast-reid lưu cấu hình đầy đủ của lần train
  echo "[$(date '+%F %T')] Danh gia $name ($w)"
  evaluate "$name" "$cfg" "$w" ${RR_OPTS:-} || echo "  [LOI] xem $out/eval.log"
done
$PY tools/collect_results.py
