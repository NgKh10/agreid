#!/usr/bin/env bash
# =====================================================================
#  04_smoke_compare.sh - chạy thử 1 epoch cho VDT, ViSA, GSAlign để kiểm tra
#  toàn bộ quy trình trước khi chạy thật. Điểm lúc này thấp là bình thường.
#
#  Dùng:   bash scripts/04_smoke_compare.sh
#  Chỉ một mô hình:   MODELS="visa" bash scripts/04_smoke_compare.sh
#  Thiếu bộ nhớ GPU:  IMS_PER_BATCH=64 BASE_LR=0.004 bash scripts/04_smoke_compare.sh
# =====================================================================
MAX_EPOCH=1 COMPARE_ROOT=logs/smoke_compare
source "$(dirname "$0")/compare_common.sh"
check_inputs
rm -rf logs/smoke_compare
for m in ${MODELS:-vdt visa gsalign}; do model_settings "$m" || exit 1; add_job "${m}_s0" "$m" 0; done
run_jobs; status=$?
$PY tools/eval_common.py --collect "$LOG_ROOT" --out results/smoke_compare
echo "--- Bo nho GPU toi da va so epoch cua tung job ---"
for f in "$LOG_ROOT"/*/progress.json; do [ -f "$f" ] && echo "$(basename "$(dirname "$f")"): $(cat "$f")"; done
[ $status -eq 0 ] && echo "=== SMOKE COMPARE OK ===" || echo "=== SMOKE COMPARE LOI: xem log ghi o tren ==="
exit $status
