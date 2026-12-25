#!/usr/bin/env bash
# =====================================================================
#  40_compare.sh - CHẠY THẬT: huấn luyện VDT, ViSA, GSAlign rồi chấm chung một cách.
#  Bảng kết quả: results/compare.md và results/compare.csv
#
#  Dùng:   nohup bash scripts/40_compare.sh > run_compare.log 2>&1 &   ;   tail -f run_compare.log
#  Thêm seed (chạy sau, bảng tự gộp):      SEEDS="1 2" bash scripts/40_compare.sh
#  Chọn mô hình:                           MODELS="vdt visa" bash scripts/40_compare.sh
#  2 GPU, mỗi GPU 1 job:                   GPUS="0 1" bash scripts/40_compare.sh
#  Bị dừng giữa chừng: gọi lại đúng lệnh cũ, job chạy tiếp từ epoch gần nhất.
# =====================================================================
source "$(dirname "$0")/compare_common.sh"
check_inputs
for s in ${SEEDS:-0}; do
  for m in ${MODELS:-vdt visa gsalign}; do model_settings "$m" || exit 1; add_job "${m}_s$s" "$m" "$s"; done
done
run_jobs; status=$?
$PY tools/eval_common.py --collect "$LOG_ROOT" --out results/compare
[ $status -eq 0 ] && echo "=== XONG, bang ket qua: results/compare.md ===" || echo "=== CO JOB LOI, xem thong bao [LOI] o tren ==="
exit $status
