#!/usr/bin/env bash
# =====================================================================
#  20_uav_aug.sh - THÍ NGHIỆM 2: VDT + tăng cường mô phỏng góc nhìn UAV
#  (phối cảnh từ trên xuống + giảm phân giải + làm mờ, chỉ cho ảnh mặt đất).
#  Thử 2 mức xác suất áp dụng: 0.3 và 0.5. Hai job chạy song song.
#
#  Dùng:   bash scripts/20_uav_aug.sh
#  Nền:    nohup bash scripts/20_uav_aug.sh > run_uav.log 2>&1 &
# =====================================================================
source "$(dirname "$0")/common.sh"
check_inputs

CFG=configs/CARGO/VDT_UAVAug.yml
add_job vdt_uav_p03 $CFG INPUT.UAV_AUG.PROB 0.3
add_job vdt_uav_p05 $CFG INPUT.UAV_AUG.PROB 0.5
run_jobs || exit 1
$PY tools/collect_results.py
