#!/usr/bin/env bash
# =====================================================================
#  21_uav_ablation.sh - THÍ NGHIỆM 3: ablation từng phép tăng cường UAV
#  (mỗi job chỉ bật 1 phép, PROB = 0.5), để biết phép nào có ích cho A<->G.
#
#  Dùng:   bash scripts/21_uav_ablation.sh
#  Nền:    nohup bash scripts/21_uav_ablation.sh > run_ablation.log 2>&1 &
# =====================================================================
source "$(dirname "$0")/common.sh"
check_inputs

CFG=configs/CARGO/VDT_UAVAug.yml
P="INPUT.UAV_AUG.PROB 0.5"
add_job vdt_uav_persp $CFG $P INPUT.UAV_AUG.PERSPECTIVE True  INPUT.UAV_AUG.DOWNSCALE False INPUT.UAV_AUG.BLUR False
add_job vdt_uav_down  $CFG $P INPUT.UAV_AUG.PERSPECTIVE False INPUT.UAV_AUG.DOWNSCALE True  INPUT.UAV_AUG.BLUR False INPUT.UAV_AUG.DOWN_PROB 1.0
add_job vdt_uav_blur  $CFG $P INPUT.UAV_AUG.PERSPECTIVE False INPUT.UAV_AUG.DOWNSCALE False INPUT.UAV_AUG.BLUR True  INPUT.UAV_AUG.BLUR_PROB 1.0
run_jobs || exit 1
$PY tools/collect_results.py
