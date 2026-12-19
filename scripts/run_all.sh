#!/usr/bin/env bash
# =====================================================================
#  run_all.sh - chạy TOÀN BỘ thí nghiệm theo thứ tự trên server.
#    1) baseline VDT              (scripts/10_baseline.sh)
#    2) VDT + tăng cường UAV       (scripts/20_uav_aug.sh, 2 job song song)
#    3) ablation từng phép         (scripts/21_uav_ablation.sh, 3 job song song)
#  Bảng kết quả: results/summary.md, results/summary.csv
#
#  Dùng:   nohup bash scripts/run_all.sh > run_all.log 2>&1 &   ;   tail -f run_all.log
#  Ví dụ 2 GPU, mỗi GPU 2 job:   GPUS="0 1" JOBS_PER_GPU=2 nohup bash scripts/run_all.sh > run_all.log 2>&1 &
#
#  Ghi chú: baseline chạy CHUNG đợt với các job khác để tận dụng GPU.
#  Mỗi job VDT batch 128 + AMP ước tính 20-25 GB VRAM (xem nvidia-smi); GPU 80 GB
#  có thể đặt JOBS_PER_GPU=3. Job dừng giữa chừng sẽ tự chạy tiếp (--resume).
# =====================================================================
source "$(dirname "$0")/common.sh"
check_inputs
START=$(date +%s)

CFG=configs/CARGO/VDT_UAVAug.yml
P="INPUT.UAV_AUG.PROB 0.5"
add_job vdt_baseline  configs/CARGO/VDT.yml
add_job vdt_uav_p05   $CFG INPUT.UAV_AUG.PROB 0.5
add_job vdt_uav_p03   $CFG INPUT.UAV_AUG.PROB 0.3
add_job vdt_uav_persp $CFG $P INPUT.UAV_AUG.PERSPECTIVE True  INPUT.UAV_AUG.DOWNSCALE False INPUT.UAV_AUG.BLUR False
add_job vdt_uav_down  $CFG $P INPUT.UAV_AUG.PERSPECTIVE False INPUT.UAV_AUG.DOWNSCALE True  INPUT.UAV_AUG.BLUR False INPUT.UAV_AUG.DOWN_PROB 1.0
add_job vdt_uav_blur  $CFG $P INPUT.UAV_AUG.PERSPECTIVE False INPUT.UAV_AUG.DOWNSCALE False INPUT.UAV_AUG.BLUR True  INPUT.UAV_AUG.BLUR_PROB 1.0
run_jobs; status=$?

$PY tools/collect_results.py
echo "=== XONG sau $(( ($(date +%s) - START) / 60 )) phut. Bang ket qua: results/summary.md ==="
exit $status
