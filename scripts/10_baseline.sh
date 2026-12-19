#!/usr/bin/env bash
# =====================================================================
#  10_baseline.sh - THÍ NGHIỆM 1: tái hiện baseline VDT trên CARGO
#  Cấu hình gốc bài báo: ViT-B/16, batch 128, LR 0.008, 120 epoch, AMP.
#  Đánh giá 4 giao thức (ALL, G<->G, A<->A, A<->G), có và không re-ranking.
#
#  Dùng:   bash scripts/10_baseline.sh
#  Nền:    nohup bash scripts/10_baseline.sh > run_baseline.log 2>&1 &  ; tail -f run_baseline.log
#  Log:    logs/CARGO/vdt_baseline/train.log
# =====================================================================
source "$(dirname "$0")/common.sh"
check_inputs

add_job vdt_baseline configs/CARGO/VDT.yml
run_jobs || exit 1
$PY tools/collect_results.py
