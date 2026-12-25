#!/usr/bin/env python
# encoding: utf-8
"""
extract_features.py - cho một mô hình đã huấn luyện đọc toàn bộ ảnh truy vấn và
gallery của CARGO, lưu đặc trưng ra một file .npz. Mọi phép chấm điểm sau đó
(tools/eval_common.py) dùng lại file này, không cần GPU.

Dùng (thường gọi qua scripts/40_compare.sh):
  FASTREID_ROOT=external/ViSA python tools/extract_features.py --config-file ... \
      --out logs/compare/visa_s0/features.npz MODEL.WEIGHTS .../model_last.pth
"""
import argparse
import os

import numpy as np
import torch

import repo_env
from fastreid.config import get_cfg
from fastreid.engine import DefaultTrainer
from fastreid.utils.checkpoint import Checkpointer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config-file", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("opts", nargs=argparse.REMAINDER, default=[])
    args = ap.parse_args()

    cfg = get_cfg()
    cfg.merge_from_file(args.config_file)
    cfg.merge_from_list(args.opts)
    cfg.MODEL.BACKBONE.PRETRAIN = False
    # số lớp của tầng phân loại lấy từ checkpoint (tầng này không dùng khi trích đặc trưng)
    state = torch.load(cfg.MODEL.WEIGHTS, map_location="cpu")["model"]
    cfg.MODEL.HEADS.NUM_CLASSES = state["heads.weight"].shape[0]

    model = DefaultTrainer.build_model(cfg)
    left = Checkpointer(model).load(cfg.MODEL.WEIGHTS)
    del state, left
    model.eval()

    loader, num_query = DefaultTrainer.build_test_loader(cfg, "CARGO")
    feats, paths = [], []
    with torch.no_grad():
        for i, batch in enumerate(loader):
            batch["targets"] = torch.zeros_like(batch["targets"])  # không đưa danh tính thật vào mô hình
            feats.append(model(batch).float().cpu().numpy())
            paths += list(batch["img_paths"])
            if i % 20 == 0:
                print(f"  {len(paths)}/{len(loader.dataset)} anh", flush=True)
    feats = np.concatenate(feats)
    assert len(feats) == len(paths) == len(loader.dataset), "thiếu ảnh khi trích đặc trưng"
    assert np.isfinite(feats).all(), "đặc trưng có NaN/Inf, mô hình huấn luyện hỏng"

    names = [os.path.basename(p).split("_") for p in paths]   # Cam2_day_2519_320.jpg
    tmp = args.out + ".tmp.npz"
    np.savez(tmp, feats=feats, num_query=num_query,
             pids=np.array([int(n[2]) for n in names]),
             cams=np.array([int(n[0][3:]) for n in names]),
             paths=np.array(["/".join(p.split("/")[-3:]) for p in paths]))
    os.replace(tmp, args.out)
    print(f"Da ghi {args.out}: {feats.shape[0]} anh, {feats.shape[1]} chieu, {num_query} truy van")


if __name__ == "__main__":
    main()
