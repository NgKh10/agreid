#!/usr/bin/env python
# encoding: utf-8
"""Tạo bộ CARGO giả (ảnh ngẫu nhiên, đúng cấu trúc thư mục và tên file) để
kiểm thử nhanh quy trình trên CPU khi chưa có dữ liệu thật.

Dùng:  python tools/make_fake_cargo.py datasets/CARGO_fake
"""
import os
import random
import sys

import numpy as np
from PIL import Image

out = sys.argv[1] if len(sys.argv) > 1 else "datasets/CARGO_fake"
rng = np.random.default_rng(0)
random.seed(0)


def make(split, pids, per_pid):
    for pid in pids:
        color = rng.integers(0, 255, 3)
        for k in range(per_pid):
            cam = random.randint(1, 13)
            d = os.path.join(out, split, f"Cam{cam}")
            os.makedirs(d, exist_ok=True)
            img = np.clip(color + rng.normal(0, 40, (128, 64, 3)), 0, 255).astype(np.uint8)
            Image.fromarray(img).save(os.path.join(d, f"Cam{cam}_day_{pid}_{k}.jpg"))


make("train", range(1, 33), 8)
make("query", range(100, 116), 2)
make("gallery", range(100, 132), 6)
print("Da tao", out)
