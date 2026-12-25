#!/usr/bin/env python
# encoding: utf-8
"""
eval_common.py - chấm mọi mô hình theo CÙNG một cách, từ file đặc trưng.

"CARGO A<->G" trong các bài báo đang là hai cách chấm khác nhau, nên ở đây tách riêng:
  A<->G 2 chieu  truy vấn cả hai góc nhìn, gallery trộn toàn bộ (cách của VDT)
  A->G           truy vấn trên không, gallery chỉ mặt đất (cách của GSAlign, ViSA)
  G->A           chiều ngược lại
Hai cột đầu KHÔNG được so trực tiếp với nhau.

Dùng:  python tools/eval_common.py logs/compare/*/features.npz
       python tools/eval_common.py --collect logs/compare --out results/compare
"""
import argparse
import csv
import glob
import json
import os
import re
from collections import defaultdict

import numpy as np

# tên, góc nhìn truy vấn, góc nhìn gallery, bỏ ảnh đúng cùng: "cam" (camera) hay "view" (góc nhìn)
PROTOCOLS = [
    ("ALL", "AG", "AG", "cam"),
    ("G<->G", "G", "G", "cam"),
    ("A<->A", "A", "A", "cam"),
    ("A<->G 2 chieu", "AG", "AG", "view"),
    ("A->G", "A", "G", "view"),
    ("G->A", "G", "A", "view"),
]
# Rank-1 / mAP trong bài báo, đặt đúng cột theo cách chấm mà mã của tác giả dùng
PAPER = {
    "vdt": {"ALL": (64.10, 55.20), "G<->G": (82.14, 71.59), "A<->A": (82.50, 66.83), "A<->G 2 chieu": (48.12, 42.76)},
    "gsalign": {"ALL": (65.06, 57.95), "G<->G": (83.04, 73.86), "A<->A": (80.00, 65.55), "A->G": (64.89, 61.55)},
    "visa": {"ALL": (70.51, 65.46), "G<->G": (88.39, 83.90), "A<->A": (82.50, 67.78), "A->G": (71.28, 69.00)},
}


def evaluate(sim, q_pid, g_pid, q_cam, g_cam):
    """Rank-1/5/10, mAP, mINP (%). Quy ước giống fast-reid: bỏ ảnh gallery cùng người
    và cùng camera; truy vấn không còn ảnh đúng nào thì không tính."""
    ranks, aps, inps = [], [], []
    for i in range(len(q_pid)):
        order = np.argsort(-sim[i], kind="stable")
        same = g_pid[order] == q_pid[i]
        hit = same[~(same & (g_cam[order] == q_cam[i]))]
        pos = np.flatnonzero(hit)
        if len(pos) == 0:
            continue
        ranks.append(pos[0])
        aps.append(np.mean(np.arange(1, len(pos) + 1) / (pos + 1.0)))
        inps.append(len(pos) / (pos[-1] + 1.0))
    if not ranks:
        return {"queries": 0}
    ranks = np.array(ranks)
    return {"queries": len(ranks), "gallery": len(g_pid),
            **{f"Rank-{k}": float((ranks < k).mean() * 100) for k in (1, 5, 10)},
            "mAP": float(np.mean(aps) * 100), "mINP": float(np.mean(inps) * 100)}


def score_file(path):
    d = np.load(path)
    f = d["feats"].astype(np.float32)
    f /= np.maximum(np.linalg.norm(f, axis=1, keepdims=True), 1e-12)
    n = int(d["num_query"])
    pid, cam = d["pids"], d["cams"]
    view = np.where(cam <= 5, "A", "G")   # Cam1-5 trên không, Cam6-13 mặt đất
    sim = f[:n] @ f[n:].T
    res = {}
    for name, qv, gv, drop in PROTOCOLS:
        q = np.isin(view[:n], list(qv))
        g = np.isin(view[n:], list(gv))
        c = cam if drop == "cam" else view
        res[name] = evaluate(sim[np.ix_(q, g)], pid[:n][q], pid[n:][g], c[:n][q], c[n:][g])
    out = os.path.join(os.path.dirname(path), "eval_common.json")
    with open(out, "w") as fh:
        json.dump(res, fh, indent=2)
    print(f"== {path}")
    for name, r in res.items():
        if r["queries"]:
            print(f"  {name:14s} truy van {r['queries']:4d} | gallery {r['gallery']:6d} | "
                  f"Rank-1 {r['Rank-1']:6.2f} | mAP {r['mAP']:6.2f}")
    return res


def collect(log_root, out):
    runs = defaultdict(dict)
    for f in sorted(glob.glob(os.path.join(log_root, "*", "eval_common.json"))):
        name = os.path.basename(os.path.dirname(f))
        m = re.fullmatch(r"(.+)_s(\d+)", name)
        model, seed = (m.group(1), int(m.group(2))) if m else (name, 0)
        runs[model][seed] = json.load(open(f))
    if not runs:
        print(f"Chua co ket qua trong {log_root}")
        return
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    names = [p[0] for p in PROTOCOLS]
    with open(out + ".csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["model", "seed", "protocol", "queries", "Rank-1", "Rank-5", "Rank-10", "mAP", "mINP"])
        for model, seeds in runs.items():
            for seed, res in sorted(seeds.items()):
                for p in names:
                    r = res[p]
                    if r["queries"]:
                        w.writerow([model, seed, p, r["queries"]] +
                                   [round(r[k], 2) for k in ("Rank-1", "Rank-5", "Rank-10", "mAP", "mINP")])
    lines = ["Mỗi ô: Rank-1 / mAP (%). Nhiều seed: trung bình ± độ lệch chuẩn mẫu.", "",
             "| Mô hình | Seed | " + " | ".join(names) + " |", "|" + "---|" * (len(names) + 2)]

    def cell(vals):
        if not vals:
            return "–"
        v = np.array(vals)
        if len(v) == 1:
            return f"{v[0, 0]:.2f} / {v[0, 1]:.2f}"
        m, s = v.mean(0), v.std(0, ddof=1)
        return f"{m[0]:.2f}±{s[0]:.2f} / {m[1]:.2f}±{s[1]:.2f}"

    for model, seeds in runs.items():
        if model in PAPER:
            lines.append(f"| {model} (bài báo) | – | " +
                         " | ".join(cell([PAPER[model][p]] if p in PAPER[model] else []) for p in names) + " |")
        cols = [cell([(r[p]["Rank-1"], r[p]["mAP"]) for r in seeds.values() if r[p]["queries"]]) for p in names]
        lines.append(f"| {model} (nhóm chạy) | {', '.join(map(str, sorted(seeds)))} | " + " | ".join(cols) + " |")
    lines += ["", "Cột `A<->G 2 chieu` và `A->G` là hai cách chấm khác nhau, chỉ so sánh trong cùng một cột."]
    text = "\n".join(lines)
    with open(out + ".md", "w", encoding="utf-8") as fh:
        fh.write(text + "\n")
    print(text + f"\n\nDa ghi {out}.md va {out}.csv")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="*")
    ap.add_argument("--collect")
    ap.add_argument("--out", default="results/compare")
    a = ap.parse_args()
    for path in a.files:
        score_file(path)
    if a.collect:
        collect(a.collect, a.out)
