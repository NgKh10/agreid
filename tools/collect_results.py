#!/usr/bin/env python
# encoding: utf-8
"""Gom kết quả eval_noRR.json / eval_RR.json của mọi thí nghiệm thành bảng.

Dùng:  python tools/collect_results.py [--log-root logs/CARGO] [--out results/summary]
Ghi ra <out>.csv và <out>.md (mỗi dòng = 1 thí nghiệm x 1 chế độ re-ranking).
"""
import argparse
import csv
import glob
import json
import os

PROTOCOLS = [("CARGO", "ALL"), ("CARGO_GG", "G<->G"), ("CARGO_AA", "A<->A"), ("CARGO_AG", "A<->G")]
PAPER = {"ALL": (64.10, 55.20), "G<->G": (82.14, 71.59), "A<->A": (82.50, 66.83), "A<->G": (48.12, 42.76)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log-root", default="logs/CARGO")
    ap.add_argument("--out", default="results/summary")
    args = ap.parse_args()

    rows = []
    for f in sorted(glob.glob(os.path.join(args.log_root, "*", "eval_*.json"))):
        name = os.path.basename(os.path.dirname(f))
        rr = "RR" if f.endswith("eval_RR.json") else "noRR"
        res = json.load(open(f))
        row = {"experiment": name, "rerank": rr}
        prog = os.path.join(os.path.dirname(f), "progress.json")
        row["epochs"] = json.load(open(prog))["epoch_done"] if os.path.exists(prog) else ""
        for key, proto in PROTOCOLS:
            r = res.get(key, {})
            row[f"{proto} R1"] = round(r.get("Rank-1", float("nan")), 2)
            row[f"{proto} mAP"] = round(r.get("mAP", float("nan")), 2)
        rows.append(row)

    if not rows:
        print(f"Chua co ket qua trong {args.log_root}")
        return
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    cols = list(rows[0].keys())
    with open(args.out + ".csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)

    paper = {"experiment": "VDT (bai bao)", "rerank": "noRR", "epochs": 120}
    for _, proto in PROTOCOLS:
        paper[f"{proto} R1"], paper[f"{proto} mAP"] = PAPER[proto]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in [paper] + rows:
        lines.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    md = "\n".join(lines)
    open(args.out + ".md", "w").write(md + "\n")
    print(md)
    print(f"\nDa ghi {args.out}.csv va {args.out}.md")


if __name__ == "__main__":
    main()
