#!/usr/bin/env python
# encoding: utf-8
"""
train_server.py - huấn luyện / đánh giá VDT (fast-reid) cho đề tài 26.V4.19.

Khác với tools/train_net.py gốc:
  1. Optimizer dựng với contiguous=False (sửa lỗi "No inf checks were recorded
     for this optimizer" của GradScaler khi bật AMP trên PyTorch mới).
  2. Lưu model_last.pth sau MỖI epoch và trỏ last_checkpoint vào đó, nên
     --resume luôn chạy tiếp từ epoch gần nhất (bản gốc chỉ lưu model_best).
  3. (Tùy chọn) dừng an toàn khi hết ngân sách thời gian (--time-budget-hours),
     dùng khi chạy trên Colab/Kaggle có giới hạn giờ. Mặc định 0 = không giới hạn.
  4. --eval-only ghi kết quả các giao thức (ALL, G<->G, A<->A, A<->G) ra file
     JSON (--result-name) trong OUTPUT_DIR, để tools/collect_results.py gom bảng.
  5. --no-eval: chỉ huấn luyện và lưu model_last.pth, không chấm điểm trong lúc train
     (dùng khi so sánh nhiều mô hình; điểm do tools/eval_common.py chấm chung).
"""

import json
import logging
import os
import sys
import time

import torch

import repo_env  # chọn VDT / ViSA / GSAlign theo FASTREID_ROOT, đặt seed; phải đứng trước fastreid
from fastreid.config import get_cfg
from fastreid.engine import hooks
from fastreid.engine import DefaultTrainer, default_argument_parser, default_setup, launch
from fastreid.engine.train_loop import HookBase
from fastreid.solver import build_optimizer
from fastreid.utils.checkpoint import Checkpointer


class TimeBudgetReached(Exception):
    pass


class SaveLastHook(HookBase):
    """Lưu model_last.pth sau mỗi epoch (ghi đè) + progress.json."""

    def after_epoch(self):
        t = self.trainer
        t.checkpointer.save("model_last", epoch=t.epoch)
        with open(os.path.join(t.cfg.OUTPUT_DIR, "progress.json"), "w") as f:
            info = {"epoch_done": t.epoch + 1, "max_epoch": t.max_epoch,
                    "time": time.strftime("%Y-%m-%d %H:%M:%S")}
            if torch.cuda.is_available():
                # bộ nhớ GPU tối đa của job này, để ước lượng số job chạy song song trên 1 GPU
                info["max_gpu_mem_gb"] = round(torch.cuda.max_memory_reserved() / 1024 ** 3, 2)
            json.dump(info, f)


class TimeBudgetHook(HookBase):
    """Dừng sau epoch nếu epoch tiếp theo có thể vượt ngân sách thời gian."""

    def __init__(self, budget_hours):
        self.budget = budget_hours * 3600.0
        self.t0 = time.time()
        self.last = None

    def before_epoch(self):
        self.last = time.time()

    def after_epoch(self):
        now = time.time()
        epoch_time = now - self.last
        used = now - self.t0
        # chừa thêm 1 epoch + 15 phút để đánh giá/lưu Output
        if self.trainer.epoch + 1 < self.trainer.max_epoch and \
                used + epoch_time + 900 > self.budget:
            logging.getLogger("fastreid").info(
                f"[TimeBudget] Đã dùng {used / 3600:.2f} giờ, dừng sau epoch "
                f"{self.trainer.epoch + 1}. Phiên sau chạy lại với --resume.")
            raise TimeBudgetReached()


class FixedVDTTrainer(DefaultTrainer):
    time_budget_hours = 0.0
    no_eval = False

    @classmethod
    def build_optimizer(cls, cfg, model):
        return build_optimizer(cfg, model, contiguous=False)

    def build_hooks(self):
        ret = super().build_hooks()
        if self.no_eval:
            ret = [h for h in ret if not isinstance(h, (hooks.EvalHook, hooks.PeriodicCheckpointer))]
        ret.append(SaveLastHook())
        if self.time_budget_hours > 0:
            ret.append(TimeBudgetHook(self.time_budget_hours))
        return ret


def setup(args):
    cfg = get_cfg()
    cfg.merge_from_file(args.config_file)
    cfg.merge_from_list(args.opts)
    cfg.freeze()
    default_setup(cfg, args)
    return cfg


def to_float(d):
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out[k] = to_float(v)
        else:
            try:
                out[k] = float(v)
            except (TypeError, ValueError):
                out[k] = v
    return out


def main(args):
    cfg = setup(args)

    if args.eval_only:
        cfg.defrost()
        cfg.MODEL.BACKBONE.PRETRAIN = False
        model = FixedVDTTrainer.build_model(cfg)
        Checkpointer(model).load(cfg.MODEL.WEIGHTS)
        res = FixedVDTTrainer.test(cfg, model)
        if len(cfg.DATASETS.TESTS) == 1:
            res = {cfg.DATASETS.TESTS[0]: res}
        out = os.path.join(cfg.OUTPUT_DIR, args.result_name)
        with open(out, "w") as f:
            json.dump(to_float(res), f, indent=2)
        print(f"Đã ghi kết quả vào {out}")
        return res

    FixedVDTTrainer.time_budget_hours = args.time_budget_hours
    FixedVDTTrainer.no_eval = args.no_eval
    trainer = FixedVDTTrainer(cfg)
    trainer.resume_or_load(resume=args.resume)
    if trainer.start_epoch >= trainer.max_epoch:
        print(f"Đã huấn luyện đủ {trainer.max_epoch} epoch, không cần chạy tiếp.")
        return None
    if args.no_eval:
        trainer._last_eval_results = {}  # fast-reid đòi có kết quả chấm điểm khi train xong
    try:
        return trainer.train()
    except TimeBudgetReached:
        print("Dừng do hết ngân sách thời gian. Checkpoint model_last.pth đã được lưu.")
        return None


if __name__ == "__main__":
    parser = default_argument_parser()
    parser.add_argument("--time-budget-hours", type=float, default=0.0,
                        help="0 = không giới hạn")
    parser.add_argument("--result-name", default="eval_results.json")
    parser.add_argument("--no-eval", action="store_true", help="không chấm điểm khi huấn luyện")
    args = parser.parse_args()
    print("Command Line Args:", args)
    launch(main, args.num_gpus, num_machines=args.num_machines,
           machine_rank=args.machine_rank, dist_url=args.dist_url, args=(args,))
