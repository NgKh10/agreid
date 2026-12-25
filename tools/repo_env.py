# encoding: utf-8
"""
repo_env.py - chọn mã mô hình (VDT trong repo này, hoặc ViSA / GSAlign trong
external/) mà KHÔNG sửa mã của tác giả. Phải import trước mọi "from fastreid ...".

Biến môi trường:
  FASTREID_ROOT  thư mục chứa gói fastreid cần dùng (mặc định: repo hiện tại)
  CARGO_DIR      thư mục CARGO (có train/ query/ gallery/)
  SEED           số nguyên; bỏ trống = giữ cách đặt seed của từng repo
"""
import importlib.util
import os
import sys
import types

ROOT = os.path.abspath(os.environ.get("FASTREID_ROOT", "."))
sys.path.insert(0, ROOT)

import torch

# PyTorch >= 2.6 mặc định torch.load(weights_only=True) -> checkpoint fast-reid
# (có state của scheduler) có thể không nạp được. Trả về hành vi cũ.
_orig_torch_load = torch.load


def _torch_load_compat(*args, **kwargs):
    kwargs.setdefault('weights_only', False)
    return _orig_torch_load(*args, **kwargs)


torch.load = _torch_load_compat


def _stub_missing_modules():
    """Bản GSAlign công bố thiếu một file backbone và để trống regnet/__init__.py nên
    không import được; kornia được import nhưng không dùng. Các phần này không thuộc
    mô hình GSAlign, chỉ cần tên giả để import đi qua."""
    bb = os.path.join(ROOT, "fastreid", "modeling", "backbones")
    if not os.path.isfile(os.path.join(bb, "vision_transformer_multiview_onebranch.py")):
        return
    init = open(os.path.join(bb, "__init__.py"), encoding="utf-8").read()
    pkg = "fastreid.modeling.backbones."
    if "vision_transformer_multiview_SeCap" in init and \
            not os.path.isfile(os.path.join(bb, "vision_transformer_multiview_SeCap.py")):
        m = types.ModuleType(pkg + "vision_transformer_multiview_SeCap")
        m.build_multiview_vit_backbone_SeCap = None
        sys.modules[m.__name__] = m
    rg = os.path.join(bb, "regnet", "__init__.py")
    if os.path.isfile(rg) and "build_regnet_backbone" not in open(rg, encoding="utf-8").read():
        m = types.ModuleType(pkg + "regnet")
        m.build_regnet_backbone = m.build_effnet_backbone = None
        sys.modules[m.__name__] = m
    src = open(os.path.join(bb, "vision_transformer_multiview_onebranch.py"), encoding="utf-8").read()
    if "import kornia" in src and importlib.util.find_spec("kornia") is None:
        sys.modules["kornia"] = types.ModuleType("kornia")


_stub_missing_modules()

if not torch.cuda.is_available():  # ViSA ghi cứng device='cuda'; chỉ cần khi kiểm thử trên CPU
    _eye = torch.eye

    def _eye_cpu(*a, **k):
        if str(k.get("device", "")).startswith("cuda"):
            k["device"] = "cpu"
        return _eye(*a, **k)

    torch.eye = _eye_cpu

import fastreid
import fastreid.engine.defaults as _defaults
from fastreid.data.datasets import DATASET_REGISTRY

assert os.path.abspath(fastreid.__file__).startswith(ROOT + os.sep), \
    f"Đang dùng nhầm fastreid ở {fastreid.__file__}, cần bản trong {ROOT}"

if os.environ.get("CARGO_DIR"):  # osp.join(root, <đường dẫn tuyệt đối>) = chính đường dẫn đó
    for _name in ("CARGO", "CARGO_GG", "CARGO_AA", "CARGO_AG", "CARGO_GA"):
        if _name in DATASET_REGISTRY._obj_map:
            DATASET_REGISTRY.get(_name).dataset_dir = os.path.abspath(os.environ["CARGO_DIR"])

if os.environ.get("SEED", "") != "":
    from fastreid.utils.env import seed_all_rng as _seed

    def _fixed_seed(*_a, **_k):
        _seed(int(os.environ["SEED"]))

    _defaults.seed_all_rng = _fixed_seed
