#!/usr/bin/env bash
# =====================================================================
#  00_setup_env.sh - cài môi trường (chạy 1 lần trên server).
#    * tạo venv .venv (bỏ qua nếu đặt NO_VENV=1, ví dụ trên Colab / conda)
#    * cài thư viện, biên dịch bộ đánh giá Cython
#    * tải trọng số ViT-B/16 tiền huấn luyện ImageNet
#
#  Dùng:   bash scripts/00_setup_env.sh
#  PyTorch: nếu server đã có torch hợp với CUDA thì giữ nguyên; nếu chưa,
#  script cài bản mặc định từ PyPI. Muốn chọn bản CUDA cụ thể:
#     TORCH_INDEX=https://download.pytorch.org/whl/cu121 bash scripts/00_setup_env.sh
# =====================================================================
set -e
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; cd "$ROOT"

if [ -z "${NO_VENV:-}" ]; then
  [ -d .venv ] || python3 -m venv .venv --system-site-packages
  source .venv/bin/activate
fi
python -m pip install -q --upgrade pip

if ! python -c "import torch, torchvision" 2>/dev/null; then
  if [ -n "${TORCH_INDEX:-}" ]; then
    pip install torch torchvision --index-url "$TORCH_INDEX"
  else
    pip install torch torchvision
  fi
fi
pip install -q -r requirements.txt

python - <<'PY'
import torch
print("torch", torch.__version__, "| CUDA", torch.version.cuda, "| GPU:", torch.cuda.is_available())
for i in range(torch.cuda.device_count()):
    print(f"  GPU {i}: {torch.cuda.get_device_name(i)}")
PY

echo "=== Bien dich bo danh gia Cython ==="
( cd fastreid/evaluation/rank_cylib && rm -f *.so && make all > /dev/null 2>&1 ) || true
ls fastreid/evaluation/rank_cylib/*.so >/dev/null 2>&1 && echo "  OK" || echo "  [CANH BAO] chua bien dich duoc, fast-reid se dung ban Python (cham hon)"

echo "=== Tai trong so ViT-B/16 (ImageNet) ==="
mkdir -p pretrained
W=pretrained/jx_vit_base_p16_224-80ecf9dd.pth
[ -f "$W" ] || wget -q -O "$W" https://github.com/rwightman/pytorch-image-models/releases/download/v0.1-vitjx/jx_vit_base_p16_224-80ecf9dd.pth
ls -lh "$W"
echo "XONG. Buoc tiep: bash scripts/01_download_data.sh"
