# encoding: utf-8
"""
Tăng cường dữ liệu mô phỏng góc nhìn UAV (đề tài 26.V4.19).

Áp dụng cho ẢNH MẶT ĐẤT (viewid == 'Ground') khi huấn luyện, TRƯỚC chuỗi
tăng cường gốc của fast-reid (resize, pad+crop, flip, random erasing).
Nhãn góc nhìn của ảnh được giữ nguyên ('Ground') để không làm sai view loss.

Ba phép biến đổi, bật/tắt độc lập để làm ablation:
  1. PERSPECTIVE: biến đổi phối cảnh nhìn từ trên xuống (đáy ảnh co lại,
     phần đầu vai to ra tương đối) -> chênh lệch góc nhìn.
  2. DOWNSCALE: thu nhỏ ảnh 0.25-0.5 lần rồi phóng lại kích thước cũ
     -> chênh lệch độ phân giải (người ở xa).
  3. BLUR: Gaussian blur -> rung và chuyển động của UAV.
"""

import random

from PIL import Image, ImageFilter
import torchvision.transforms.functional as TF


class UAVViewAugment(object):
    def __init__(self, prob=0.5,
                 perspective=True, persp_prob=1.0, persp_strength=0.3,
                 downscale=True, down_prob=0.5, down_range=(0.25, 0.5),
                 blur=True, blur_prob=0.5, blur_sigma=(0.5, 1.5),
                 fill=(127, 127, 127)):
        self.prob = prob
        self.perspective = perspective
        self.persp_prob = persp_prob
        self.persp_strength = persp_strength
        self.downscale = downscale
        self.down_prob = down_prob
        self.down_range = tuple(down_range)
        self.blur = blur
        self.blur_prob = blur_prob
        self.blur_sigma = tuple(blur_sigma)
        self.fill = tuple(int(v) for v in fill)

    # ---- từng phép biến đổi ----
    def _perspective(self, img):
        w, h = img.size
        s = random.uniform(0.3, 1.0) * self.persp_strength
        dx = int(round(s * w / 2))        # đáy ảnh co vào hai bên
        dy = int(round(s * 0.25 * h))     # đỉnh ảnh hơi giãn ra (đầu to hơn)
        start = [[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]]
        end = [[-dx // 2, -dy], [w - 1 + dx // 2, -dy],
               [w - 1 - dx, h - 1], [dx, h - 1]]
        return TF.perspective(img, start, end,
                              interpolation=TF.InterpolationMode.BILINEAR,
                              fill=list(self.fill))

    def _downscale(self, img):
        w, h = img.size
        r = random.uniform(*self.down_range)
        small = img.resize((max(1, int(w * r)), max(1, int(h * r))), Image.BILINEAR)
        return small.resize((w, h), Image.BILINEAR)

    def _blur(self, img):
        return img.filter(ImageFilter.GaussianBlur(radius=random.uniform(*self.blur_sigma)))

    def __call__(self, img):
        if random.random() >= self.prob:
            return img
        if self.perspective and random.random() < self.persp_prob:
            img = self._perspective(img)
        if self.downscale and random.random() < self.down_prob:
            img = self._downscale(img)
        if self.blur and random.random() < self.blur_prob:
            img = self._blur(img)
        return img

    def __repr__(self):
        return (f"{self.__class__.__name__}(prob={self.prob}, perspective={self.perspective}"
                f"(p={self.persp_prob}, s={self.persp_strength}), downscale={self.downscale}"
                f"(p={self.down_prob}, r={self.down_range}), blur={self.blur}"
                f"(p={self.blur_prob}, sigma={self.blur_sigma}))")


def build_uav_augment(cfg):
    """Trả về UAVViewAugment nếu INPUT.UAV_AUG.ENABLED, ngược lại None."""
    c = cfg.INPUT.UAV_AUG
    if not c.ENABLED:
        return None
    return UAVViewAugment(
        prob=c.PROB,
        perspective=c.PERSPECTIVE, persp_prob=c.PERSP_PROB, persp_strength=c.PERSP_STRENGTH,
        downscale=c.DOWNSCALE, down_prob=c.DOWN_PROB, down_range=c.DOWN_RANGE,
        blur=c.BLUR, blur_prob=c.BLUR_PROB, blur_sigma=c.BLUR_SIGMA,
    )
