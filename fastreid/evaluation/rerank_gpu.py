# encoding: utf-8
"""
Re-ranking k-reciprocal (Zhong và cộng sự, CVPR 2017) cài lại bằng PyTorch.

Bản gốc của fast-reid (fastreid/utils/compute_dist.py::compute_jaccard_distance)
tạo ma trận N x N bằng numpy và lặp Python qua N ảnh, với CARGO (N ~ 51 nghìn)
rất chậm và tốn RAM. Bản này:
  * tìm k láng giềng bằng nhân ma trận theo khối trên GPU,
  * tìm láng giềng tương hỗ và mở rộng tập láng giềng bằng phép toán vectơ,
  * giữ V (N x N, float16) trên GPU (~5 GB với N = 51k),
  * chỉ tính khoảng cách Jaccard cho các hàng truy vấn (q x g), không cần N x N.
Kết quả bám sát bản fast-reid (cùng k1, k2, cùng trọng số softmax(-d^2)).
"""

import logging

import torch

logger = logging.getLogger(__name__)


def _knn(feat, k, chunk=4096):
    """Chỉ số k láng giềng gần nhất (theo khoảng cách Euclid), kể cả chính nó."""
    n = feat.size(0)
    sq = (feat * feat).sum(1)
    out = torch.empty((n, k), dtype=torch.long, device=feat.device)
    for s in range(0, n, chunk):
        e = min(n, s + chunk)
        d = sq[s:e, None] + sq[None, :] - 2.0 * feat[s:e] @ feat.t()
        # đảm bảo chính nó đứng đầu (giống faiss khi các điểm không trùng nhau)
        d[torch.arange(e - s, device=feat.device), torch.arange(s, e, device=feat.device)] = -1.0
        out[s:e] = torch.topk(d, k, dim=1, largest=False).indices
    return out


def _reciprocal(rank, k, chunk=8192):
    """Mặt nạ (n x k): rank[i, j] là láng giềng tương hỗ của i."""
    n = rank.size(0)
    r = rank[:, :k]
    mask = torch.empty((n, k), dtype=torch.bool, device=rank.device)
    for s in range(0, n, chunk):
        e = min(n, s + chunk)
        ids = torch.arange(s, e, device=rank.device)[:, None, None]
        mask[s:e] = (r[r[s:e]] == ids).any(-1)
    return mask


@torch.no_grad()
def jaccard_query_gallery(query_feat, gallery_feat, k1=20, k2=6, device=None, chunk=1024):
    """Trả về ma trận khoảng cách Jaccard (num_query x num_gallery), numpy float32."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    feat = torch.cat([query_feat, gallery_feat], 0).float().to(device)
    nq, n = query_feat.size(0), feat.size(0)
    kh = int(round(k1 / 2)) + 1
    vdtype = torch.float16 if device.type == "cuda" else torch.float32
    logger.info(f"Re-ranking (torch, {device}): N={n}, k1={k1}, k2={k2}")

    rank = _knn(feat, max(k1, kh, k2))
    rec = _reciprocal(rank, k1)        # n x k1
    rec_h = _reciprocal(rank, kh)      # n x kh
    r1 = torch.where(rec, rank[:, :k1], torch.full_like(rank[:, :k1], -1))   # -1 = không có
    rh = torch.where(rec_h, rank[:, :kh], torch.full_like(rank[:, :kh], -1))
    nh = rec_h.sum(1)                  # kích thước tập tương hỗ k1/2 của mỗi điểm

    V = torch.zeros((n, n), dtype=vdtype, device=device)
    for s in range(0, n, chunk):
        e = min(n, s + chunk)
        b = e - s
        R = r1[s:e]                                  # b x k1   (tập R(i, k1))
        cand = R.clamp(min=0)
        H = rh[cand]                                 # b x k1 x kh  (R(c, k1/2))
        inter = ((H[..., None] == R[:, None, None, :]) & (H[..., None] >= 0)).any(-1).sum(-1)  # b x k1
        keep = (R >= 0) & (inter.float() > (2.0 / 3.0) * nh[cand].float())
        H = torch.where(keep[..., None], H, torch.full_like(H, -1))
        idx = torch.cat([R, H.reshape(b, -1)], 1)    # b x (k1 + k1*kh), có -1 và trùng lặp
        valid = idx >= 0
        # bỏ trùng lặp: đánh dấu vào hàng nhị phân rồi lấy lại
        M = torch.zeros((b, n), dtype=torch.bool, device=device)
        rows = torch.arange(b, device=device)[:, None].expand_as(idx)
        M[rows[valid], idx[valid]] = True
        # trọng số softmax(-d^2) trên tập mở rộng (giống fast-reid)
        f = feat[s:e]
        d2 = (f * f).sum(1, keepdim=True) + (feat * feat).sum(1)[None, :] - 2.0 * f @ feat.t()
        d2 = d2.masked_fill(~M, float("inf"))
        V[s:e] = torch.softmax(-d2, dim=1).to(vdtype)
        del M, d2

    if k2 != 1:
        Vq = torch.empty_like(V)
        nb = rank[:, :k2]
        for s in range(0, n, chunk):
            e = min(n, s + chunk)
            Vq[s:e] = V[nb[s:e]].float().mean(1).to(vdtype)
        V = Vq
        del Vq

    jac = torch.empty((nq, n - nq), dtype=torch.float32, device=device)
    for i in range(nq):
        nz = torch.nonzero(V[i], as_tuple=True)[0]
        vi = V[i, nz].float()                              # |nz|
        tmin = torch.minimum(V[nq:, nz].float(), vi[None, :]).sum(1)   # g
        jac[i] = 1.0 - tmin / (2.0 - tmin)
    del V
    return jac.clamp_(min=0).cpu().numpy()
