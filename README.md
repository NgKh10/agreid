# AG-ReID: tái định danh người trên không – mặt đất (đề tài NCKH 26.V4.19)

Mã nguồn thí nghiệm của đề tài *"Nghiên cứu tái định danh đối tượng xuyên góc nhìn trên không – mặt đất"*.
Mô hình cơ sở là **VDT** (View-decoupled Transformer, CVPR 2024, [LinlyAC/VDT-AGPReID](https://github.com/LinlyAC/VDT-AGPReID), nền fast-reid),
huấn luyện và đánh giá trên bộ **CARGO** theo 4 giao thức ALL, G↔G, A↔A, A↔G.

## Chạy nhanh trên server

```bash
git clone <repo> agreid && cd agreid
bash scripts/00_setup_env.sh        # cài môi trường + tải ViT-B/16 tiền huấn luyện (1 lần)
bash scripts/01_download_data.sh    # tải CARGO vào datasets/CARGO (hoặc export CARGO_DIR=... nếu đã có)
bash scripts/02_smoke_test.sh       # chạy thử 1 epoch, kiểm tra toàn bộ quy trình (~10-30 phút)
nohup bash scripts/run_all.sh > run_all.log 2>&1 &   ;   tail -f run_all.log
```

Kết quả gom ở `results/summary.md` và `results/summary.csv`. Log từng job ở `logs/CARGO/<tên job>/train.log`.

Chọn GPU và số job song song bằng biến môi trường, ví dụ 2 GPU, mỗi GPU 2 job:

```bash
GPUS="0 1" JOBS_PER_GPU=2 nohup bash scripts/run_all.sh > run_all.log 2>&1 &
```

Bộ nhớ mỗi job VDT (batch 128, AMP) ước tính khoảng 20–25 GB VRAM (chưa đo trên GPU thật, hãy xem `nvidia-smi` lúc chạy smoke test); nếu đúng thì GPU 80 GB có thể đặt `JOBS_PER_GPU=3`.
Job bị dừng giữa chừng sẽ tự chạy tiếp từ epoch gần nhất khi gọi lại script (`--resume`, lưu `model_last.pth` mỗi epoch).

## So sánh VDT, ViSA, GSAlign

Xem [HUONG_DAN_SERVER.md](HUONG_DAN_SERVER.md): `03_setup_external.sh` → `04_smoke_compare.sh` → `40_compare.sh`, chấm chung một cách bằng `tools/eval_common.py`.

## Danh sách thí nghiệm

| Script | Job | Nội dung |
|---|---|---|
| `10_baseline.sh` | `vdt_baseline` | Tái hiện VDT với cấu hình gốc bài báo: ViT-B/16, batch 128, LR 0.008, 120 epoch, AMP |
| `20_uav_aug.sh` | `vdt_uav_p03`, `vdt_uav_p05` | VDT + tăng cường mô phỏng góc nhìn UAV (cả 3 phép), xác suất áp dụng 0.3 và 0.5 |
| `21_uav_ablation.sh` | `vdt_uav_persp`, `vdt_uav_down`, `vdt_uav_blur` | Ablation: mỗi job chỉ bật 1 phép (phối cảnh / giảm phân giải / làm mờ) |
| `run_all.sh` | cả 6 job trên | Chạy toàn bộ, chia đều lên các GPU |
| `30_eval_all.sh` | | Đánh giá lại mọi mô hình đã train (dùng khi đổi tham số re-ranking) |

Mỗi job sau khi train xong được đánh giá 4 giao thức **có và không có re-ranking k-reciprocal** (`eval_noRR.json`, `eval_RR.json`),
nên re-ranking (hướng cải tiến bổ trợ) có số liệu cho mọi mô hình mà không cần train thêm.

Siêu tham số có thể đổi bằng biến môi trường: `IMS_PER_BATCH`, `BASE_LR`, `MAX_EPOCH`, `NUM_WORKERS`, `EVAL_PERIOD`, `AMP`.
Khi giảm batch nên giảm LR tuyến tính (ví dụ batch 64 → `BASE_LR=0.004`).

## Thay đổi so với mã VDT gốc

1. **Tăng cường mô phỏng góc nhìn UAV** (`fastreid/data/transforms/uav_aug.py`, cấu hình `INPUT.UAV_AUG.*`):
   chỉ áp dụng cho ảnh mặt đất khi huấn luyện, nhãn góc nhìn giữ nguyên. Ba phép bật/tắt độc lập:
   biến đổi phối cảnh nhìn từ trên xuống, giảm phân giải 0.25–0.5 lần, Gaussian blur.
2. **Re-ranking k-reciprocal bằng PyTorch trên GPU** (`fastreid/evaluation/rerank_gpu.py`, `TEST.RERANK.IMPL "torch"`):
   bản gốc của fast-reid tạo ma trận N×N bằng numpy (N ≈ 51 nghìn ảnh với CARGO) nên rất chậm. Bản mới chia khối và chỉ tính hàng truy vấn;
   đã kiểm tra cho kết quả trùng với bản gốc (sai khác tối đa 6e-7 trên dữ liệu thử).
3. `tools/train_server.py`: sửa lỗi GradScaler khi bật AMP trên PyTorch mới (`contiguous=False`), tương thích `torch.load` của PyTorch ≥ 2.6,
   lưu `model_last.pth` mỗi epoch để chạy tiếp, ghi kết quả đánh giá ra JSON.
4. Đường dẫn CARGO đọc từ biến môi trường `CARGO_DIR` (mặc định `datasets/CARGO`), không phải sửa `cargo.py`.
5. `tools/collect_results.py` gom bảng kết quả, kèm số liệu VDT trong bài báo để so sánh.

README gốc của VDT: [docs/README_VDT_goc.md](docs/README_VDT_goc.md).

## Chạy thử trên Colab

Mở `colab/smoke_test_colab.ipynb` trên Colab (File → Open notebook → GitHub, bật *Include private repos*), làm theo phần chuẩn bị ở đầu notebook rồi *Run all*. Tùy chọn: `SMOKE_JOBS="baseline"` chỉ chạy baseline, `SKIP_RR=1` bỏ re-ranking nếu GPU thiếu bộ nhớ.

## Kiểm thử không cần GPU

```bash
python tools/make_fake_cargo.py /tmp/CARGO_fake
PYTHONPATH=tests/cpu_shim DEVICE=cpu AMP=False IMS_PER_BATCH=16 NUM_WORKERS=2 CARGO_DIR=/tmp/CARGO_fake bash scripts/02_smoke_test.sh
```

`tests/cpu_shim` chỉ thay các lệnh CUDA stream của dataloader để chạy được trên CPU, không dùng khi chạy thật.

## Giấy phép

Mã nguồn kế thừa VDT / fast-reid theo Apache License 2.0 (xem `LICENSE`). Bộ dữ liệu CARGO chỉ dùng cho mục đích học thuật.
