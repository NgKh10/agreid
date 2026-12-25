# Chạy VDT, ViSA, GSAlign trên server

Chỉ cần copy từng khối lệnh, theo đúng thứ tự.

## 1. Cài đặt (làm 1 lần)

```bash
git clone -b so-sanh-vdt-visa-gsalign https://github.com/NgKh10/agreid.git && cd agreid
bash scripts/00_setup_env.sh        # thư viện + ViT-B/16
bash scripts/01_download_data.sh    # CARGO; nếu đã có sẵn: export CARGO_DIR=/duong/dan/CARGO
bash scripts/03_setup_external.sh   # mã chính thức của ViSA và GSAlign
```

## 2. Chạy thử 1 epoch

```bash
bash scripts/04_smoke_compare.sh
```

Đạt khi thấy `=== SMOKE COMPARE OK ===`. Script in bộ nhớ GPU tối đa của từng mô hình (`max_gpu_mem_gb`).

## 3. Chạy thật

```bash
nohup bash scripts/40_compare.sh > run_compare.log 2>&1 &
tail -f run_compare.log
```

Kết quả: `results/compare.md` (bảng) và `results/compare.csv`. Bị ngắt giữa chừng thì gọi lại đúng lệnh đó, job chạy tiếp từ epoch gần nhất.

| Muốn | Lệnh |
|---|---|
| Chỉ VDT trước | `MODELS="vdt" bash scripts/40_compare.sh` |
| Thêm seed 1 và 2 (bảng tự gộp) | `SEEDS="1 2" bash scripts/40_compare.sh` |
| 2 GPU | `GPUS="0 1" bash scripts/40_compare.sh` |
| 2 job trên 1 GPU | `JOBS_PER_GPU=2 bash scripts/40_compare.sh` |
| GPU thiếu bộ nhớ | `MODELS="visa" IMS_PER_BATCH=128 bash scripts/40_compare.sh` (ghi lại vào báo cáo vì khác cấu hình gốc) |

## 4. Gửi lại cho nhóm

`results/`, và trong mỗi thư mục `logs/compare/<mô hình>_s<seed>/`: `features.npz`, `eval_common.json`, `config.yaml`, `train.log`, `model_last.pth`.
Có `features.npz` là chấm lại và phân tích được trên máy cá nhân, không cần GPU: `python tools/eval_common.py <đường dẫn>/features.npz`.

## Cấu hình mặc định

Lấy theo mã tác giả công bố; ba mô hình đều dùng epoch cuối, không chọn epoch theo điểm trên tập kiểm thử.

| Mô hình | Batch | LR | Epoch | Mã |
|---|---|---|---|---|
| VDT | 128 | 0.008 | 120 | repo này |
| ViSA | 256 | 0.008 | 120 | [Cat-Zero/ViSA](https://github.com/Cat-Zero/ViSA) `22ff906` |
| GSAlign | 128 | 0.008 | 150 | [WHU-liqiaoqiao/GSAlign](https://github.com/WHU-liqiaoqiao/GSAlign) `61451b0` |

**Lưu ý GSAlign:** bài báo ghi AdamW, LR 3.5e-4, batch 64, 120 epoch, còn mã công bố dùng SGD, LR 0.008, batch 128, 150 epoch. Ở đây theo mã, nên điểm có thể khác bài báo.
Bản mã này cũng thiếu file không thuộc mô hình; `tools/repo_env.py` thay bằng tên giả lúc chạy, không sửa mã tác giả.

## Cách chấm

`tools/eval_common.py` chấm cả ba mô hình như nhau và tách "A↔G" thành: hai chiều (cách của VDT), A→G (cách của GSAlign, ViSA) và G→A.
Chỉ so sánh trong cùng một cột.

## Đã kiểm thử đến đâu

Trên CPU với CARGO giả: cả ba mô hình chạy hết huấn luyện 1 epoch, trích đặc trưng, chấm điểm; điểm trùng với mã chấm gốc của từng repo.
**Chưa chạy trên GPU và chưa chạy với CARGO thật**, nên bắt buộc chạy bước 2 trước bước 3.
