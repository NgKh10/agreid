#!/usr/bin/env bash
# =====================================================================
#  01_download_data.sh - tải và kiểm tra bộ CARGO (~ 108 nghìn ảnh).
#    Mặc định giải nén vào datasets/CARGO.
#    Nếu server đã có CARGO ở chỗ khác:  export CARGO_DIR=/duong/dan/CARGO
#    (thư mục chứa train/ query/ gallery/) rồi bỏ qua bước tải.
#
#  Dùng:   bash scripts/01_download_data.sh
# =====================================================================
set -e
source "$(dirname "$0")/common.sh"

GDRIVE_ID="1yDjyH0VtW7efxP3vgQjIqTx2oafCB67t"   # link Google Drive của tác giả VDT

if [ ! -d "$CARGO_DIR/train" ]; then
  mkdir -p datasets
  if [ ! -f datasets/CARGO.zip ]; then
    echo "=== Tai CARGO.zip tu Google Drive ==="
    $PY -m gdown --fuzzy "https://drive.google.com/file/d/$GDRIVE_ID/view" -O datasets/CARGO.zip
  fi
  echo "=== Giai nen ==="
  unzip -q -o datasets/CARGO.zip -d datasets/
  # zip có thể chứa thêm 1 cấp thư mục: tìm thư mục có train/query/gallery
  found=$(find datasets -maxdepth 3 -type d -name train -printf '%h\n' | head -1)
  if [ -n "$found" ] && [ "$found" != "$CARGO_DIR" ] && [ ! -e "$CARGO_DIR" ]; then
    ln -s "$(cd "$found" && pwd)" "$CARGO_DIR"
  fi
fi

echo "CARGO_DIR = $CARGO_DIR"
ok=1
for pair in train:51451 query:312 gallery:50712; do
  split=${pair%%:*}; expect=${pair##*:}
  n=$(find "$CARGO_DIR/$split" -name '*.jpg' | wc -l)
  printf "  %-8s %6d anh (ky vong %d)\n" "$split" "$n" "$expect"
  [ "$n" -eq "$expect" ] || ok=0
done
[ $ok -eq 1 ] && echo "OK. Buoc tiep: bash scripts/02_smoke_test.sh" || echo "[CANH BAO] So anh khong khop, kiem tra lai du lieu."
