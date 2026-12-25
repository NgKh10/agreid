#!/usr/bin/env bash
# =====================================================================
#  03_setup_external.sh - tải mã CHÍNH THỨC của ViSA và GSAlign vào external/,
#  cố định đúng phiên bản đã kiểm thử. Không sửa mã của tác giả: các chỗ cần
#  vá được xử lý lúc chạy trong tools/repo_env.py.
#
#  Dùng:   bash scripts/03_setup_external.sh      (sau 00_setup_env.sh, chạy 1 lần)
# =====================================================================
set -e
cd "$(dirname "$0")/.."
mkdir -p external

fetch() {  # fetch TÊN URL COMMIT
  local d="external/$1"
  if [ ! -d "$d/.git" ]; then git init -q "$d"; git -C "$d" remote add origin "$2"; fi
  if [ "$(git -C "$d" rev-parse -q --verify HEAD 2>/dev/null)" != "$3" ]; then
    git -C "$d" fetch -q --depth 1 origin "$3"
    git -C "$d" checkout -q --detach FETCH_HEAD
  fi
  echo "  $1: $(git -C "$d" log -1 --format='%h %ad' --date=short)"
}
echo "=== Tai ma ViSA va GSAlign ==="
fetch ViSA    https://github.com/Cat-Zero/ViSA.git           22ff906c28c63144d382c160d097b0de6f4f0510
fetch GSAlign https://github.com/WHU-liqiaoqiao/GSAlign.git  61451b0ee36b9826b45542bb88413deb7d0d08a0
echo "XONG. Buoc tiep: bash scripts/04_smoke_compare.sh"
