#!/usr/bin/env bash
# 在有 Docker 的 Linux 机器上执行：构建 -> 记录大小 -> 导出 tar.gz -> 断网运行 -> 核对。
# 用法：bash build_and_test.sh
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJ="$(cd "$HERE/../.." && pwd)"            # 无人机图像/
INPUT="$PROJ/repro_20261201/local_input"      # 296 查询的模拟官方输入（只读挂载）
OUT="$HERE/container_out"
IMAGE="qiyuan-drone:r3"
TARBALL="$HERE/qiyuan-drone-r3.tar.gz"

mkdir -p "$OUT"

echo "== 1/5 build =="
docker build -t "$IMAGE" "$PROJ"

echo "== 2/5 image size =="
BYTES="$(docker image inspect "$IMAGE" --format '{{.Size}}')"
echo "size_bytes=$BYTES  size_MB=$((BYTES / 1000000))"

echo "== 3/5 export =="
docker save "$IMAGE" | gzip > "$TARBALL"
ls -lh "$TARBALL"

echo "== 4/5 run offline, read-only input =="
START="$(date +%s)"
docker run --rm --network none \
  -v "$INPUT:/input_path:ro" \
  -v "$OUT:/output_path" \
  "$IMAGE"
END="$(date +%s)"
echo "wall_seconds=$((END - START))"

echo "== 5/5 verify =="
python3 "$HERE/check_pred.py" --pred "$OUT/pred.json" --expected "$HERE/expected_77_pred.json"

echo "== all done =="
echo "image=$IMAGE  tarball=$TARBALL  output=$OUT/pred.json"
