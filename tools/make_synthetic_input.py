"""生成一个极小的、符合官网目录规范的合成输入，用于容器冒烟测试。

不需要原始数据包，输出结构与 local_input/ 完全一致：
  <out>/images/     合成的 1600x1600 PNG 大图
  <out>/patches/    从上述大图裁出的 128x128 PNG 查询图块
  <out>/info.json   [{"image_id", "file_name", "width", "height"}, ...]
  <out>/queries.json [{"query_id", "type", "image_patch"}, ...]

随机种子固定，同一版本 numpy/opencv 下重复生成结果一致。图块从大图原位裁出，
因此精确锚点必然命中，输出可用于判定「容器内链路是否跑通、是否与宿主机一致」。

用法（镜像内执行，宿主机无需装 Python 依赖）：
  docker run --rm -v "$PWD:/repo" qiyuan-drone:r3 \
      python /repo/tools/make_synthetic_input.py --out /repo/synthetic_input
"""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np

PATCH = 128


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("synthetic_input"))
    parser.add_argument("--images", type=int, default=6)
    parser.add_argument("--patches", type=int, default=8)
    parser.add_argument("--size", type=int, default=800)
    args = parser.parse_args()
    if args.images < 5:
        raise SystemExit("run.py 要求至少 5 张图库图片")
    if args.size <= PATCH or args.size % 8:
        raise SystemExit("size 必须是 8 的整数倍且大于 128")

    images_dir = args.out / "images"
    patches_dir = args.out / "patches"
    images_dir.mkdir(parents=True, exist_ok=True)
    patches_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(20261201)
    info = []
    names = []
    for index in range(1, args.images + 1):
        file_name = f"syn_{index:02d}.png"
        coarse = rng.random((args.size // 8, args.size // 8, 3))
        smooth = cv.resize(coarse, (args.size, args.size), interpolation=cv.INTER_LINEAR)
        noisy = smooth * 255 + rng.normal(0, 3, smooth.shape)
        image = np.clip(noisy, 0, 255).astype(np.uint8)
        cv.imwrite(str(images_dir / file_name), image)
        names.append(file_name)
        info.append({"image_id": index, "file_name": file_name,
                     "width": args.size, "height": args.size})

    queries = []
    for index in range(1, args.patches + 1):
        source = cv.imread(str(images_dir / names[(index - 1) % len(names)]))
        x = int(rng.integers(0, args.size - PATCH + 1))
        y = int(rng.integers(0, args.size - PATCH + 1))
        patch_name = f"syn_p{index:02d}.png"
        cv.imwrite(str(patches_dir / patch_name), source[y:y + PATCH, x:x + PATCH])
        queries.append({"query_id": index, "type": "grounding",
                        "image_patch": f"patches/{patch_name}"})

    (args.out / "info.json").write_text(
        json.dumps(info, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    (args.out / "queries.json").write_text(
        json.dumps(queries, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"info.json: {len(info)} images; queries.json: {len(queries)} queries")
    print(f"output dir: {args.out}")


if __name__ == "__main__":
    main()
