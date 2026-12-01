"""从训练包 ZIP 生成模拟官网评测目录 local_input/。

目录结构(按官网《提交规范与技术指引》,grounding 赛道):
  local_input/
    images/    77 张验证大图(文件名保持原样)
    patches/   296 张 128x128 查询图块
    info.json   [{"image_id", "file_name", "width", "height"}, ...]
    queries.json [{"query_id", "type", "image_patch"}, ...]  # 官网字段,不含 image_id

编号规则与 validate.py 完全一致:
  image_id = 按 file_name 排序后 1..77;query_id = 按 patch 文件名排序后 1..296。
因此 run.py 在 local_input 上的 pred.json 可与 validate.py 指标直接对照。

queries.json 的 type 字段官方未给出取值样例,这里填 "grounding"(本赛道 topic);
run.py 不读取该字段,取值不影响推理行为。
"""

import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import cv2 as cv
import numpy as np


def decode_image(data):
    image = cv.imdecode(np.frombuffer(data, dtype=np.uint8), cv.IMREAD_COLOR)
    if image is None:
        raise ValueError("Unable to decode image")
    return image


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "local_input")
    args = parser.parse_args()

    images_dir = args.out / "images"
    patches_dir = args.out / "patches"
    images_dir.mkdir(parents=True, exist_ok=True)
    patches_dir.mkdir(parents=True, exist_ok=True)

    with ZipFile(args.archive) as archive:
        names = sorted(archive.namelist())
        label_files = [name for name in names if name.endswith("/val/patch_gt.json")]
        if len(label_files) != 1:
            raise ValueError("Expected one val/patch_gt.json in the archive")
        val_prefix = label_files[0].removesuffix("patch_gt.json")
        annotation = json.loads(archive.read(label_files[0]))

        image_paths = [
            name for name in names
            if name.startswith(val_prefix + "images/") and not name.endswith("/")
        ]
        info = []
        for index, path in enumerate(sorted(image_paths), start=1):
            file_name = path.rsplit("/", 1)[-1]
            image = decode_image(archive.read(path))
            height, width = image.shape[:2]
            (images_dir / file_name).write_bytes(archive.read(path))
            info.append({"image_id": index, "file_name": file_name,
                         "width": int(width), "height": int(height)})

        patch_names = sorted(annotation)
        queries = []
        for index, patch in enumerate(patch_names, start=1):
            target = patches_dir / patch
            if not target.exists():
                target.write_bytes(archive.read(val_prefix + "patches/" + patch))
            queries.append({"query_id": index, "type": "grounding",
                            "image_patch": f"patches/{patch}"})

    (args.out / "info.json").write_text(
        json.dumps(info, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    (args.out / "queries.json").write_text(
        json.dumps(queries, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"info.json: {len(info)} images; queries.json: {len(queries)} queries")
    print(f"output dir: {args.out}")


if __name__ == "__main__":
    main()
