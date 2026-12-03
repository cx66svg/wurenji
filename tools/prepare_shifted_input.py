"""Make paired robustness fixtures from the official validation split."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path
from zipfile import ZipFile

import cv2 as cv
import numpy as np


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def transform(image, bbox, index):
    x, y, width, height = bbox
    angles = (-30, 20, -12, 35)
    scales = (0.73, 1.34, 1.26, 0.80)
    angle, scale = angles[index % len(angles)], scales[index % len(scales)]
    center = ((width - 1) / 2, (height - 1) / 2)
    matrix = cv.getRotationMatrix2D(center, angle, scale)
    matrix[:, 2] += (x, y)
    patch = cv.warpAffine(image, matrix, (width, height),
                          flags=cv.INTER_LINEAR | cv.WARP_INVERSE_MAP,
                          borderMode=cv.BORDER_REFLECT_101)
    gamma = 0.75 if index % 2 else 1.30
    lookup = np.rint(255 * (np.arange(256) / 255) ** gamma).astype(np.uint8)
    patch = cv.LUT(patch, lookup)
    if scale in (0.73, 1.34):
        patch = cv.GaussianBlur(patch, (5, 5), 0.8)
    return patch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--zip", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--profile", choices=("jpeg85", "geometry"), required=True)
    parser.add_argument("--source-limit", type=int, default=0,
                        help="Number of source-image groups ranked by the fixed seed. Zero keeps all.")
    parser.add_argument("--source-offset", type=int, default=0,
                        help="Offset in the same ordering for a disjoint evaluation split.")
    args = parser.parse_args()
    info = load(args.input / "info.json")
    queries = load(args.input / "queries.json")
    with ZipFile(args.zip) as archive:
        label_path, = (name for name in archive.namelist() if name.endswith("/val/patch_gt.json"))
        labels = json.loads(archive.read(label_path))

    def source(query):
        return labels[Path(query["image_patch"]).name]["image"]

    source_names = sorted({source(query) for query in queries}, key=lambda name:
                          hashlib.sha256(f"qiyuan-r6-20261203/{name}".encode()).digest())
    end = args.source_offset + args.source_limit if args.source_limit else None
    selected = set(source_names[args.source_offset:end])
    queries = [query for query in queries if source(query) in selected]
    if not queries:
        raise ValueError("The source selection leaves no validation queries")
    target = args.output
    (target / "images").mkdir(parents=True, exist_ok=True)
    (target / "patches").mkdir(exist_ok=True)
    for row in info:
        image = Path(row["file_name"]).name
        destination = target / "images" / image
        if not destination.exists():
            shutil.copyfile(args.input / "images" / image, destination)

    previous_source = None
    image = None
    for query in queries:
        name = Path(query["image_patch"]).name
        if args.profile == "jpeg85":
            patch = cv.imread(str(args.input / query["image_patch"]), cv.IMREAD_COLOR)
            quality = 85
        else:
            image_name = labels[name]["image"]
            if image_name != previous_source:
                image = cv.imread(str(args.input / "images" / image_name),
                                  cv.IMREAD_COLOR | cv.IMREAD_IGNORE_ORIENTATION)
                previous_source = image_name
            stable_index = hashlib.sha256(name.encode()).digest()[0]
            patch = transform(image, labels[name]["bbox"], stable_index)
            quality = 65
        success, encoded = cv.imencode(".jpg", patch, [cv.IMWRITE_JPEG_QUALITY, quality])
        if not success:
            raise ValueError(f"Could not encode {name}")
        (target / "patches" / name).write_bytes(encoded.tobytes())
    for name, rows in (("info.json", info), ("queries.json", queries)):
        (target / name).write_text(json.dumps(rows, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"{args.profile}: {len(queries)} queries, {len(selected)} source groups, {len(info)} gallery")


if __name__ == "__main__":
    main()
