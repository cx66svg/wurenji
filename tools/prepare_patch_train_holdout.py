"""Freeze a capture-day holdout before training and build paired retrieval fixtures."""

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
from zipfile import ZipFile

import cv2 as cv

from tools.prepare_retrieval_stress import CASES, WIDE_CASES, query_pixels, read, stable, write
from tools.train_patch_descriptor import annotations, capture_day


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--zip", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cv.setNumThreads(2)
    with ZipFile(args.zip) as archive:
        labels = annotations(archive, "val")
    by_day = defaultdict(list)
    for query in read(args.input / "queries.json"):
        patch = Path(query["image_patch"]).name
        by_day[capture_day(labels[patch]["image"])].append(patch)
    days = sorted(by_day, key=lambda day: stable("train-exp11/" + day))[1::3]
    gallery = read(args.input / "info.json")
    selected = [patch for day in days for patch in sorted(by_day[day], key=stable)[:12]]
    if len(gallery) < 5 or len(selected) < 24:
        raise ValueError("frozen capture-day test split is too small")
    args.output.mkdir(parents=True, exist_ok=True)
    split = {"capture_days": sorted(days), "gallery_count": len(gallery), "queries": len(selected)}
    manifest = args.output / "split.json"
    if manifest.exists() and json.loads(manifest.read_text()) != split:
        raise ValueError("refusing to change the previously frozen split")
    write(manifest, split)
    print(f"Frozen split: {len(days)} days, {len(gallery)} gallery images, {len(selected)} queries",
          flush=True)
    flags = cv.IMREAD_COLOR | cv.IMREAD_IGNORE_ORIENTATION
    for name, cases in (("standard", CASES), ("wide", WIDE_CASES)):
        root = args.output / name
        (root / "images").mkdir(parents=True, exist_ok=True)
        (root / "patches").mkdir(exist_ok=True)
        for row in gallery:
            relative = Path(row["file_name"])
            source = args.input / "images" / relative
            target = root / "images" / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists():
                if name == "standard":
                    pixels = cv.imread(str(source), flags)
                    success, encoded = cv.imencode(".jpg", pixels, [cv.IMWRITE_JPEG_QUALITY, 80])
                    if not success:
                        raise ValueError(f"unable to encode {relative}")
                    target.write_bytes(encoded.tobytes())
                else:
                    os.link(args.output / "standard" / "images" / relative, target)
        queries = []
        for index, patch in enumerate(selected):
            label = labels[patch]
            pixels = cv.imread(str(args.input / "images" / label["image"]), flags)
            seed = int.from_bytes(stable("train-exp11/" + patch)[:8], "little")
            relative = Path("patches") / patch
            (root / relative).write_bytes(query_pixels(
                pixels, label["bbox"], cases[index % len(cases)], seed,
            ))
            queries.append({"query_id": 101 + index * 7, "type": "grounding",
                            "image_patch": str(relative)})
        write(root / "info.json", gallery)
        write(root / "queries.json", queries)
        print(f"{name}: input prepared", flush=True)


if __name__ == "__main__":
    main()
