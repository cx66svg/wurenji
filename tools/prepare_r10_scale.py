"""Generate an official-scale workload from the public training pack for timing only."""

import argparse
import json
import os
from pathlib import Path
from zipfile import ZipFile

import cv2 as cv
import numpy as np

from prepare_retrieval_stress import CASES, query_pixels, read, stable, write


def decode(data):
    image = cv.imdecode(np.frombuffer(data, np.uint8), cv.IMREAD_COLOR | cv.IMREAD_IGNORE_ORIENTATION)
    if image is None:
        raise ValueError("Could not decode image")
    return image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("input", "zip", "out"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    parser.add_argument("--gallery-count", type=int, default=1048)
    parser.add_argument("--query-count", type=int, default=836)
    args = parser.parse_args()
    original = read(args.input / "info.json")
    queries = read(args.input / "queries.json")
    if args.gallery_count < len(original) or args.query_count < 1 or not queries:
        parser.error("The gallery count must include all validation images and query count must be positive")
    args.out.mkdir(parents=True, exist_ok=True)
    if any(args.out.iterdir()):
        parser.error("--out must be empty")
    images_dir, patches_dir = args.out / "images", args.out / "patches"
    images_dir.mkdir()
    patches_dir.mkdir()
    cv.setNumThreads(2)
    with ZipFile(args.zip) as archive:
        label, = [path for path in archive.namelist() if path.endswith("/val/patch_gt.json")]
        labels = json.loads(archive.read(label))
        image_prefix = label.removesuffix("val/patch_gt.json") + "train/images/"
        training = sorted((name for name in archive.namelist()
                           if name.startswith(image_prefix) and not name.endswith("/")), key=stable)
        if args.gallery_count > len(original) + 2 * len(training):
            parser.error("Requested gallery exceeds the training images plus one flipped copy each")
        gallery = list(original)
        for row in gallery:
            src = args.input / "images" / row["file_name"]
            dest = images_dir / row["file_name"]
            try:
                os.link(src, dest)
            except OSError:
                dest.write_bytes(src.read_bytes())
        next_id = max(row["image_id"] for row in gallery) + 1
        for index in range(args.gallery_count - len(original)):
            source = training[index % len(training)]
            data = archive.read(source)
            image = decode(data)
            if index >= len(training):
                ok, encoded = cv.imencode(".jpg", cv.flip(image, 1), [cv.IMWRITE_JPEG_QUALITY, 88])
                if not ok:
                    raise ValueError(f"Could not re-encode distractor {source}")
                data = encoded.tobytes()
            name = f"r10_distractor_{index:04d}.jpg"
            (images_dir / name).write_bytes(data)
            height, width = image.shape[:2]
            gallery.append({"image_id": next_id + index, "file_name": name,
                            "width": width, "height": height})
            if (index + 1) % 100 == 0:
                print(f"Distractors: {index + 1}/{args.gallery_count - len(original)}", flush=True)
    samples, cases = [], {}
    pending = {}
    queries.sort(key=lambda q: stable(q["image_patch"]))
    for index in range(args.query_count):
        patch = Path(queries[index % len(queries)]["image_patch"]).name
        annotation = labels[patch]
        pending.setdefault(annotation["image"], []).append((index, patch, annotation["bbox"]))
    for name, rows in pending.items():
        image = decode((images_dir / name).read_bytes())
        for index, patch, bbox in rows:
            case = CASES[index % len(CASES)]
            relative = Path("patches") / f"variant_{index // len(queries)}" / patch
            destination = args.out / relative
            destination.parent.mkdir(exist_ok=True)
            seed = int.from_bytes(stable(f"{index}/{patch}")[:8], "little")
            destination.write_bytes(query_pixels(image, bbox, case, seed))
            qid = index + 1
            samples.append({"query_id": qid, "type": "grounding", "image_patch": relative.as_posix()})
            cases[qid] = case
    gallery.sort(key=lambda row: stable(row["file_name"]))
    samples.sort(key=lambda row: row["query_id"])
    write(args.out / "info.json", gallery)
    write(args.out / "queries.json", samples)
    write(args.out / "cases.json", cases)
    print(f"Scale fixture: {len(gallery)} gallery, {len(samples)} queries", flush=True)


if __name__ == "__main__":
    main()
