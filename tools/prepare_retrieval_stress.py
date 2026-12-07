"""Build disjoint capture-day splits with independent gallery and query degradation."""

import argparse
import hashlib
import json
import os
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from zipfile import ZipFile

import cv2 as cv
import numpy as np


CASES = ("photometric", "scale", "rotation", "occlusion")
WIDE_CASES = ("photometric", "mirror", "mirror_rotation", "wider_scale")
IMAGE_FLAGS = cv.IMREAD_COLOR | cv.IMREAD_IGNORE_ORIENTATION


def stable(name):
    return hashlib.sha256(f"dense-validation-20261204/{name}".encode()).digest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write(path, rows):
    path.write_text(json.dumps(rows, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


def read_image(path):
    image = cv.imdecode(np.frombuffer(path.read_bytes(), np.uint8), IMAGE_FLAGS)
    if image is None:
        raise ValueError(f"Could not decode {path}")
    return image


def neighbor_sources(images):
    camera_times = defaultdict(list)
    for name in images:
        stem = Path(name).stem.split("_")
        if len(stem) < 2 or len(stem[0]) != 14 or not stem[0].isdigit():
            continue
        camera_times[stem[1]].append((datetime.strptime(stem[0], "%Y%m%d%H%M%S"), name))
    neighbors = set()
    for rows in camera_times.values():
        rows.sort()
        for (t0, a), (t1, b) in zip(rows, rows[1:]):
            if (t1 - t0).total_seconds() <= 10:
                neighbors.update((a, b))
    return neighbors


def query_pixels(image, bbox, case, seed):
    x, y, width, height = bbox
    rng = np.random.default_rng(seed)
    angle, scale = 0.0, 1.0
    if case == "scale":
        angle = rng.uniform(-10, 10)
        scale = rng.choice((0.58, 0.76, 1.32, 1.64))
    elif case == "rotation":
        angle = rng.choice((-91, -39, -24, 24, 39, 91, 179))
        scale = rng.uniform(0.78, 1.22)
    elif case == "occlusion":
        angle = rng.uniform(-16, 16)
        scale = rng.uniform(0.85, 1.18)
    elif case == "mirror_rotation":
        angle = rng.choice((-33, -18, 19, 35))
        scale = rng.uniform(0.72, 1.35)
    elif case == "wider_scale":
        angle = rng.uniform(-8, 8)
        scale = rng.choice((0.40, 0.46, 2.20, 2.55))

    center = ((width - 1) / 2, (height - 1) / 2)
    matrix = cv.getRotationMatrix2D(center, angle, scale)
    matrix[:, 2] += (x, y)
    patch = cv.warpAffine(image, matrix, (width, height),
                          flags=cv.INTER_LINEAR | cv.WARP_INVERSE_MAP,
                          borderMode=cv.BORDER_REFLECT_101)
    if case in ("mirror", "mirror_rotation"):
        patch = cv.flip(patch, 1)
    levels = np.arange(256) / 255
    lut = np.rint(255 * levels ** rng.uniform(0.62, 1.52)).astype(np.uint8)
    patch = cv.LUT(patch, lut)
    cast = rng.uniform(0.80, 1.14, (1, 1, 3))
    noise = rng.normal(0, 1.3, patch.shape[:2])[:, :, None]
    patch = np.clip(patch * cast + noise, 0, 255).astype(np.uint8)
    if case == "occlusion":
        left, top = rng.integers(18, 88, 2)
        patch[top:top + 20, left:left + 26] = (38, 47, 56)
        patch[:6] = 0
    patch = cv.GaussianBlur(patch, (3, 3), 0.65)
    quality = int(rng.integers(30, 53))
    return cv.imencode(".jpg", patch, [cv.IMWRITE_JPEG_QUALITY, quality])[1].tobytes()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--zip", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--per-split", type=int, default=44)
    parser.add_argument("--profile", choices=("standard", "wide"), default="standard")
    parser.add_argument("--tag-neighbors", action="store_true",
                        help="Also tag sources with a same-camera frame within ten seconds")
    args = parser.parse_args()
    cv.setNumThreads(2)
    input_dir, output = args.input, args.output
    cases = WIDE_CASES if args.profile == "wide" else CASES
    rows = read(input_dir / "info.json")
    queries = read(input_dir / "queries.json")
    with ZipFile(args.zip) as archive:
        label, = [name for name in archive.namelist() if name.endswith("/val/patch_gt.json")]
        annotations = json.loads(archive.read(label))

    images = sorted(rows, key=lambda row: stable(row["file_name"]))
    ids = {row["file_name"]: 11 + index * 3 for index, row in enumerate(images)}
    neighbors = neighbor_sources(ids) if args.tag_neighbors else set()
    gallery = [dict(row, image_id=ids[row["file_name"]]) for row in images]
    gallery_dir = output / "gallery"
    gallery_dir.mkdir(parents=True, exist_ok=True)
    for row in gallery:
        name = row["file_name"]
        image = read_image(input_dir / "images" / name)
        encoded = cv.imencode(".jpg", image, [cv.IMWRITE_JPEG_QUALITY, 80])[1]
        (gallery_dir / name).write_bytes(encoded.tobytes())

    groups = defaultdict(list)
    for row in queries:
        patch = Path(row["image_patch"]).name
        label = annotations[patch]
        groups[label["image"][:8]].append(patch)
    days = sorted(groups, key=stable)
    for split_index, split in enumerate(("dev", "holdout")):
        target = output / split
        (target / "images").mkdir(parents=True, exist_ok=True)
        (target / "patches").mkdir(exist_ok=True)
        for path in gallery_dir.iterdir():
            link = target / "images" / path.name
            link.unlink(missing_ok=True)
            os.link(path, link)
        write(target / "info.json", gallery)

        # Interleave capture days so a single long burst cannot dominate a split.
        day_lists = [sorted(groups[day], key=stable) for day in days[split_index::2]]
        selected = [patches[offset] for offset in range(max(map(len, day_lists)))
                    for patches in day_lists if offset < len(patches)][:args.per_split]
        case_by_id, query_rows = {}, []
        for index, patch in enumerate(selected):
            label = annotations[patch]
            image = read_image(input_dir / "images" / label["image"])
            query_id = 101 + index * 7
            case = cases[index % len(cases)]
            seed = int.from_bytes(stable(patch)[:8], "little")
            destination = Path("patches") / patch
            (target / destination).write_bytes(query_pixels(image, label["bbox"], case, seed))
            if args.tag_neighbors:
                case_by_id[query_id] = [case]
                if label["image"] in neighbors:
                    case_by_id[query_id].append("near_frame")
            else:
                case_by_id[query_id] = case
            query_rows.append({"query_id": query_id, "type": "grounding",
                               "image_patch": destination.as_posix()})
        write(target / "queries.json", query_rows)
        write(output / f"{split}-cases.json", case_by_id)
        print(f"{split}: {len(query_rows)} queries, {len(day_lists)} capture days, {len(gallery)} gallery", flush=True)


if __name__ == "__main__":
    main()
