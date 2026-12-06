"""Generate a clearly-labelled synthetic aerial gallery for public demo.

All imagery is procedural (no real or competition data). The real engine runs on
it, so results are genuine inference on synthetic inputs, not fake results.

Usage:
    python platform/tools/generate_synthetic_gallery.py --data-root <dir>
"""

import argparse
import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import cv2 as cv
import numpy as np

HERO_WIDTH, HERO_HEIGHT = 1920, 1080


def terrain(rng, height, width, palette):
    coarse = rng.normal(0, 1, (max(8, height // 10), max(8, width // 10)))
    coarse = coarse.astype(np.float32)
    coarse = cv.resize(coarse, (width, height), interpolation=cv.INTER_CUBIC)
    coarse = cv.GaussianBlur(coarse, (0, 0), max(height, width) / 18)
    low, high = float(coarse.min()), float(coarse.max())
    factor = (coarse - low) / max(1e-6, high - low)
    factor = cv.GaussianBlur(factor, (0, 0), 3)
    image = np.zeros((height, width, 3), np.float32)
    total = np.zeros((height, width), np.float32)
    for index, color in enumerate(palette):
        weight = np.clip(1 - np.abs(factor - index / (len(palette) - 1)) * 2, 0, 1)
        weight = weight.astype(np.float32)
        image += np.array(color, np.float32) * weight[..., None]
        total += weight
    image /= np.maximum(total, 1e-6)[..., None]
    return image


def add_parcels(rng, image):
    height, width = image.shape[:2]
    for _ in range(rng.integers(34, 58)):
        cx, cy = rng.integers(0, width), rng.integers(0, height)
        w, h = rng.integers(70, 260), rng.integers(55, 190)
        angle = float(rng.uniform(-0.35, 0.35))
        rect = cv.boxPoints(
            ((float(cx), float(cy)), (float(w), float(h)),
             float(np.degrees(angle)))).astype(np.int32)
        tint = rng.normal(0, 14, 3)
        color = np.clip(image[cy, cx] + tint, 18, 235)
        overlay = image.copy()
        cv.fillConvexPoly(overlay, rect, color.tolist())
        cv.addWeighted(overlay, 0.55, image, 0.45, 0, image)
        cv.polylines(image, [rect], True, (int(color[0] * 0.6), int(color[1] * 0.6),
                                           int(color[2] * 0.6)), 1, cv.LINE_AA)


def add_roads(rng, image):
    height, width = image.shape[:2]
    for _ in range(rng.integers(2, 5)):
        points = np.array([[
            [int(rng.integers(-100, width + 100)), -20],
            [int(rng.integers(0, width)), int(height * 0.45)],
            [int(rng.integers(0, width)), int(height * 0.7)],
            [int(rng.integers(-100, width + 100)), height + 20],
        ]], np.int32)
        cv.polylines(image, points, False, (52, 56, 58), int(rng.integers(5, 9)),
                     cv.LINE_AA)
        cv.polylines(image, points, False, (120, 126, 128), 1, cv.LINE_AA)


def add_buildings(rng, image):
    height, width = image.shape[:2]
    for _ in range(rng.integers(16, 42)):
        x, y = int(rng.integers(10, width - 60)), int(rng.integers(10, height - 60))
        w, h = int(rng.integers(10, 38)), int(rng.integers(10, 32))
        shade = int(rng.integers(90, 160))
        cv.rectangle(image, (x + 4, y + 4), (x + w + 4, y + h + 4), (24, 26, 27), -1)
        cv.rectangle(image, (x, y), (x + w, y + h), (shade, shade, shade + 4), -1)
        cv.rectangle(image, (x, y), (x + w, y + h), (40, 42, 44), 1)


def make_image(rng, height=1200, width=1600, palette=None):
    palette = palette or [(52, 68, 78), (58, 92, 74), (78, 104, 92),
                          (96, 112, 118), (120, 124, 110)]
    image = terrain(rng, height, width, palette)
    add_parcels(rng, image)
    add_roads(rng, image)
    add_buildings(rng, image)
    noise = rng.normal(0, 5.5, (height, width, 3)).astype(np.float32)
    image = np.clip(image + noise, 0, 255)
    image = cv.GaussianBlur(image, (3, 3), 0)
    return image.astype(np.uint8)


def textured_crop(rng, image, size=128):
    height, width = image.shape[:2]
    for _ in range(60):
        x = int(rng.integers(0, width - size))
        y = int(rng.integers(0, height - size))
        crop = image[y:y + size, x:x + size]
        if float(crop.std()) > 12:
            return crop, x, y
    return image[0:size, 0:size], 0, 0


def write_jpg(path, image, quality=88):
    ok, encoded = cv.imencode(".jpg", image, [cv.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError(f"encode failed: {path}")
    path.write_bytes(encoded.tobytes())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--gallery-id", default="gv-syn-001")
    parser.add_argument("--query-set-id", default="qs-syn-001")
    parser.add_argument("--count", type=int, default=60)
    parser.add_argument("--hero-dir", type=Path, default=None)
    args = parser.parse_args()
    rng = np.random.default_rng(20261207)
    started = time.monotonic()
    gallery_dir = args.data_root / "gallery" / args.gallery_id
    images_dir = gallery_dir / "images"
    thumbs_dir = gallery_dir / "thumbs"
    query_dir = args.data_root / "queries" / args.query_set_id
    patches_dir = query_dir / "patches"
    for path in (images_dir, thumbs_dir, patches_dir):
        path.mkdir(parents=True, exist_ok=True)

    images = []
    labels = {}
    queries = []
    for index in range(1, args.count + 1):
        image = make_image(rng)
        file_name = f"SYN_{index:04d}.jpg"
        write_jpg(images_dir / file_name, image)
        height, width = image.shape[:2]
        thumb = cv.resize(image, None, fx=480 / width, fy=480 / width,
                          interpolation=cv.INTER_AREA)
        write_jpg(thumbs_dir / (Path(file_name).stem + ".jpg"), thumb, 82)
        sha = hashlib.sha256((images_dir / file_name).read_bytes()).hexdigest()
        images.append({
            "image_id": index, "file_name": file_name, "width": int(width),
            "height": int(height), "bytes": (images_dir / file_name).stat().st_size,
            "sha256": sha, "source": "procedural_synthetic",
            "license_note": "平台程序化合成，无真实航拍或竞赛数据",
        })
        crop, x, y = textured_crop(rng, image)
        patch_name = f"SYN_{index:04d}.png"
        ok, encoded = cv.imencode(".png", crop)
        if not ok:
            raise RuntimeError("patch encode failed")
        (patches_dir / patch_name).write_bytes(encoded.tobytes())
        labels[str(index)] = {"patch": patch_name, "image_id": index,
                              "image_file": file_name, "bbox": [x, y, 128, 128]}
        queries.append({"query_id": index, "patch": patch_name,
                        "bytes": len(encoded), "has_ground_truth": True})

    created = datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")
    manifest = {
        "gallery_id": args.gallery_id,
        "version": 1,
        "status": "ready",
        "visibility": "public",
        "created_at": created,
        "image_count": len(images),
        "source": "procedural_synthetic",
        "note": "程序化合成的公网演示图库；非真实航拍数据，不代表模型真实精度",
        "images": images,
    }
    (gallery_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    (query_dir / "queries.json").write_text(
        json.dumps({"query_set_id": args.query_set_id, "created_at": created,
                    "queries": queries}, ensure_ascii=False, indent=1) + "\n",
        encoding="utf-8")
    (query_dir / "labels.json").write_text(
        json.dumps(labels, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")

    if args.hero_dir:
        args.hero_dir.mkdir(parents=True, exist_ok=True)
        palettes = [
            [(38, 56, 62), (46, 78, 68), (70, 94, 86), (92, 104, 96), (112, 110, 98)],
            [(44, 50, 58), (58, 66, 74), (74, 86, 94), (92, 104, 108), (108, 118, 118)],
            [(52, 62, 66), (62, 84, 72), (86, 100, 84), (104, 106, 92), (122, 116, 100)],
        ]
        for index, palette in enumerate(palettes, start=1):
            hero = make_image(rng, HERO_HEIGHT, HERO_WIDTH, palette)
            write_jpg(args.hero_dir / f"hero-{index}.jpg", hero, 90)
        overview = make_image(rng, 1200, 1600, palettes[0])
        write_jpg(args.hero_dir / "workflow.jpg", overview, 88)

    print(f"gallery {len(images)} images -> {gallery_dir}")
    print(f"queries {len(queries)} patches -> {query_dir}")
    print(f"elapsed {time.monotonic() - started:.1f}s")


if __name__ == "__main__":
    main()
