"""Prepare the legal demo gallery/query set for the 启元 platform.

Source archive: official training package (train + val). Only the val split is
used here. The hidden evaluation set (1048 gallery / 836 queries) is NOT
touched. All output goes to a private data root outside the repository.

Usage:
    python platform/tools/prepare_demo_data.py --archive <zip> --data-root <dir>
"""

import argparse
import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from zipfile import ZipFile

import cv2 as cv
import numpy as np

THUMB_MAX = 480
THUMB_QUALITY = 82


def decode(data):
    image = cv.imdecode(np.frombuffer(data, dtype=np.uint8), cv.IMREAD_COLOR)
    if image is None:
        raise ValueError("undecodable image bytes")
    return image


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--gallery-id", default="gv-001")
    parser.add_argument("--query-set-id", default="qs-val77")
    args = parser.parse_args()

    root = args.data_root
    gallery_dir = root / "gallery" / args.gallery_id
    images_dir = gallery_dir / "images"
    thumbs_dir = gallery_dir / "thumbs"
    query_dir = root / "queries" / args.query_set_id
    patches_dir = query_dir / "patches"
    for path in (images_dir, thumbs_dir, patches_dir):
        path.mkdir(parents=True, exist_ok=True)

    started = time.monotonic()
    with ZipFile(args.archive) as archive:
        names = archive.namelist()
        gt_files = [n for n in names if n.endswith("/val/patch_gt.json")]
        if len(gt_files) != 1:
            raise ValueError(f"expected exactly one val/patch_gt.json, got {gt_files}")
        prefix = gt_files[0].removesuffix("patch_gt.json")
        annotation = json.loads(archive.read(gt_files[0]))
        image_entries = sorted(
            n for n in names
            if n.startswith(prefix + "images/") and not n.endswith("/")
        )
        patch_entries = sorted(
            n for n in names
            if n.startswith(prefix + "patches/") and not n.endswith("/")
        )
        if len(image_entries) != 77 or len(patch_entries) != 296:
            raise ValueError(
                f"unexpected val split size: {len(image_entries)} images / "
                f"{len(patch_entries)} patches (expected 77 / 296)")

        image_ids = {}
        images = []
        for image_id, entry in enumerate(image_entries, start=1):
            file_name = entry.rsplit("/", 1)[-1]
            data = archive.read(entry)
            image = decode(data)
            height, width = image.shape[:2]
            target = images_dir / file_name
            target.write_bytes(data)
            thumb = image.copy()
            scale = THUMB_MAX / max(height, width)
            if scale < 1:
                thumb = cv.resize(thumb, None, fx=scale, fy=scale,
                                  interpolation=cv.INTER_AREA)
            ok, encoded = cv.imencode(
                ".jpg", thumb, [cv.IMWRITE_JPEG_QUALITY, THUMB_QUALITY])
            if not ok:
                raise ValueError(f"thumbnail encode failed: {file_name}")
            (thumbs_dir / (Path(file_name).stem + ".jpg")).write_bytes(
                encoded.tobytes())
            image_ids[file_name] = image_id
            images.append({
                "image_id": image_id,
                "file_name": file_name,
                "width": int(width),
                "height": int(height),
                "bytes": len(data),
                "sha256": hashlib.sha256(data).hexdigest(),
                "source": "official_training_pack/val",
                "license_note": "competition-provided training data; local use only",
            })

        labels = {}
        queries = []
        for query_id, entry in enumerate(patch_entries, start=1):
            patch_name = entry.rsplit("/", 1)[-1]
            data = archive.read(entry)
            patch = decode(data)
            if patch.shape[:2] != (128, 128):
                raise ValueError(f"patch not 128x128: {patch_name} {patch.shape}")
            (patches_dir / patch_name).write_bytes(data)
            answer = annotation[patch_name]
            labels[query_id] = {
                "patch": patch_name,
                "image_id": image_ids[answer["image"]],
                "image_file": answer["image"],
                "bbox": answer["bbox"],
            }
            queries.append({
                "query_id": query_id,
                "patch": patch_name,
                "bytes": len(data),
                "sha256": hashlib.sha256(data).hexdigest(),
                "has_ground_truth": True,
            })

    created = datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")
    gallery_manifest = {
        "gallery_id": args.gallery_id,
        "version": 1,
        "status": "ready",
        "created_at": created,
        "image_count": len(images),
        "source": "official_training_pack/val (77 images)",
        "note": "demo gallery; not the hidden evaluation set; local use only",
        "images": images,
    }
    (gallery_dir / "manifest.json").write_text(
        json.dumps(gallery_manifest, ensure_ascii=False, indent=1) + "\n",
        encoding="utf-8")
    (query_dir / "queries.json").write_text(
        json.dumps({"query_set_id": args.query_set_id, "created_at": created,
                    "queries": queries}, ensure_ascii=False, indent=1) + "\n",
        encoding="utf-8")
    (query_dir / "labels.json").write_text(
        json.dumps(labels, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")

    print(f"gallery: {len(images)} images -> {gallery_dir}")
    print(f"queries: {len(queries)} patches -> {query_dir}")
    print(f"labels: {len(labels)} (private, not exposed by the web API)")
    print(f"elapsed: {time.monotonic() - started:.1f}s")


if __name__ == "__main__":
    main()
