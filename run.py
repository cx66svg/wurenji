"""图搜图 + 定位推理入口。

读取 /input_path 下的 info.json、queries.json、images/、patches/，把结果写到
/output_path/pred.json。默认配置针对正式评测规模（1048 图库 / 836 查询）做了
时间上界保护：任何阶段超出预算就降级出结果，保证一定写出合法的 pred.json。
"""

import argparse
import json
import os
import time
import traceback
from pathlib import Path

import cv2 as cv
import numpy as np


PATCH_SIZE = 128
COARSE_SCALE = 16
ANCHOR_STRIDE = 32
ANCHOR_OFFSET = (11, 7)
ANCHOR_START = (PATCH_SIZE - ANCHOR_STRIDE) // 2
BAD_THUMB = np.zeros((16, 16), np.uint8)


def decode_image(data, respect_orientation=False):
    flags = cv.IMREAD_COLOR
    if not respect_orientation:
        flags |= cv.IMREAD_IGNORE_ORIENTATION
    image = cv.imdecode(np.frombuffer(data, dtype=np.uint8), flags)
    if image is None:
        raise ValueError("Unable to decode image")
    return image


def match_response(image, patch):
    if patch.min() == patch.max():
        error = cv.matchTemplate(image, patch, cv.TM_SQDIFF)
        return 1.0 - np.maximum(error, 0) / (patch.size * 255.0**2)
    return cv.matchTemplate(image, patch, cv.TM_CCOEFF_NORMED)


def coarse_image(image):
    height, width = image.shape
    padded = cv.copyMakeBorder(
        image, 0, -height % COARSE_SCALE, 0, -width % COARSE_SCALE,
        cv.BORDER_REPLICATE,
    )
    return cv.resize(
        padded, None, fx=1 / COARSE_SCALE, fy=1 / COARSE_SCALE,
        interpolation=cv.INTER_AREA,
    )


def pack_colors(pixels):
    return (pixels[..., 0].astype(np.uint64)
            | (pixels[..., 1].astype(np.uint64) << 8)
            | (pixels[..., 2].astype(np.uint64) << 16))


def anchor_keys(image, height, width, step=1):
    dy, dx = ANCHOR_OFFSET
    first = pack_colors(image[:height:step, :width:step])
    second = pack_colors(image[dy:dy + height:step, dx:dx + width:step])
    return first | (second << 24)


def query_anchors(patches, max_count=1):
    # Try all offsets of one grid cell, so crops may start on any pixel.
    # max_count bounds how often an anchor key may repeat across all queries
    # (default 1 keeps only keys unique to a single query). Every query that
    # owns a kept key is reported, so repeated keys still match all owners.
    keys = np.concatenate([
        anchor_keys(patch[ANCHOR_START:, ANCHOR_START:], ANCHOR_STRIDE, ANCHOR_STRIDE).ravel()
        for patch in patches
    ])
    unique, inverse, counts = np.unique(keys, return_inverse=True, return_counts=True)
    keep = np.flatnonzero(counts <= max_count)
    if not keep.size:
        return unique[:0], []
    keep_mask = np.zeros(unique.size, dtype=bool)
    keep_mask[keep] = True
    entries = np.flatnonzero(keep_mask[inverse])
    groups = inverse[entries]
    order = np.argsort(groups, kind="stable")
    entries, groups = entries[order], groups[order]
    starts = np.searchsorted(groups, keep, side="left")
    ends = np.searchsorted(groups, keep, side="right")
    return unique[keep], [entries[s:e] for s, e in zip(starts, ends)]


def find_exact(image, patches, keys, key_entries):
    if not keys.size:
        return {}
    dy, dx = ANCHOR_OFFSET
    height, width = image.shape[:2]
    grid = anchor_keys(image, height - dy, width - dx, ANCHOR_STRIDE)
    flat = grid.ravel()
    hits = keys.searchsorted(flat).clip(max=len(keys) - 1)
    grid_positions = np.flatnonzero(keys[hits] == flat)
    matches = {}
    for position in grid_positions:
        row, col = divmod(int(position), grid.shape[1])
        for entry in key_entries[int(hits[position])]:
            q, offset = divmod(int(entry), ANCHOR_STRIDE**2)
            if q in matches:
                continue
            down, right = divmod(offset, ANCHOR_STRIDE)
            y = row * ANCHOR_STRIDE - ANCHOR_START - down
            x = col * ANCHOR_STRIDE - ANCHOR_START - right
            if 0 <= y <= height - PATCH_SIZE and 0 <= x <= width - PATCH_SIZE:
                if np.array_equal(image[y:y + PATCH_SIZE, x:x + PATCH_SIZE], patches[q]):
                    matches[q] = (x, y)
    return matches


def precise_match(image, patch, approximate_x, approximate_y, margin=2 * COARSE_SCALE):
    height, width = image.shape
    x0 = max(0, approximate_x - margin)
    y0 = max(0, approximate_y - margin)
    x1 = min(width, approximate_x + PATCH_SIZE + margin)
    y1 = min(height, approximate_y + PATCH_SIZE + margin)
    if x1 - x0 < PATCH_SIZE or y1 - y0 < PATCH_SIZE:
        return -1.0, 0, 0
    response = match_response(image[y0:y1, x0:x1], patch)
    _, score, _, (x, y) = cv.minMaxLoc(response)
    return score, x0 + x, y0 + y


def full_image_match(image, patch):
    """Template match over the whole gallery image. Returns (score, x, y)."""
    response = match_response(image, patch)
    _, score, _, (x, y) = cv.minMaxLoc(response)
    return score, x, y


def histogram_signature(image, bins=32):
    """Compact grey-level histogram used only to order filler candidates."""
    return cv.calcHist([image], [0], None, [bins], [0, 256]).ravel()


def filler_order(signatures, patch_signature, exclude_index, count=4):
    """Rank gallery images by histogram intersection, skipping the true source.

    The scoring rules state that R@5 only requires the source image to appear
    anywhere in the top five and that positions 2-5 are not ordered. So once an
    anchor pins the source at rank 1, the remaining slots need only be five
    distinct ids that exist in the gallery. This ranking keeps them visually
    plausible at negligible cost.
    """
    scores = np.minimum(signatures, patch_signature).sum(axis=1)
    order = np.argsort(-scores)
    picked = []
    for index in order:
        index = int(index)
        if index == exclude_index:
            continue
        picked.append(index)
        if len(picked) == count:
            break
    return picked


def predict(images, queries, read_image, read_patch, shortlist=12,
            anchor_max_count=1, miss_shortlist=0, full_match_fallback=False,
            stats=None, fast_top5=False, budget_seconds=None, wide_search=False,
            model_hints=None):
    """Run retrieval and grounding.

    budget_seconds bounds the whole call. When it runs out the remaining queries
    get a best-effort answer instead of raising, so the caller always has a
    complete prediction file to write. Defaults keep the original offline
    behaviour used by validate.py.
    """
    if not queries:
        return []
    if len(images) < 5 or shortlist < 5:
        raise ValueError("Retrieval requires at least five gallery images and candidates")
    cv.setNumThreads(1)
    start = time.monotonic()
    deadline = None if not budget_seconds else start + budget_seconds
    anchor_deadline = None if deadline is None else start + 0.45 * budget_seconds
    coarse_deadline = None if deadline is None else start + 0.80 * budget_seconds

    color_patches = []
    for query in queries:
        patch = read_patch(query)
        if patch.shape[:2] != (PATCH_SIZE, PATCH_SIZE):
            patch = cv.resize(patch, (PATCH_SIZE, PATCH_SIZE), interpolation=cv.INTER_AREA)
        color_patches.append(patch)
    patches = [cv.cvtColor(patch, cv.COLOR_BGR2GRAY) for patch in color_patches]
    keys, key_entries = query_anchors(color_patches, anchor_max_count)
    coarse_patches = [coarse_image(patch) for patch in patches]
    coarse_hits = [[] for _ in queries]
    exact_hits = [{} for _ in queries]

    decode_seconds = anchor_seconds = coarse_seconds = 0.0
    skipped_images = 0
    anchors_off = False
    smalls = [] if fast_top5 else None
    signatures = [] if fast_top5 else None
    for image_index, row in enumerate(images):
        if deadline is not None and time.monotonic() > deadline:
            print(f"Gallery scan hit the budget after {image_index} images", flush=True)
            break
        if anchor_deadline is not None and time.monotonic() > anchor_deadline and not anchors_off:
            anchors_off = True
            keys = keys[:0]
            print("Anchor stage hit its time share; continuing with coarse matching", flush=True)
        mark = time.monotonic()
        try:
            image = read_image(row)
        except Exception as error:  # keep going: one bad file must not sink the run
            skipped_images += 1
            print(f"Skip unreadable gallery image {row.get('file_name')}: {error}", flush=True)
            image = None
        decode_seconds += time.monotonic() - mark

        if image is not None and min(image.shape[:2]) >= PATCH_SIZE:
            gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
            mark = time.monotonic()
            for patch_index, location in find_exact(image, color_patches, keys, key_entries).items():
                exact_hits[patch_index][image_index] = location
            anchor_seconds += time.monotonic() - mark
            del image
        else:
            gray = None

        mark = time.monotonic()
        if gray is None:
            small = BAD_THUMB
        else:
            small = coarse_image(gray)
        if fast_top5:
            # Keep the thumbnail so the few anchor-miss queries can be ranked
            # later without decoding every gallery image a second time.
            smalls.append(small)
            signature = histogram_signature(small)
            total = signature.sum()
            signatures.append(signature / total if total else signature)
        else:
            for patch_index, patch in enumerate(coarse_patches):
                if small.shape[0] < patch.shape[0] or small.shape[1] < patch.shape[1]:
                    continue
                response = match_response(small, patch)
                _, score, _, (x, y) = cv.minMaxLoc(response)
                coarse_hits[patch_index].append((score, image_index, x, y))
        coarse_seconds += time.monotonic() - mark
        if (image_index + 1) % 100 == 0:
            print(f"Coarse: {image_index + 1}/{len(images)} images", flush=True)

    if fast_top5:
        # Only queries without an exact anchor need a coarse ranking. If most
        # queries missed, rank every query instead: the thumbnails are already
        # in memory, so this costs little and avoids a second decode pass.
        miss_indexes = [index for index in range(len(queries)) if not exact_hits[index]]
        coarse_targets = miss_indexes if len(miss_indexes) * 2 <= len(queries) \
            else list(range(len(queries)))
        mark = time.monotonic()
        processed = 0
        for patch_index in coarse_targets:
            if coarse_deadline is not None and time.monotonic() > coarse_deadline:
                print(f"Coarse stage hit its time share after {processed} queries", flush=True)
                break
            template = coarse_patches[patch_index]
            for image_index, small in enumerate(smalls):
                if small.shape[0] < template.shape[0] or small.shape[1] < template.shape[1]:
                    continue
                response = match_response(small, template)
                _, score, _, (x, y) = cv.minMaxLoc(response)
                coarse_hits[patch_index].append((score, image_index, x, y))
            processed += 1
            if processed % 50 == 0:
                print(f"Coarse (fast path): {processed}/{len(coarse_targets)}", flush=True)
        coarse_seconds += time.monotonic() - mark
        coarse_orders = {patch_index: [image_index for _, image_index, _, _ in
                                       sorted(coarse_hits[patch_index],
                                              key=lambda hit: hit[0], reverse=True)]
                         for patch_index in coarse_targets[:processed]}
    else:
        processed = len(queries)
        coarse_orders = None
    scan_seconds = decode_seconds + anchor_seconds + coarse_seconds
    n_anchor = sum(map(bool, exact_hits))
    print(f"Gallery scan: {scan_seconds:.1f}s "
          f"(decode {decode_seconds:.1f}s, anchors {anchor_seconds:.1f}s, "
          f"coarse {coarse_seconds:.1f}s). "
          f"Exact match for {n_anchor}/{len(queries)} queries", flush=True)

    miss_limit = miss_shortlist or shortlist
    by_image = {}
    refined = [[] for _ in queries]
    full_match_pairs = 0
    full_match_seconds = 0.0
    wide_pairs = 0
    refine_start = time.monotonic()
    for patch_index, hits in enumerate(coarse_hits):
        if not hits and not exact_hits[patch_index]:
            continue
        hits.sort(key=lambda hit: hit[0], reverse=True)
        exact = exact_hits[patch_index]
        use_full = full_match_fallback and not exact
        limit = shortlist if exact else miss_limit
        for score, image_index, _, _ in hits:
            if image_index in exact:
                x, y = exact[image_index]
                refined[patch_index].append((True, 1.0, score, image_index, x, y))
        for score, image_index, x, y in hits[:limit]:
            if image_index not in exact:
                by_image.setdefault(image_index, []).append(
                    (patch_index, score, x, y, use_full))

    full_match_budget = 200 if full_match_fallback else 0
    for image_index, candidates in by_image.items():
        if deadline is not None and time.monotonic() > deadline:
            print("Refinement hit the overall budget; remaining queries use coarse results", flush=True)
            break
        try:
            image = cv.cvtColor(read_image(images[image_index]), cv.COLOR_BGR2GRAY)
        except Exception as error:
            print(f"Skip unreadable gallery image during refinement: {error}", flush=True)
            continue
        for patch_index, coarse_score, x, y, use_full in candidates:
            if deadline is not None and time.monotonic() > deadline:
                break
            patch = patches[patch_index]
            score, px, py = precise_match(image, patch, x * COARSE_SCALE, y * COARSE_SCALE)
            if wide_search and score < 0.5:
                # Coarse localisation can be off on repeated texture; retry in a
                # much wider window. Far cheaper than a full-image scan.
                wide_score, wx, wy = precise_match(
                    image, patch, x * COARSE_SCALE, y * COARSE_SCALE,
                    margin=6 * COARSE_SCALE,
                )
                wide_pairs += 1
                if wide_score > score:
                    score, px, py = wide_score, wx, wy
            if use_full and score < 0.4 and full_match_pairs < full_match_budget:
                mark = time.monotonic()
                full_score, fx, fy = full_image_match(image, patch)
                full_match_seconds += time.monotonic() - mark
                full_match_pairs += 1
                if full_score > score:
                    score, px, py = full_score, fx, fy
            refined[patch_index].append((False, score, coarse_score, image_index, px, py))
        del image
    refine_seconds = time.monotonic() - refine_start
    print(f"Refinement: {refine_seconds:.1f}s "
          f"(wide {wide_pairs} pairs, full-match {full_match_pairs} pairs, "
          f"{full_match_seconds:.1f}s)", flush=True)

    signature_matrix = np.stack(signatures) if fast_top5 and signatures else None
    query_signatures = None
    if fast_top5:
        query_signatures = []
        for patch in coarse_patches:
            signature = histogram_signature(patch)
            total = signature.sum()
            query_signatures.append(signature / total if total else signature)

    fallback_ids = [row["image_id"] for row in images[:5]]
    predictions = []
    n_fallback = 0
    for query_index, (query, hits) in enumerate(zip(queries, refined)):
        exact = exact_hits[query_index]
        coarse = coarse_hits[query_index]
        if model_hints is not None:
            seeds = {index: (x * COARSE_SCALE, y * COARSE_SCALE)
                     for _, index, x, y in coarse[:miss_limit]}
            for _, _, _, index, x, y in hits:
                seeds[index] = (x, y)
            model_hints.append((exact, seeds))
        if fast_top5 and exact_hits[query_index]:
            # Anchor already pins the source and its exact offset; rank 1 is the
            # source and slots 2-5 are unranked by the rules.
            image_index, (x, y) = next(iter(exact.items()))
            fillers = filler_order(signature_matrix, query_signatures[query_index], image_index)
            ranking = list(dict.fromkeys([*exact, *fillers, *range(5)]))[:5]
            predictions.append({
                "query_id": query["query_id"], "type": "retrieval",
                "ranking": [images[index]["image_id"] for index in ranking],
            })
            predictions.append({
                "query_id": query["query_id"], "type": "grounding",
                "image_id": images[image_index]["image_id"],
                "score": 1.0,
                "bbox": [x, y, PATCH_SIZE, PATCH_SIZE],
            })
            continue
        if not hits and coarse:
            hits = [(False, score, score, index, x * COARSE_SCALE, y * COARSE_SCALE)
                    for score, index, x, y in coarse[:5]]
        if not hits:
            # Deadline or a truncated coarse stage left this query without a
            # candidate. Emit a syntactically valid answer rather than failing.
            n_fallback += 1
            predictions.append({
                "query_id": query["query_id"], "type": "retrieval",
                "ranking": list(fallback_ids),
            })
            predictions.append({
                "query_id": query["query_id"], "type": "grounding",
                "image_id": fallback_ids[0],
                "score": 0.0,
                "bbox": [0, 0, PATCH_SIZE, PATCH_SIZE],
            })
            continue
        hits.sort(key=lambda hit: (hit[0], hit[1], hit[2], -hit[3]), reverse=True)
        _, score, _, best, x, y = hits[0]
        ranking = list(dict.fromkeys([*(hit[3] for hit in hits),
                                      *(hit[1] for hit in coarse), *range(5)]))[:5]
        predictions.append({
            "query_id": query["query_id"], "type": "retrieval",
            "ranking": [images[index]["image_id"] for index in ranking],
        })
        predictions.append({
            "query_id": query["query_id"], "type": "grounding",
            "image_id": images[best]["image_id"],
            "score": min(1.0, max(0.0, float(score))),
            "bbox": [int(x), int(y), PATCH_SIZE, PATCH_SIZE],
        })
    total = time.monotonic() - start
    print(f"Total: {total:.1f}s, fallback answers: {n_fallback}", flush=True)

    if stats is not None:
        anchor_rows = []
        for index, query in enumerate(queries):
            if exact_hits[index]:
                image_index, (x, y) = next(iter(exact_hits[index].items()))
                anchor_rows.append({"query_id": query["query_id"], "hit": True,
                                    "image_id": images[image_index]["image_id"],
                                    "bbox": [x, y]})
            else:
                anchor_rows.append({"query_id": query["query_id"], "hit": False,
                                    "image_id": None, "bbox": None})
        stats.update({
            "anchor_max_count": anchor_max_count,
            "miss_shortlist": miss_limit,
            "full_match_fallback": bool(full_match_fallback),
            "wide_search": bool(wide_search),
            "budget_seconds": budget_seconds,
            "n_anchor_hit": n_anchor,
            "n_miss": len(queries) - n_anchor,
            "n_fallback": n_fallback,
            "n_skipped_images": skipped_images,
            "anchors_disabled": anchors_off,
            "coarse_processed": processed,
            "decode_seconds": round(decode_seconds, 2),
            "anchor_seconds": round(anchor_seconds, 2),
            "coarse_seconds": round(coarse_seconds, 2),
            "scan_seconds": round(scan_seconds, 2),
            "refine_seconds": round(refine_seconds, 2),
            "wide_pairs": wide_pairs,
            "full_match_pairs": full_match_pairs,
            "full_match_seconds": round(full_match_seconds, 2),
            "total_seconds": round(total, 2),
            "anchor_hits": anchor_rows,
            "coarse_orders": coarse_orders if coarse_orders is not None else [
                [image_index for _, image_index, _, _ in
                 sorted(hits, key=lambda hit: hit[0], reverse=True)]
                for hits in coarse_hits
            ],
            "fast_top5": bool(fast_top5),
        })
    return predictions


def input_file(root, relative):
    path = Path(str(relative).replace("\\", "/"))
    if not path.is_absolute():
        path = root / path
    path = path.resolve()
    if not path.is_relative_to(root):
        raise ValueError(f"Input path is outside the dataset: {relative}")
    return path


def row_field(row, *names):
    for name in names:
        if name in row and row[name] not in (None, ""):
            return row[name]
    raise KeyError(f"Missing field {names} in {sorted(row)}")


def as_list(value, what):
    if isinstance(value, list):
        return value
    if isinstance(value, dict):
        for key in ("images", "queries", "data", "items", "list", "results"):
            if isinstance(value.get(key), list):
                return value[key]
        for item in value.values():
            if isinstance(item, list):
                return item
    raise ValueError(f"Cannot read {what}: expected a JSON array")


def read_json(root, names):
    for name in names:
        path = root / name
        if path.is_file():
            return json.loads(path.read_text(encoding="utf-8-sig"))
    for path in sorted(root.glob("*.json")):
        try:
            value = json.loads(path.read_text(encoding="utf-8-sig"))
        except Exception:
            continue
        if isinstance(value, list) and value and isinstance(value[0], dict):
            keys = set(value[0])
            if {"file_name", "filename"} & keys:
                return value
            if {"image_patch", "patch", "patch_path"} & keys:
                return value
    raise FileNotFoundError(f"None of {names} found under {root}")


def load_images(root, info):
    rows = []
    for index, row in enumerate(info, start=1):
        name = str(row_field(row, "file_name", "filename", "image_name", "name", "path"))
        rows.append({
            "image_id": row.get("image_id", index),
            "file_name": name,
            "path": dataset_image_path(root, name, "images"),
        })
    return rows


def load_queries(root, queries):
    rows = []
    for index, row in enumerate(queries, start=1):
        patch = str(row_field(row, "image_patch", "patch", "patch_path", "query_patch"))
        rows.append({
            "query_id": row.get("query_id", index),
            "image_patch": patch,
            "path": dataset_image_path(root, patch, "patches"),
        })
    return rows


def dataset_image_path(root, name, directory):
    path = Path(name.replace("\\", "/"))
    if path.is_absolute():
        return path
    if path.parts[:1] == (directory,):
        return input_file(root, path)
    nested = input_file(root, Path(directory) / path)
    return nested if nested.is_file() else input_file(root, path)


def fallback_predictions(images, queries):
    print("!!! FATAL FALLBACK: writing placeholder predictions for every query !!!",
          flush=True)
    print(f"!!! fallback queries={len(queries)} gallery={len(images)} — these "
          f"answers are placeholders (bbox=[0,0,128,128], score=0) and will score "
          f"near random if this fires on the official set !!!", flush=True)
    ids = [row["image_id"] for row in images[:5]] or [1, 2, 3, 4, 5]
    out = []
    for query in queries:
        out.append({"query_id": query.get("query_id"), "type": "retrieval",
                    "ranking": list(ids)})
        out.append({"query_id": query.get("query_id"), "type": "grounding",
                    "image_id": ids[0], "score": 0.0,
                    "bbox": [0, 0, PATCH_SIZE, PATCH_SIZE]})
    return out


def write_predictions(path, predictions):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    with temp.open("w", encoding="utf-8") as file:
        json.dump(predictions, file, ensure_ascii=False, allow_nan=False)
    temp.replace(path)
    print(f"Wrote {len(predictions)} records to {path}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("paths", nargs="*", type=Path)
    parser.add_argument("--input", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--shortlist", type=int, default=12)
    parser.add_argument("--anchor-max-count", type=int, default=64)
    parser.add_argument("--miss-shortlist", type=int, default=8)
    parser.add_argument("--full-match-fallback", type=int, choices=(0, 1), default=0)
    parser.add_argument("--fast-top5", type=int, choices=(0, 1), default=1)
    parser.add_argument("--wide-search", type=int, choices=(0, 1), default=1)
    parser.add_argument("--budget-seconds", type=float,
                        default=os.environ.get("QIYUAN_BUDGET_SECONDS", "2700"))
    parser.add_argument("--sparse-retrieval", type=int, choices=(0, 1, 2, 3),
                        default=os.environ.get("QIYUAN_SPARSE_RETRIEVAL", "0"),
                        help="0 disables RootSIFT, 1 uses a global cap, 2 uses tiles, 3 adds mirrored views")
    parser.add_argument("--sparse-workers", type=int, choices=range(1, 5),
                        default=os.environ.get("QIYUAN_SPARSE_WORKERS", "3"),
                        help="Bound parallel gallery extraction in mode 3")
    parser.add_argument("--sparse-affine-refine", action="store_true",
                        default=os.environ.get("QIYUAN_SPARSE_AFFINE_REFINE") == "1",
                        help="Verify sparse transforms against original image pixels")
    parser.add_argument("--sparse-gallery-scale", type=float,
                        default=os.environ.get("QIYUAN_SPARSE_GALLERY_SCALE", "0.65"))
    parser.add_argument("--sparse-rescue-scale", type=float,
                        default=os.environ.get("QIYUAN_SPARSE_RESCUE_SCALE", "0"),
                        help="Try this second scale for unverified sparse queries, or 0 to disable it")
    parser.add_argument("--sparse-device", choices=("cpu", "cuda"),
                        default=os.environ.get("QIYUAN_SPARSE_DEVICE", "cpu"))
    parser.add_argument("--lightglue-dir", type=Path,
                        default=os.environ.get("QIYUAN_LIGHTGLUE_DIR"))
    parser.add_argument("--lightglue-candidates", type=int, choices=range(5, 13), default=5)
    parser.add_argument("--model-dir", type=Path, default=os.environ.get("QIYUAN_MODEL_DIR"))
    parser.add_argument("--model-profile",
                        choices=("dino", "dino-sift", "loftr", "both",
                                 "r10-base", "r10-dino", "r10-loftr", "r10-both"),
                        default=os.environ.get("QIYUAN_MODEL_PROFILE", "dino-sift"))
    parser.add_argument("--model-device", choices=("auto", "cpu", "cuda", "mps"),
                        default=os.environ.get("QIYUAN_MODEL_DEVICE", "auto"))
    parser.add_argument("--diagnostics", type=Path, default=os.environ.get("QIYUAN_DIAGNOSTICS"))
    args, _ = parser.parse_known_args()
    if not 0 < args.sparse_gallery_scale <= 1:
        parser.error("--sparse-gallery-scale must be greater than 0 and at most 1")
    if not 0 <= args.sparse_rescue_scale <= 1:
        parser.error("--sparse-rescue-scale must be between 0 and 1")
    if args.sparse_rescue_scale and args.sparse_retrieval != 3:
        parser.error("--sparse-rescue-scale requires --sparse-retrieval 3")

    root = args.input or (args.paths[0] if args.paths else Path("/input_path"))
    output = args.output or (args.paths[1] if len(args.paths) > 1 else Path("/output_path/pred.json"))
    root = root.resolve()
    print(f"Input: {root}\nOutput: {output}", flush=True)

    images = []
    queries = []
    start = time.monotonic()
    r10 = args.model_profile.startswith("r10-")
    if args.model_profile == "r10-base":
        args.model_dir = None
    elif r10 and not args.model_dir:
        parser.error("The selected r10 model profile requires --model-dir")
    diagnostics = {} if args.diagnostics or args.lightglue_dir or r10 or args.sparse_rescue_scale else None
    model_hints = [] if args.sparse_retrieval or args.model_dir or diagnostics is not None else None
    multi_view = args.sparse_retrieval == 3
    audit_input = multi_view or r10
    unreadable_queries = set()
    decoded_gallery, unreadable_gallery = set(), set()
    dimension_mismatches, reoriented_gallery, resized_patches = set(), set(), set()
    baseline_budget = args.budget_seconds
    if r10 and baseline_budget > 0:
        baseline_budget = min(baseline_budget, 650.0, 0.22 * baseline_budget)
    elif (args.sparse_retrieval or args.model_dir or args.lightglue_dir) and baseline_budget > 0:
        baseline_budget = min(baseline_budget, 1050.0)
        if multi_view:
            # Anchor matching is exact-pixel and fails on re-encoded patches, and
            # coarse 16x16 localisation drifts; both are wasted effort at official
            # scale. Give the anchor+coarse stage a short share and hand the saved
            # time to RootSIFT geometric verification, which now handles every
            # anchor-miss query.
            baseline_budget = min(baseline_budget, 600.0, 0.20 * args.budget_seconds)
    try:
        info = as_list(read_json(root, ["info.json", "image_info.json", "images.json"]), "info")
        query_rows = as_list(read_json(root, ["queries.json", "query.json", "queries_info.json"]),
                             "queries")
        images = load_images(root, info)
        queries = load_queries(root, query_rows)
        declared_size = {row["image_id"]: (meta.get("height"), meta.get("width"))
                         for row, meta in zip(images, info)}
        print(f"{len(images)} gallery images, {len(queries)} queries", flush=True)

        def read_gallery(row):
            if not audit_input:
                return decode_image(row["path"].read_bytes())
            image_id = row["image_id"]
            try:
                data = row["path"].read_bytes()
                pixels = decode_image(data)
                expected = declared_size[image_id]
                if all(isinstance(size, int) and size > 0 for size in expected):
                    if pixels.shape[:2] != expected and pixels.shape[:2] == expected[::-1]:
                        oriented = decode_image(data, respect_orientation=True)
                        if oriented.shape[:2] == expected:
                            pixels = oriented
                            reoriented_gallery.add(image_id)
                    if pixels.shape[:2] != expected:
                        dimension_mismatches.add(image_id)
                decoded_gallery.add(image_id)
                return pixels
            except (OSError, ValueError, cv.error):
                unreadable_gallery.add(image_id)
                raise

        def read_patch(row):
            try:
                pixels = decode_image(row["path"].read_bytes())
                if audit_input and pixels.shape[:2] != (PATCH_SIZE, PATCH_SIZE):
                    resized_patches.add(row["query_id"])
                return pixels
            except Exception as error:
                unreadable_queries.add(row["query_id"])
                print(f"Skip unreadable patch {row['image_patch']}: {error}", flush=True)
                return np.zeros((PATCH_SIZE, PATCH_SIZE, 3), np.uint8)

        predictions = predict(
            images, queries, read_gallery, read_patch,
            args.shortlist, args.anchor_max_count, args.miss_shortlist,
            bool(args.full_match_fallback), None, bool(args.fast_top5),
            baseline_budget, bool(args.wide_search), model_hints,
        )
    except Exception:
        traceback.print_exc()
        print("Falling back to a minimal valid prediction file", flush=True)
        predictions = fallback_predictions(images, queries)
        if diagnostics is not None:
            diagnostics["fatal_fallback"] = True
    write_predictions(output, predictions)
    deadline = start + args.budget_seconds if args.budget_seconds > 0 else float("inf")
    sparse_deadline = deadline
    if args.sparse_retrieval == 3 and args.budget_seconds > 0:
        # Leave a separate window for the GPU rescue pass after full-gallery RootSIFT.
        # NOTE: previously gated on `r10 and model_dir`, which silently disabled the
        # split whenever the entry point ran without --model-profile r10-*. At official
        # scale that let the rescue pass re-scan the whole gallery and push total time
        # past the 55% mark (2981s of a 3300s budget on a 5060 Ti). RootSIFT owns the
        # first 55% of the budget; rescue runs in the remaining window only.
        sparse_deadline = start + 0.55 * args.budget_seconds
    if args.lightglue_dir and args.budget_seconds > 0:
        # RootSIFT now owns most of the budget: the anchor+coarse stage has been
        # cut short, so start sparse retrieval as soon as the baseline returns and
        # let it run until the LightGlue share. This gives geometric verification
        # the time it needs to cover the full gallery for every anchor-miss query.
        sparse_share = 0.92 if multi_view else 0.8
        sparse_deadline = min(sparse_deadline,
                              start + max(baseline_budget, args.budget_seconds * sparse_share))
    if args.sparse_retrieval and model_hints and len(model_hints) == len(queries):
        try:
            from sparse_retrieval import retrieve_sparse

            predictions = retrieve_sparse(images, queries, read_gallery, read_patch, predictions,
                                          model_hints, sparse_deadline, diagnostics,
                                          spatial=args.sparse_retrieval >= 2, multi_view=multi_view,
                                          workers=args.sparse_workers if multi_view else 1,
                                          verify_affine=args.sparse_affine_refine,
                                          tiled_scale=args.sparse_gallery_scale,
                                          device=args.sparse_device)
            write_predictions(output, predictions)
            if args.sparse_rescue_scale and diagnostics.get("sift_gallery_count") == len(images):
                anchored = set(diagnostics["sift_first_choice_ids"])
                eligible = {index for index, query in enumerate(queries)
                            if not model_hints[index][0] and query["query_id"] not in anchored
                            and predictions[2 * index + 1]["score"] < 0.86}
                rescue = {"eligible_queries": len(eligible)}
                diagnostics["sift_rescue"] = rescue
                if eligible and time.monotonic() < sparse_deadline:
                    print(f"RootSIFT rescue for {len(eligible)} queries", flush=True)
                    predictions = retrieve_sparse(
                        images, queries, read_gallery, read_patch, predictions, model_hints,
                        sparse_deadline, rescue, spatial=True, multi_view=True,
                        workers=args.sparse_workers, verify_affine=True,
                        tiled_scale=args.sparse_rescue_scale, eligible_indices=eligible,
                        device=args.sparse_device,
                    )
                    rescue.pop("sift_candidates", None)
                    rescue.pop("sift_first_choice_ids", None)
                    rescue.pop("sift_affine_verified_ids", None)
                    write_predictions(output, predictions)
        except Exception as error:
            traceback.print_exc()
            if diagnostics is not None:
                diagnostics["sift_error"] = str(error)
            print("RootSIFT pass failed; baseline predictions are available", flush=True)
    if diagnostics is not None:
        diagnostics["unreadable_queries"] = list(unreadable_queries)
        diagnostics["baseline_candidates"] = [
            {"query_id": row["query_id"],
             "exact": [images[index]["image_id"] for index in exact],
             "image_ids": [images[index]["image_id"] for index in seeds],
             "locations": [[images[index]["image_id"], x, y]
                           for index, (x, y) in seeds.items()]}
            for row, (exact, seeds) in zip(queries, model_hints)
        ]
    if args.lightglue_dir and model_hints and len(model_hints) == len(queries):
        if time.monotonic() < deadline:
            try:
                from lightglue_rerank import rerank

                predictions, stats = rerank(
                    images, queries, predictions, diagnostics,
                    args.lightglue_dir / "lightglue.py",
                    args.lightglue_dir / "sift_lightglue.pth",
                    args.model_device, deadline, args.lightglue_candidates,
                    read_gallery=read_gallery if multi_view else None,
                )
                diagnostics["lightglue"] = stats
                print(f"LightGlue: {json.dumps(stats)}", flush=True)
                if stats["accepted_queries"]:
                    write_predictions(output, predictions)
            except Exception:
                traceback.print_exc()
                print("LightGlue pass failed; previous predictions are available", flush=True)
        else:
            print("LightGlue skipped at the inference deadline", flush=True)
    if args.model_dir and model_hints and len(model_hints) == len(queries):
        try:
            from visual_retrieval import improve_predictions

            improved = improve_predictions(
                images, queries, read_gallery, read_patch, predictions, model_hints,
                args.model_dir, args.model_profile, args.model_device, deadline, diagnostics,
            )
            write_predictions(output, improved)
        except Exception as error:
            traceback.print_exc()
            if diagnostics is not None:
                diagnostics["model_error"] = str(error)
            print("Model pass failed; baseline predictions are available", flush=True)
    elif r10 and args.model_dir:
        diagnostics["model_error"] = "Incomplete baseline hints"
    if audit_input:
        audit = {
            "gallery": len(images), "queries": len(queries),
            "unique_gallery_ids": len({row["image_id"] for row in images}),
            "unique_query_ids": len({row["query_id"] for row in queries}),
            "decoded_gallery": len(decoded_gallery), "unreadable_gallery": len(unreadable_gallery),
            "dimension_mismatches": len(dimension_mismatches),
            "reoriented_gallery": len(reoriented_gallery), "unreadable_queries": len(unreadable_queries),
            "resized_queries": len(resized_patches),
            "anchors": sum(bool(exact) for exact, _ in model_hints),
            "unique_anchors": sum(len(exact) == 1 for exact, _ in model_hints),
            "queries_without_baseline_candidates": sum(not exact and not seeds
                                                       for exact, seeds in model_hints),
            "prediction_records": len(predictions), "seconds": round(time.monotonic() - start, 2),
        }
        if diagnostics is not None:
            for key in ("sift_gallery_count", "sift_first_choices", "sift_query_views",
                        "sift_mirrored_first_choices", "lightglue", "model_error",
                        "sift_affine_choices", "sift_affine_pairs", "sift_tiled_scale", "sift_error",
                        "sift_device", "sift_query_seconds", "sift_feature_seconds",
                        "sift_search_seconds", "sift_geometry_seconds",
                        "sift_rescue",
                        "model_profile", "model_device", "model_status", "active_queries",
                        "encoded_gallery_images", "model_seconds", "updated_queries",
                        "candidate_pairs_planned", "candidate_pairs_scored",
                        "queries_without_model_candidates", "geometry_pairs", "loftr_matches"):
                if key in diagnostics:
                    audit[key] = diagnostics[key]
            diagnostics["run_audit"] = audit
        print(f"Run audit: {json.dumps(audit)}", flush=True)
    if args.diagnostics:
        args.diagnostics.parent.mkdir(parents=True, exist_ok=True)
        args.diagnostics.write_text(json.dumps(diagnostics, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
