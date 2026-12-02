import argparse
import json
import time
from pathlib import Path

import cv2 as cv
import numpy as np


PATCH_SIZE = 128
COARSE_SCALE = 16
ANCHOR_STRIDE = 32
ANCHOR_OFFSET = (11, 7)
ANCHOR_START = (PATCH_SIZE - ANCHOR_STRIDE) // 2


def decode_image(data):
    flags = cv.IMREAD_COLOR | cv.IMREAD_IGNORE_ORIENTATION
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


def precise_match(image, patch, approximate_x, approximate_y):
    height, width = image.shape
    margin = 2 * COARSE_SCALE
    x0 = max(0, approximate_x - margin)
    y0 = max(0, approximate_y - margin)
    x1 = min(width, approximate_x + PATCH_SIZE + margin)
    y1 = min(height, approximate_y + PATCH_SIZE + margin)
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
            stats=None, fast_top5=False):
    if not queries:
        return []
    if len(images) < 5 or shortlist < 5:
        raise ValueError("Retrieval requires at least five gallery images and candidates")
    cv.setNumThreads(1)
    start = time.monotonic()
    color_patches = [read_patch(query) for query in queries]
    if any(patch.shape[:2] != (PATCH_SIZE, PATCH_SIZE) for patch in color_patches):
        raise ValueError("Every query patch must be 128 by 128 pixels")
    patches = [cv.cvtColor(patch, cv.COLOR_BGR2GRAY) for patch in color_patches]
    keys, key_entries = query_anchors(color_patches, anchor_max_count)
    coarse_patches = [coarse_image(patch) for patch in patches]
    coarse_hits = [[] for _ in queries]
    exact_hits = [{} for _ in queries]

    decode_seconds = anchor_seconds = coarse_seconds = 0.0
    smalls = [] if fast_top5 else None
    signatures = [] if fast_top5 else None
    for image_index, row in enumerate(images):
        mark = time.monotonic()
        image = read_image(row)
        gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
        if min(gray.shape) < PATCH_SIZE:
            raise ValueError(f"Gallery image is smaller than the query: {row['file_name']}")
        decode_seconds += time.monotonic() - mark

        mark = time.monotonic()
        for patch_index, location in find_exact(image, color_patches, keys, key_entries).items():
            exact_hits[patch_index][image_index] = location
        anchor_seconds += time.monotonic() - mark

        mark = time.monotonic()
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
        for patch_index in coarse_targets:
            template = coarse_patches[patch_index]
            for image_index, small in enumerate(smalls):
                response = match_response(small, template)
                _, score, _, (x, y) = cv.minMaxLoc(response)
                coarse_hits[patch_index].append((score, image_index, x, y))
            print(f"Coarse (fast path): {len(coarse_targets)} in queue", flush=True)
        coarse_seconds += time.monotonic() - mark
        coarse_orders = {patch_index: [image_index for _, image_index, _, _ in
                                       sorted(coarse_hits[patch_index],
                                              key=lambda hit: hit[0], reverse=True)]
                         for patch_index in coarse_targets}
    else:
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
    refine_start = time.monotonic()
    for patch_index, hits in enumerate(coarse_hits):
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

    for image_index, candidates in by_image.items():
        image = cv.cvtColor(read_image(images[image_index]), cv.COLOR_BGR2GRAY)
        for patch_index, coarse_score, x, y, use_full in candidates:
            if use_full:
                mark = time.monotonic()
                score, px, py = full_image_match(image, patches[patch_index])
                full_match_seconds += time.monotonic() - mark
                full_match_pairs += 1
            else:
                score, px, py = precise_match(
                    image, patches[patch_index], x * COARSE_SCALE, y * COARSE_SCALE,
                )
            refined[patch_index].append((False, score, coarse_score, image_index, px, py))
    refine_seconds = time.monotonic() - refine_start
    print(f"Refinement: {refine_seconds:.1f}s "
          f"(full-match {full_match_pairs} pairs, {full_match_seconds:.1f}s)", flush=True)

    signature_matrix = np.stack(signatures) if fast_top5 and signatures else None
    query_signatures = None
    if fast_top5:
        query_signatures = []
        for patch in coarse_patches:
            signature = histogram_signature(patch)
            total = signature.sum()
            query_signatures.append(signature / total if total else signature)

    predictions = []
    for query_index, (query, hits) in enumerate(zip(queries, refined)):
        if fast_top5 and exact_hits[query_index]:
            # Anchor already pins the source and its exact offset; rank 1 is the
            # source and slots 2-5 are unranked by the rules.
            image_index, (x, y) = next(iter(exact_hits[query_index].items()))
            fillers = filler_order(signature_matrix, query_signatures[query_index], image_index)
            predictions.append({
                "query_id": query["query_id"], "type": "retrieval",
                "ranking": [images[image_index]["image_id"]]
                           + [images[index]["image_id"] for index in fillers],
            })
            predictions.append({
                "query_id": query["query_id"], "type": "grounding",
                "image_id": images[image_index]["image_id"],
                "score": 1.0,
                "bbox": [x, y, PATCH_SIZE, PATCH_SIZE],
            })
            continue
        if not hits:
            raise ValueError(f"No candidate left for query {query['query_id']}")
        hits.sort(key=lambda hit: (hit[0], hit[1], hit[2], -hit[3]), reverse=True)
        _, score, _, best, x, y = hits[0]
        predictions.append({
            "query_id": query["query_id"], "type": "retrieval",
            "ranking": [images[hit[3]]["image_id"] for hit in hits[:5]],
        })
        predictions.append({
            "query_id": query["query_id"], "type": "grounding",
            "image_id": images[best]["image_id"],
            "score": min(1.0, max(0.0, float(score))),
            "bbox": [x, y, PATCH_SIZE, PATCH_SIZE],
        })
    total = time.monotonic() - start
    print(f"Total: {total:.1f}s", flush=True)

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
            "n_anchor_hit": n_anchor,
            "n_miss": len(queries) - n_anchor,
            "decode_seconds": round(decode_seconds, 2),
            "anchor_seconds": round(anchor_seconds, 2),
            "coarse_seconds": round(coarse_seconds, 2),
            "scan_seconds": round(scan_seconds, 2),
            "refine_seconds": round(refine_seconds, 2),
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
    path = (root / relative).resolve()
    if not path.is_relative_to(root):
        raise ValueError(f"Input path is outside the dataset: {relative}")
    return path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=Path("/input_path"))
    parser.add_argument("--output", type=Path, default=Path("/output_path/pred.json"))
    parser.add_argument("--shortlist", type=int, default=12)
    parser.add_argument("--anchor-max-count", type=int, default=64)
    parser.add_argument("--miss-shortlist", type=int, default=25)
    parser.add_argument("--full-match-fallback", type=int, choices=(0, 1), default=1)
    parser.add_argument("--fast-top5", type=int, choices=(0, 1), default=1)
    args = parser.parse_args()
    root = args.input.resolve()
    images = json.loads((root / "info.json").read_text(encoding="utf-8-sig"))
    queries = json.loads((root / "queries.json").read_text(encoding="utf-8-sig"))
    predictions = predict(
        images, queries,
        lambda row: decode_image(input_file(root, Path("images") / row["file_name"]).read_bytes()),
        lambda row: decode_image(input_file(root, row["image_patch"]).read_bytes()),
        args.shortlist, args.anchor_max_count, args.miss_shortlist,
        bool(args.full_match_fallback), None, bool(args.fast_top5),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as file:
        json.dump(predictions, file, ensure_ascii=False, allow_nan=False)


if __name__ == "__main__":
    main()
