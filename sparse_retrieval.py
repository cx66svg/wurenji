"""Bounded full-gallery RootSIFT retrieval for rotated or resized patches."""

import math
import os
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext

import cv2 as cv
import numpy as np


PATCH_SIZE = 128
GALLERY_BLOCK = 40
# NOTE: the former PRESERVE_NCC=0.93 score gate was removed. An anchor miss means
# the patch was re-encoded, so a high coarse NCC score is untrustworthy; every
# anchor-miss query is now forced through RootSIFT geometric verification.


def features(gray, detector, scale):
    if scale != 1:
        interpolation = cv.INTER_AREA if scale < 1 else cv.INTER_LINEAR
        gray = cv.resize(gray, None, fx=scale, fy=scale, interpolation=interpolation)
    keypoints, descriptors = detector.detectAndCompute(gray, None)
    if descriptors is None or descriptors.shape[0] == 0 or len(keypoints) == 0:
        return np.empty((0, 2), np.float32), np.empty((0, 128), np.float32)
    coordinates = np.asarray([point.pt for point in keypoints], dtype=np.float32).reshape(-1, 2) / scale
    root_sift = np.sqrt(descriptors / np.maximum(descriptors.sum(axis=1, keepdims=True), 1e-8))
    return coordinates, root_sift


def tiled_features(gray, detector, deadline, scale=0.65):
    side, margin = 512, 32
    height, width = gray.shape
    points, vectors = [], []
    for y in range(0, height, side):
        for x in range(0, width, side):
            if time.monotonic() >= deadline:
                break
            left, top = max(0, x - margin), max(0, y - margin)
            right, bottom = min(width, x + side + margin), min(height, y + side + margin)
            if min(right - left, bottom - top) < 16:
                continue
            xy, root = features(gray[top:bottom, left:right], detector, scale)
            xy += (left, top)
            inside = ((xy[:, 0] >= x) & (xy[:, 0] < x + side) &
                      (xy[:, 1] >= y) & (xy[:, 1] < y + side))
            points.append(xy[inside])
            vectors.append(root[inside])
        if time.monotonic() >= deadline:
            break
    if not points:
        return np.empty((0, 2), np.float32), np.empty((0, 128), np.float32)
    return np.concatenate(points), np.concatenate(vectors)


def coordinate_keys(points):
    rounded = np.rint(points).astype(np.int64)
    return (rounded[:, 0] << 32) | rounded[:, 1]


def geometric_candidate(keypoints, gallery_points, matches, shape, wider_scale=False,
                        query_keys=None, gallery_keys=None):
    query_keys = coordinate_keys(keypoints) if query_keys is None else query_keys
    gallery_keys = coordinate_keys(gallery_points) if gallery_keys is None else gallery_keys
    used_query, used_gallery, unique = set(), set(), []
    for query_index, (gallery_index, distance) in sorted(matches.items(), key=lambda item: item[1][1]):
        query_point = query_keys[query_index]
        gallery_point = gallery_keys[gallery_index]
        if query_point not in used_query and gallery_point not in used_gallery:
            unique.append((query_index, gallery_index, distance))
            used_query.add(query_point)
            used_gallery.add(gallery_point)
    if len(unique) < 3:
        return None
    query_indices, gallery_indices, distances = zip(*unique)
    points = keypoints[list(query_indices)]
    if min(np.ptp(points, axis=0)) < 12:
        return None
    predicted = gallery_points[list(gallery_indices)]
    matrix, support = cv.estimateAffinePartial2D(
        points, predicted, method=cv.RANSAC, ransacReprojThreshold=4.0, maxIters=400,
    )
    if matrix is None:
        return None
    inliers = support.ravel().astype(bool)
    count = int(inliers.sum())
    scale = math.hypot(matrix[0, 0], matrix[1, 0])
    low, high = (0.35, 3.0) if wider_scale else (0.5, 2.0)
    if not low <= scale <= high or count < (3 if 0.5 <= scale <= 2.0 else 5):
        return None
    spread = np.ptp(points[inliers], axis=0)
    if min(spread) < 12:
        return None
    center = (PATCH_SIZE - 1) / 2
    cx, cy = matrix @ np.asarray((center, center, 1))
    height, width = shape
    if not (0 <= cx < width and 0 <= cy < height):
        return None
    x, y = map(int, np.clip(np.rint((cx - center, cy - center)), 0,
                            (width - PATCH_SIZE, height - PATCH_SIZE)))
    return (count, float(np.prod(spread)), -float(np.median(np.asarray(distances)[inliers])),
            x, y, tuple(matrix.ravel()))


def affine_agreement(patch, gallery, transform):
    matrix = np.asarray(transform).reshape(2, 3)
    yy, xx = np.indices(patch.shape, dtype=np.float32)
    u = matrix[0, 0] * xx + matrix[0, 1] * yy + matrix[0, 2]
    v = matrix[1, 0] * xx + matrix[1, 1] * yy + matrix[1, 2]
    height, width = gallery.shape
    valid = (u >= 2) & (v >= 2) & (u < width - 2) & (v < height - 2)
    valid &= ((xx >= 4) & (yy >= 4) & (xx < PATCH_SIZE - 4) &
              (yy < PATCH_SIZE - 4))
    if valid.sum() < 0.60 * valid.size:
        return None
    aligned = cv.warpAffine(gallery, matrix, patch.shape[::-1],
                            flags=cv.INTER_LINEAR | cv.WARP_INVERSE_MAP)

    def normalize(values):
        values = values[valid].astype(np.float32)
        values -= values.mean()
        return values / max(1e-6, np.linalg.norm(values))

    def blur(image):
        return cv.GaussianBlur(image, (7, 7), 1.5)

    first, second = blur(patch), blur(aligned)
    smooth = np.dot(normalize(first), normalize(second))
    edges_a = cv.Laplacian(first, cv.CV_32F, ksize=3)
    edges_b = cv.Laplacian(second, cv.CV_32F, ksize=3)
    edges = np.dot(normalize(edges_a), normalize(edges_b))
    return float(0.75 * smooth + 0.25 * edges)


def verify_shortlists(images, read_image, patches, candidates, deadline):
    by_image = defaultdict(list)
    for index, hits in enumerate(candidates):
        best = {}
        for hit in sorted(hits, reverse=True):
            best.setdefault(hit[3], hit)
        for hit in list(best.values())[:4]:
            by_image[-hit[3]].append((index, hit))
    scored = defaultdict(list)
    for image_index, pairs in by_image.items():
        if time.monotonic() >= deadline:
            break
        try:
            gray = cv.cvtColor(read_image(images[image_index]), cv.COLOR_BGR2GRAY)
        except (OSError, ValueError, cv.error):
            continue
        for index, hit in pairs:
            if time.monotonic() >= deadline:
                break
            count, _, _, _, _, _, original, transform = hit
            patch = patches[index] if original else cv.flip(patches[index], 1)
            agreement = affine_agreement(patch, gray, transform)
            if agreement is not None:
                rank = agreement * 0.80 + 0.20 * min(count / 12, 1.0)
                scored[index].append((rank, agreement, hit))
    return scored


# Per-tile SIFT feature budget for the spatial (tiled) gallery path.
# 160 was the original hard-coded value; it is far too sparse when the gallery
# holds ~1000 aerial frames, since SIFT descriptors from a different capture of
# the same spot only match when the tile carries enough keypoints. Exposed as an
# env var so the budget can be tuned without a code change; default preserves the
# previous behaviour exactly.
TILE_FEATURES = int(os.environ.get("QIYUAN_TILE_FEATURES", "160"))


# Minimum inlier count for a geometric fit to be promoted to the query's first
# choice. Was hard-coded 5. Lowering it lets weaker-but-still-verified fits win,
# which helps when the patch and gallery were captured under different exposure
# and only a few keypoints survive; the risk is admitting false positives that
# displace an already-correct top-1. Default 5 preserves the previous behaviour.
FIRST_CHOICE_MIN_INLIERS = int(os.environ.get("QIYUAN_FIRST_CHOICE_MIN_INLIERS", "5"))


def index_gallery_block(images, indexes, read_image, detector, deadline, spatial,
                        pool=None, tiled_scale=0.65):
    coordinates, descriptors, image_ids, shapes = [], [], [], {}

    def extract(index):
        if time.monotonic() >= deadline:
            return None
        try:
            color = read_image(images[index])
        except (OSError, ValueError):
            return None
        gray = cv.cvtColor(color, cv.COLOR_BGR2GRAY)
        if min(gray.shape) < PATCH_SIZE:
            return None
        if spatial:
            tile_detector = cv.SIFT_create(nfeatures=TILE_FEATURES, contrastThreshold=0.015) if pool else detector
            points, vectors = tiled_features(gray, tile_detector, deadline, tiled_scale)
        else:
            points, vectors = features(gray, detector, min(0.65, 2200 / max(gray.shape)))
        if time.monotonic() >= deadline:
            return None
        return index, points, vectors, gray.shape

    results = pool.map(extract, indexes) if pool else map(extract, indexes)
    for result in results:
        if result is None:
            continue
        index, points, vectors, shape = result
        coordinates.append(points)
        descriptors.append(vectors)
        image_ids.append(np.full(len(vectors), index, dtype=np.int32))
        shapes[index] = shape
    return coordinates, descriptors, image_ids, shapes


def cuda_neighbors(query_tensor, vectors):
    import torch

    vectors = torch.as_tensor(vectors, device=query_tensor.device, dtype=query_tensor.dtype)
    neighbors, distances = [], []
    with torch.inference_mode():
        for batch in query_tensor.split(256):
            similarities = batch @ vectors.T
            values, ids = similarities.topk(10, dim=1)
            neighbors.append(ids.to(torch.int32))
            distances.append((2.0 - 2.0 * values.float()).clamp_min_(0.0))
    return torch.cat(neighbors).cpu().numpy(), torch.cat(distances).cpu().numpy()


def retrieve_sparse(images, queries, read_image, read_patch, baseline, hints, deadline,
                    diagnostics=None, spatial=False, multi_view=False, workers=1,
                    verify_affine=False, tiled_scale=0.65, eligible_indices=None, device="cpu"):
    # An anchor miss means the patch was re-encoded relative to the gallery, so a
    # high coarse NCC score is unreliable. Force every anchor-miss query through
    # geometric verification instead of letting the 0.93 score gate skip it.
    active = [index for index, (exact, _) in enumerate(hints)
              if not exact and (eligible_indices is None or index in eligible_indices)]
    if not active or time.monotonic() >= deadline:
        return baseline
    start_time = time.monotonic()
    scan_deadline = deadline
    if verify_affine and math.isfinite(deadline):
        scan_deadline -= min(120.0, (deadline - start_time) * 0.12)
    cv.setNumThreads(1 if workers > 1 else 2)
    cv.setRNGSeed(20261203)
    query_detector = cv.SIFT_create(nfeatures=128, contrastThreshold=0.012)
    gallery_detector = cv.SIFT_create(nfeatures=TILE_FEATURES if spatial else 2800,
                                     contrastThreshold=0.015 if spatial else 0.018)
    views = []
    patch_images = []
    for local_index, index in enumerate(active):
        if time.monotonic() >= deadline:
            return baseline
        patch = read_patch(queries[index])
        gray = cv.cvtColor(patch, cv.COLOR_BGR2GRAY)
        gray = cv.resize(gray, (PATCH_SIZE, PATCH_SIZE), interpolation=cv.INTER_AREA)
        patch_images.append(gray)
        main = features(gray, query_detector, 1.5)
        if spatial:
            extra = features(gray, query_detector, 1.0)
            main = tuple(np.concatenate((first, second)) for first, second in zip(main, extra))
        views.append((local_index, False, *main))
        if multi_view:
            mirrored = features(cv.flip(gray, 1), query_detector, 1.5)
            views.append((local_index, True, *mirrored))
    offsets = np.cumsum([0, *(len(points) for _, _, points, _ in views)])
    query_vectors = np.concatenate([vectors for _, _, _, vectors in views])
    view_keys = [coordinate_keys(points) for _, _, points, _ in views]
    if not len(query_vectors):
        return baseline
    query_tensor = None
    if device == "cuda":
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested for RootSIFT neighbors but unavailable")
        query_tensor = torch.as_tensor(query_vectors, device="cuda", dtype=torch.float16)
    candidates = [[] for _ in active]
    scanned = 0
    query_seconds = time.monotonic() - start_time
    feature_seconds = search_seconds = geometry_seconds = 0.0
    block = 16 if spatial else GALLERY_BLOCK
    order = range(len(images))
    if multi_view and len(images) >= 128:
        # Cover the ordered gallery evenly if the time budget interrupts scanning.
        stride = math.ceil(len(images) / 8)
        order = [index for offset in range(stride)
                 for index in range(offset, len(images), stride)]
    workers = workers if spatial else 1
    extractor = ThreadPoolExecutor(max_workers=workers) if workers > 1 else nullcontext()
    with extractor as pool:
        for start in range(0, len(images), block):
            if time.monotonic() >= scan_deadline:
                break
            stage_started = time.monotonic()
            points, vectors, owners, shapes = index_gallery_block(
                images, order[start:start + block], read_image, gallery_detector, scan_deadline, spatial, pool,
                tiled_scale=tiled_scale,
            )
            feature_seconds += time.monotonic() - stage_started
            scanned += len(shapes)
            if not points:
                continue
            points = np.concatenate(points)
            vectors = np.concatenate(vectors)
            owners = np.concatenate(owners)
            if len(vectors) < 10:
                continue
            stage_started = time.monotonic()
            if query_tensor is None:
                flann = cv.flann_Index(vectors, {"algorithm": 1, "trees": 4})
                neighbors, distances = flann.knnSearch(query_vectors, 10, params={"checks": 64})
            else:
                neighbors, distances = cuda_neighbors(query_tensor, vectors)
            search_seconds += time.monotonic() - stage_started
            stage_started = time.monotonic()
            point_keys = coordinate_keys(points)
            for view_index, (index, mirrored, keypoints, _) in enumerate(views):
                if time.monotonic() >= scan_deadline:
                    break
                begin, end = offsets[view_index:view_index + 2]
                matches_by_image = defaultdict(dict)
                near, errors = neighbors[begin:end], distances[begin:end]
                valid = np.logical_and.accumulate((near >= 0) & (errors <= 0.30), axis=1)
                keypoint_ids, neighbor_ids = np.nonzero(valid)
                matches = near[keypoint_ids, neighbor_ids]
                for owner, keypoint, match, distance in zip(
                        owners[matches].tolist(), keypoint_ids.tolist(), matches.tolist(),
                        errors[keypoint_ids, neighbor_ids].tolist()):
                    matches_by_image[owner].setdefault(keypoint, (match, distance))
                ordered = sorted(matches_by_image, key=lambda idx: len(matches_by_image[idx]), reverse=True)
                for image_index in ordered[:16]:
                    matches = matches_by_image[image_index]
                    if len(matches) < 3:
                        break
                    fit = geometric_candidate(keypoints, points, matches, shapes[image_index],
                                              wider_scale=multi_view, query_keys=view_keys[view_index],
                                              gallery_keys=point_keys)
                    if fit is not None:
                        count, spread, confidence, x, y, transform = fit
                        candidates[index].append((count, spread, confidence, -image_index, x, y,
                                                  not mirrored, transform))
            geometry_seconds += time.monotonic() - stage_started
            print(f"RootSIFT gallery: {scanned}/{len(images)}", flush=True)

    predictions = list(baseline)
    confident = mirrored_first = 0
    first_choice_ids = []
    scored = verify_shortlists(images, read_image, patch_images, candidates, deadline) if verify_affine else {}
    verified = []
    for local_index, (index, shortlist) in enumerate(zip(active, candidates)):
        if not shortlist:
            continue
        shortlist.sort(reverse=True)
        if multi_view:
            best_by_image = {}
            for hit in shortlist:
                best_by_image.setdefault(hit[3], hit)
            shortlist[:] = best_by_image.values()
        shortlist_scores = sorted(scored.get(local_index, ()), reverse=True)
        first = shortlist[0]
        confirmed = False
        if shortlist_scores:
            best_score, agreement, best = shortlist_scores[0]
            default_score = next((score for score, _, hit in shortlist_scores if hit[3] == first[3]), 0.0)
            threshold = 0.76 if best[0] == 3 else 0.62
            if agreement >= threshold and (first[0] < FIRST_CHOICE_MIN_INLIERS
                                           or best_score >= default_score + 0.06):
                first = best
                shortlist[:] = [best, *(row for row in shortlist if row[3] != best[3])]
                verified.append(queries[index]["query_id"])
                confirmed = True
        count, _, _, image_index, x, y, original, _ = first
        rank = baseline[2 * index]["ranking"]
        found = [images[-hit[3]]["image_id"] for hit in shortlist]
        if count >= FIRST_CHOICE_MIN_INLIERS or confirmed:
            ranking = [*found, *rank]
            predictions[2 * index + 1] = {
                **baseline[2 * index + 1], "image_id": images[-image_index]["image_id"],
                "bbox": [x, y, PATCH_SIZE, PATCH_SIZE], "score": min(0.99, 0.55 + 0.02 * count),
            }
            confident += 1
            first_choice_ids.append(queries[index]["query_id"])
            mirrored_first += not original
        elif spatial:
            # A four-point fit can contribute one alternative. Keep
            # three-point hypotheses for LightGlue without changing Top 5.
            if count < 4:
                continue
            ranking = [rank[0], found[0], *rank[1:]]
        else:
            ranking = [rank[0], *found, *rank[1:]]
        predictions[2 * index] = {**baseline[2 * index], "ranking": list(dict.fromkeys(ranking))[:5]}
    elapsed = time.monotonic() - start_time
    print(f"RootSIFT: {confident}/{len(active)} geometric first choices, {elapsed:.1f}s", flush=True)
    if diagnostics is not None:
        diagnostics.update(sift_gallery_count=scanned, sift_first_choices=confident,
                           sift_first_choice_ids=first_choice_ids,
                           sift_seconds=elapsed, sift_query_views=len(views), sift_workers=workers,
                           sift_mirrored_first_choices=mirrored_first,
                           sift_device=device,
                           sift_query_seconds=query_seconds, sift_geometry_seconds=geometry_seconds,
                           sift_feature_seconds=feature_seconds, sift_search_seconds=search_seconds,
                           sift_tiled_scale=tiled_scale,
                           sift_affine_choices=len(verified), sift_affine_verified_ids=verified,
                           sift_affine_pairs=sum(map(len, scored.values())))
        diagnostics["sift_candidates"] = [
            {"query_id": queries[index]["query_id"],
             "image_ids": [images[-hit[3]]["image_id"] for hit in hits[:8]],
             "locations": [[images[-image_index]["image_id"], x, y, count]
                           for count, _, _, image_index, x, y, _, _ in hits[:8]],
             "mirrored_ids": [images[-hit[3]]["image_id"] for hit in hits[:8] if not hit[6]]}
            for index, hits in zip(active, candidates)
        ]
    return predictions
