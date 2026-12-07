"""Bounded full-gallery RootSIFT retrieval for rotated or resized patches."""

import math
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
    if descriptors is None:
        return np.empty((0, 2), np.float32), np.empty((0, 128), np.float32)
    coordinates = np.asarray([point.pt for point in keypoints], dtype=np.float32) / scale
    root_sift = np.sqrt(descriptors / np.maximum(descriptors.sum(axis=1, keepdims=True), 1e-8))
    return coordinates, root_sift


def tiled_features(gray, detector, deadline):
    side, margin, scale = 512, 32, 0.65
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
            if xy.size == 0:
                # OpenCV 4.x 在无特征时返回 (0,2)，5.x 返回 (0,)，后者不能与偏移量相加。
                # 两种情况都没有可用点，直接跳过即可；对容器内 4.13 的行为没有任何改变。
                continue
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


def geometric_candidate(keypoints, gallery_points, matches, shape, wider_scale=False):
    used_query, used_gallery, unique = set(), set(), []
    for query_index, (gallery_index, distance) in sorted(matches.items(), key=lambda item: item[1][1]):
        query_point = tuple(keypoints[query_index].round())
        gallery_point = tuple(gallery_points[gallery_index].round())
        if query_point not in used_query and gallery_point not in used_gallery:
            unique.append((query_index, gallery_index, distance))
            used_query.add(query_point)
            used_gallery.add(gallery_point)
    if len(unique) < 3:
        return None
    query_indices, gallery_indices, distances = zip(*unique)
    points = keypoints[list(query_indices)]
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
    return count, float(np.prod(spread)), -float(np.median(np.asarray(distances)[inliers])), x, y


def index_gallery_block(images, indexes, read_image, detector, deadline, spatial,
                        pool=None):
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
            tile_detector = cv.SIFT_create(nfeatures=160, contrastThreshold=0.015) if pool else detector
            points, vectors = tiled_features(gray, tile_detector, deadline)
        else:
            points, vectors = features(gray, detector, min(0.65, 2200 / max(gray.shape)))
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


def retrieve_sparse(images, queries, read_image, read_patch, baseline, hints, deadline,
                    diagnostics=None, spatial=False, multi_view=False, workers=1):
    # An anchor miss means the patch was re-encoded relative to the gallery, so a
    # high coarse NCC score is unreliable. Force every anchor-miss query through
    # geometric verification instead of letting the 0.93 score gate skip it.
    active = [index for index, (exact, _) in enumerate(hints)
              if not exact]
    if not active or time.monotonic() >= deadline:
        return baseline
    start_time = time.monotonic()
    cv.setNumThreads(1 if workers > 1 else 2)
    cv.setRNGSeed(20261203)
    query_detector = cv.SIFT_create(nfeatures=128, contrastThreshold=0.012)
    gallery_detector = cv.SIFT_create(nfeatures=160 if spatial else 2800,
                                     contrastThreshold=0.015 if spatial else 0.018)
    views = []
    for local_index, index in enumerate(active):
        if time.monotonic() >= deadline:
            return baseline
        patch = read_patch(queries[index])
        gray = cv.cvtColor(patch, cv.COLOR_BGR2GRAY)
        gray = cv.resize(gray, (PATCH_SIZE, PATCH_SIZE), interpolation=cv.INTER_AREA)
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
    if not len(query_vectors):
        return baseline
    candidates = [[] for _ in active]
    scanned = 0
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
            if time.monotonic() >= deadline:
                break
            points, vectors, owners, shapes = index_gallery_block(
                images, order[start:start + block], read_image, gallery_detector, deadline, spatial, pool,
            )
            scanned += len(shapes)
            if not points:
                continue
            points = np.concatenate(points)
            vectors = np.concatenate(vectors)
            owners = np.concatenate(owners)
            if len(vectors) < 10:
                continue
            flann = cv.flann_Index(vectors, {"algorithm": 1, "trees": 4})
            neighbors, distances = flann.knnSearch(query_vectors, 10, params={"checks": 64})
            for view_index, (index, mirrored, keypoints, _) in enumerate(views):
                if time.monotonic() >= deadline:
                    break
                begin, end = offsets[view_index:view_index + 2]
                matches_by_image = defaultdict(dict)
                for keypoint, (near, errors) in enumerate(zip(neighbors[begin:end], distances[begin:end])):
                    for match, distance in zip(near, errors):
                        if match < 0 or distance > 0.30:
                            break
                        matches_by_image[int(owners[match])].setdefault(keypoint, (match, distance))
                ordered = sorted(matches_by_image, key=lambda idx: len(matches_by_image[idx]), reverse=True)
                for image_index in ordered[:16]:
                    matches = matches_by_image[image_index]
                    if len(matches) < 3:
                        break
                    fit = geometric_candidate(keypoints, points, matches, shapes[image_index],
                                              wider_scale=multi_view)
                    if fit is not None:
                        count, spread, confidence, x, y = fit
                        candidates[index].append((count, spread, confidence, -image_index, x, y,
                                                  not mirrored))
            print(f"RootSIFT gallery: {scanned}/{len(images)}", flush=True)

    predictions = list(baseline)
    confident = mirrored_first = 0
    for index, shortlist in zip(active, candidates):
        if not shortlist:
            continue
        shortlist.sort(reverse=True)
        if multi_view:
            best_by_image = {}
            for hit in shortlist:
                best_by_image.setdefault(hit[3], hit)
            shortlist[:] = best_by_image.values()
        count, _, _, image_index, x, y, original = shortlist[0]
        rank = baseline[2 * index]["ranking"]
        found = [images[-hit[3]]["image_id"] for hit in shortlist]
        if count >= 5:
            ranking = [*found, *rank]
            predictions[2 * index + 1] = {
                **baseline[2 * index + 1], "image_id": images[-image_index]["image_id"],
                "bbox": [x, y, PATCH_SIZE, PATCH_SIZE], "score": min(0.99, 0.55 + 0.02 * count),
            }
            confident += 1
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
                           sift_seconds=elapsed, sift_query_views=len(views), sift_workers=workers,
                           sift_mirrored_first_choices=mirrored_first)
        diagnostics["sift_candidates"] = [
            {"query_id": queries[index]["query_id"],
             "image_ids": [images[-hit[3]]["image_id"] for hit in hits[:8]],
             "locations": [[images[-image_index]["image_id"], x, y, count]
                           for count, _, _, image_index, x, y, _ in hits[:8]],
             "mirrored_ids": [images[-hit[3]]["image_id"] for hit in hits[:8] if not hit[6]]}
            for index, hits in zip(active, candidates)
        ]
    return predictions
