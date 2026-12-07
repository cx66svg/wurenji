"""Offline DINOv2 candidate retrieval and EfficientLoFTR geometric reranking."""

import heapq
import math
import time
from collections import defaultdict

import cv2 as cv
import numpy as np
import torch
from torch.nn import functional as F

from run import PATCH_SIZE, precise_match


CANDIDATES = 8
MATCH_SIZE = 256
PRESERVE_NCC = 0.93


def device_for(name):
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def clamp_origin(x, y, width, height):
    return (int(np.clip(round(x), 0, width - PATCH_SIZE)),
            int(np.clip(round(y), 0, height - PATCH_SIZE)))


class DinoRetriever:
    def __init__(self, directory, device, max_side=1008, candidates=CANDIDATES, half=False,
                 spatial=False):
        from transformers import Dinov2Model

        self.device = device
        self.max_side = max_side
        self.candidates = candidates
        self.spatial = spatial
        self.dtype = torch.float16 if half else torch.float32
        self.encoder = Dinov2Model.from_pretrained(
            directory, local_files_only=True, use_safetensors=True, dtype=self.dtype,
        ).eval().to(device)
        self.patch_size = self.encoder.config.patch_size
        self.tile = 24 * self.patch_size
        self.stride = 20 * self.patch_size
        self.mean = torch.tensor((0.485, 0.456, 0.406), device=device)[None, :, None, None]
        self.std = torch.tensor((0.229, 0.224, 0.225), device=device)[None, :, None, None]

    def tokens(self, images):
        batch = np.stack([cv.cvtColor(image, cv.COLOR_BGR2RGB) for image in images])
        pixels = torch.from_numpy(batch).to(self.device).permute(0, 3, 1, 2).float() / 255
        normalized = ((pixels - self.mean) / self.std).to(self.dtype)
        values = self.encoder(pixel_values=normalized).last_hidden_state
        height, width = pixels.shape[-2:]
        grid = values[:, 1:].transpose(1, 2).reshape(
            len(batch), -1, height // self.patch_size, width // self.patch_size,
        )
        return F.normalize(grid.float(), dim=1)

    def query_features(self, patches):
        side = (8 if self.spatial else 4) * self.patch_size
        descriptors = []
        for start in range(0, len(patches), 32):
            tiles = [cv.resize(patch, (side, side), interpolation=cv.INTER_AREA)
                     for patch in patches[start:start + 32]]
            tokens = self.tokens(tiles)
            if self.spatial:
                descriptors.append(self.spatial_features(tokens, tokens.shape[-1]))
            else:
                descriptors.append(F.normalize(tokens.mean(dim=(2, 3)), dim=1))
        return torch.cat(descriptors)

    def spatial_features(self, tokens, window):
        global_pool = F.avg_pool2d(tokens, window, stride=1)
        quadrants = F.avg_pool2d(tokens, window // 2, stride=1)
        step = window // 2
        height, width = global_pool.shape[-2:]
        grid = [F.normalize(global_pool, dim=1) * math.sqrt(0.65)]
        for y, x in ((0, 0), (0, step), (step, 0), (step, step)):
            part = quadrants[..., y:y + height, x:x + width]
            grid.append(F.normalize(part, dim=1) * math.sqrt(0.35 / 4))
        return torch.cat(grid, dim=1).permute(0, 2, 3, 1).flatten(0, 2).to(self.dtype)

    def starts(self, length):
        border = length - self.tile
        positions = list(range(0, border + 1, self.stride))
        if positions[-1] != border:
            positions.append(border)
        return positions

    def match_image(self, image, descriptors, deadline):
        height, width = image.shape[:2]
        scale = min(0.5, self.max_side / max(width, height))
        sw, sh = max(1, round(width * scale)), max(1, round(height * scale))
        scaled = cv.resize(image, (sw, sh), interpolation=cv.INTER_AREA)
        extra_h = max(self.tile - sh, -sh % self.patch_size)
        extra_w = max(self.tile - sw, -sw % self.patch_size)
        scaled = cv.copyMakeBorder(scaled, 0, extra_h, 0, extra_w, cv.BORDER_REPLICATE)
        origins = [(x, y) for y in self.starts(scaled.shape[0]) for x in self.starts(scaled.shape[1])]
        scores = np.full(len(descriptors), -np.inf, dtype=np.float32)
        centers = np.zeros((len(descriptors), 2), dtype=np.float32)
        batch_size = 4 if self.device.type == "cuda" else 2
        for start in range(0, len(origins), batch_size):
            if time.monotonic() >= deadline:
                break
            origins_batch = np.asarray(origins[start:start + batch_size])
            tiles = [scaled[y:y + self.tile, x:x + self.tile] for x, y in origins_batch]
            tokens = self.tokens(tiles)
            for window in ((2, 4, 6) if self.spatial else (2, 4)):
                if self.spatial:
                    vectors = self.spatial_features(tokens, window)
                    grid_height = tokens.shape[-2] - window + 1
                    grid_width = tokens.shape[-1] - window + 1
                else:
                    vectors = F.avg_pool2d(tokens, window, stride=1)
                    grid_height, grid_width = vectors.shape[-2:]
                    vectors = vectors.permute(0, 2, 3, 1).reshape(-1, tokens.shape[1])
                    vectors = F.normalize(vectors, dim=1)
                yy, xx = np.indices((grid_height, grid_width))
                positions = origins_batch[:, None, :] + (np.stack((xx.ravel(), yy.ravel()), axis=1)
                                                         + window / 2) * self.patch_size
                valid = ((positions[..., 0] < sw) & (positions[..., 1] < sh)).ravel()
                similarities = descriptors @ vectors.T
                similarities.masked_fill_(~torch.from_numpy(valid).to(self.device), -torch.inf)
                values, offsets = similarities.max(dim=1)
                values, offsets = values.float().cpu().numpy(), offsets.cpu().numpy()
                changed = values > scores
                centers[changed] = positions.reshape(-1, 2)[offsets[changed]]
                scores[changed] = values[changed]
        centers *= (width / sw, height / sh)
        return scores, centers - PATCH_SIZE / 2

    @torch.inference_mode()
    def retrieve(self, images, patches, read_image, deadline, diagnostics=None):
        descriptors = self.query_features(patches)
        heaps = [[] for _ in patches]
        processed = 0
        for image_index, image in enumerate(images):
            if time.monotonic() >= deadline:
                break
            try:
                pixels = read_image(image)
            except (OSError, ValueError):
                continue
            height, width = pixels.shape[:2]
            if min(height, width) < PATCH_SIZE:
                continue
            scores, origins = self.match_image(pixels, descriptors, deadline)
            if self.spatial and time.monotonic() >= deadline:
                break
            for score, (x, y), heap in zip(scores, origins, heaps):
                if not math.isfinite(score):
                    continue
                x, y = clamp_origin(x, y, width, height)
                entry = (float(score), -image_index, x, y)
                if len(heap) < self.candidates:
                    heapq.heappush(heap, entry)
                else:
                    heapq.heappushpop(heap, entry)
            processed += 1
            if processed % 50 == 0:
                print(f"DINOv2 gallery: {processed}/{len(images)}", flush=True)
        print(f"DINOv2 encoded {processed}/{len(images)} gallery images", flush=True)
        if diagnostics is not None:
            diagnostics["encoded_gallery_images"] = processed
        return [[(-index, x, y) for _, index, x, y in sorted(heap, reverse=True)] for heap in heaps]


class GeometryMatcher:
    def __init__(self, directory, device):
        from transformers import EfficientLoFTRForKeypointMatching, EfficientLoFTRImageProcessor

        self.device = device
        self.processor = EfficientLoFTRImageProcessor.from_pretrained(directory, local_files_only=True)
        self.model = EfficientLoFTRForKeypointMatching.from_pretrained(
            directory, local_files_only=True, use_safetensors=True,
        ).eval().to(device)

    @torch.inference_mode()
    def locate(self, patch, image, x, y):
        height, width = image.shape[:2]
        margin = (MATCH_SIZE - PATCH_SIZE) // 2
        left = max(0, min(x - margin, width - MATCH_SIZE))
        top = max(0, min(y - margin, height - MATCH_SIZE))
        region = image[top:top + MATCH_SIZE, left:left + MATCH_SIZE]
        region_h, region_w = region.shape[:2]
        region = cv.copyMakeBorder(region, 0, MATCH_SIZE - region_h, 0, MATCH_SIZE - region_w,
                                   cv.BORDER_CONSTANT, value=(127, 127, 127))
        canvas = cv.copyMakeBorder(patch, margin, margin, margin, margin,
                                   cv.BORDER_CONSTANT, value=(127, 127, 127))
        pair = [cv.cvtColor(value, cv.COLOR_BGR2RGB) for value in (canvas, region)]
        inputs = self.processor(pair, do_resize=False, return_tensors="pt").to(self.device)
        match = self.processor.post_process_keypoint_matching(
            self.model(**inputs), [[(MATCH_SIZE, MATCH_SIZE)] * 2], threshold=0.25,
        )[0]
        points = match["keypoints0"].cpu().numpy().astype(np.float32) - margin
        targets = match["keypoints1"].cpu().numpy().astype(np.float32)
        confidences = match["matching_scores"].cpu().numpy()
        valid = ((points >= 0).all(axis=1) & (points < PATCH_SIZE).all(axis=1)
                 & (targets >= 0).all(axis=1) & (targets < (region_w, region_h)).all(axis=1))
        return fit_geometry(points[valid], targets[valid] + (left, top), confidences[valid],
                            width, height, minimum=6)


def fit_geometry(points, targets, confidences, width, height, minimum):
    if len(points) < minimum:
        return None
    matrix, mask = cv.estimateAffinePartial2D(points, targets, method=cv.RANSAC,
                                              ransacReprojThreshold=3.0)
    if matrix is None:
        return None
    scale = math.hypot(matrix[0, 0], matrix[1, 0])
    inliers = mask.ravel().astype(bool)
    count = int(inliers.sum())
    spread = np.ptp(points[inliers], axis=0) if count else (0, 0)
    if count < minimum or min(spread) < 24 or count < len(points) * 0.4 or not 0.55 <= scale <= 1.8:
        return None
    offset = (PATCH_SIZE - 1) / 2
    center_x, center_y = matrix @ np.asarray((offset, offset, 1.0))
    if not (0 <= center_x < width and 0 <= center_y < height):
        return None
    x, y = clamp_origin(center_x - offset, center_y - offset, width, height)
    coverage = min(1.0, float(np.prod(spread)) / PATCH_SIZE**2)
    confidence = float(np.median(confidences[inliers]))
    quality = min(1.0, count / 30) * 0.5 + coverage * 0.3 + confidence * 0.2
    return quality, x, y


class SparseMatcher:
    """Rotation-tolerant local backup for low-confidence pixel matches."""

    def __init__(self, patches):
        self.extractor = cv.SIFT_create(nfeatures=600, contrastThreshold=0.02)
        self.matcher = cv.BFMatcher(cv.NORM_L2)
        self.patches = {index: self.features(patch) for index, patch in patches.items()}

    def features(self, gray):
        keypoints, descriptors = self.extractor.detectAndCompute(
            cv.resize(gray, None, fx=2, fy=2, interpolation=cv.INTER_LINEAR), None,
        )
        if descriptors is not None:
            descriptors = np.sqrt(descriptors / np.maximum(descriptors.sum(axis=1, keepdims=True), 1e-8))
        return np.asarray([point.pt for point in keypoints], dtype=np.float32) * 0.5, descriptors

    def locate(self, index, gray, x, y):
        height, width = gray.shape
        side = 384
        margin = (side - PATCH_SIZE) // 2
        left = max(0, min(x - margin, width - side))
        top = max(0, min(y - margin, height - side))
        point_a, query = self.patches[index]
        if query is None or len(query) < 5:
            return None
        point_b, gallery = self.features(gray[top:top + side, left:left + side])
        if gallery is None or len(gallery) < 2:
            return None
        candidates = []
        for first, second in self.matcher.knnMatch(query, gallery, k=2):
            if first.distance < 0.78 * second.distance:
                candidates.append((first.distance / second.distance, first.queryIdx, first.trainIdx))
        used_a, used_b, matches = set(), set(), []
        for ratio, a, b in sorted(candidates):
            # SIFT may describe the same point at several orientations.
            qa, gb = tuple(point_a[a].round()), tuple(point_b[b].round())
            if qa in used_a or gb in used_b:
                continue
            matches.append((a, b, 1 - ratio))
            used_a.add(qa)
            used_b.add(gb)
        if len(matches) < 5:
            return None
        a, b, scores = zip(*matches)
        return fit_geometry(point_a[list(a)], point_b[list(b)] + (left, top), np.asarray(scores),
                            width, height, minimum=5)


def improve_predictions(images, queries, read_image, read_patch, baseline, hints, model_dir,
                        profile, device_name, deadline, diagnostics=None):
    if diagnostics is None:
        diagnostics = {}
    r10 = profile.startswith("r10-")
    sparse_rows = {row["query_id"]: row for row in diagnostics.get("sift_candidates", ())} if r10 else {}
    sparse_fits = {}
    for index, query in enumerate(queries):
        row = sparse_rows.get(query["query_id"])
        if row:
            sparse_fits[index] = {image_id: (x, y, count) for image_id, x, y, count in row["locations"]}
    preserved_sparse = set()
    if r10:
        affine_verified = set(diagnostics.get("sift_affine_verified_ids", ()))
        for index, fits in sparse_fits.items():
            source = baseline[2 * index + 1]["image_id"]
            if source in fits and (fits[source][2] >= 6 or queries[index]["query_id"] in affine_verified):
                preserved_sparse.add(index)
        active = [index for index, (exact, _) in enumerate(hints)
                  if len(exact) != 1 and index not in preserved_sparse]
        profile = profile.removeprefix("r10-")
    else:
        active = [index for index, (exact, _) in enumerate(hints)
                  if not exact and baseline[2 * index + 1]["score"] < PRESERVE_NCC]
    diagnostics.update(active_queries=len(active),
                       model_profile=f"r10-{profile}" if r10 else profile,
                       preserved_sparse_queries=len(preserved_sparse))
    if not active:
        diagnostics["model_status"] = "no_active_queries"
        return baseline
    if time.monotonic() >= deadline:
        diagnostics["model_status"] = "deadline_before_model"
        return baseline
    device = device_for(device_name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but no GPU is available")
    diagnostics.update(model_device=device.type, model_status="completed")
    if device.type == "cpu":
        torch.set_num_threads(min(torch.get_num_threads(), 4))
    started = time.monotonic()
    patches = {index: read_patch(queries[index]) for index in active}
    patches = {index: cv.resize(patch, (PATCH_SIZE, PATCH_SIZE), interpolation=cv.INTER_AREA)
               for index, patch in patches.items()}
    gray_patches = {index: cv.cvtColor(patch, cv.COLOR_BGR2GRAY) for index, patch in patches.items()}
    dino_hits = {}
    if profile in ("dino", "dino-sift", "both"):
        retrieve_until = deadline
        if r10 or profile != "dino":
            now = time.monotonic()
            share = 0.56 if r10 else (0.60 if profile == "both" else 0.80)
            retrieve_until = now + (deadline - now) * share
        retriever = DinoRetriever(
            model_dir / ("dinov2-large" if r10 else "dinov2"), device,
            candidates=32 if r10 else CANDIDATES, half=r10 and device.type == "cuda", spatial=r10,
        )
        hits = retriever.retrieve(images, list(patches.values()), read_image, retrieve_until, diagnostics)
        dino_hits = dict(zip(active, hits))
        diagnostics["dino_candidates"] = [
            {"query_id": queries[index]["query_id"],
             "image_ids": [images[image_index]["image_id"] for image_index, _, _ in candidates]}
            for index, candidates in dino_hits.items()
        ]
        if r10 and diagnostics["encoded_gallery_images"] != len(images):
            diagnostics["model_status"] = "incomplete_gallery"
            dino_hits.clear()
        del retriever
        if device.type == "cuda":
            torch.cuda.empty_cache()

    plans = defaultdict(list)
    fusion = {}
    diagnostics["model_candidates"] = []
    image_indices = {image["image_id"]: index for index, image in enumerate(images)}
    for index in active:
        seeds = dict(hints[index][1])
        seeds.update({image_indices[i]: (x, y) for i, (x, y, _) in sparse_fits.get(index, {}).items()})
        baseline_order = [image_indices[image_id] for image_id in baseline[2 * index]["ranking"]]
        baseline_order = list(dict.fromkeys([*baseline_order, *seeds]))
        baseline_order = [image_index for image_index in baseline_order if image_index in seeds][:CANDIDATES]
        dino = {image_index: (x, y) for image_index, x, y in dino_hits.get(index, ())}
        votes = defaultdict(float)
        for rank, image_index in enumerate(baseline_order):
            votes[image_index] += 0.45 / (3 + rank)
        for rank, image_index in enumerate(dino):
            votes[image_index] += 0.55 / (3 + rank)
        fusion[index] = votes
        order = sorted(votes, key=votes.get, reverse=True)
        if r10 and dino:
            # Keep coverage from both retrievers before geometry can reject candidates.
            protected = [*list(dino)[:12], *baseline_order[:4]]
            order = list(dict.fromkeys([*protected, *order]))[:16]
            order.sort(key=votes.get, reverse=True)
        else:
            order = order[:CANDIDATES]
        diagnostics["model_candidates"].append(
            {"query_id": queries[index]["query_id"],
             "image_ids": [images[image_index]["image_id"] for image_index in order]})
        for image_index in order:
            positions = []
            if image_index in seeds:
                positions.append(seeds[image_index])
            if image_index in dino:
                position = dino[image_index]
                if not positions or max(abs(a - b) for a, b in zip(position, positions[0])) > 32:
                    positions.append(position)
            plans[image_index].append((index, positions))

    matcher = None
    if profile in ("loftr", "both") and plans and time.monotonic() < deadline:
        print("Loading EfficientLoFTR for local geometry", flush=True)
        matcher = GeometryMatcher(model_dir / "efficientloftr", device)
    use_sparse = profile == "dino-sift" or (profile == "both" and not r10)
    sparse = SparseMatcher(gray_patches) if use_sparse and plans else None
    result = defaultdict(list)
    pair_count = 0
    sparse_hits = 0
    learned_hits = 0
    for image_index, pairs in plans.items():
        if time.monotonic() >= deadline:
            break
        try:
            image = read_image(images[image_index])
        except (OSError, ValueError):
            continue
        height, width = image.shape[:2]
        if min(height, width) < PATCH_SIZE:
            continue
        gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
        for index, positions in pairs:
            if time.monotonic() >= deadline:
                break
            positions = [clamp_origin(x, y, width, height) for x, y in positions]
            # At most one learned match per candidate image, with the better pixel peak as its seed.
            margin = 0 if profile == "loftr" else 64
            ncc, x, y = max(precise_match(gray, gray_patches[index], x, y, margin=margin)
                            for x, y in positions)
            learned = sparse.locate(index, gray, x, y) if sparse else None
            sparse_hits += int(learned is not None)
            if matcher and learned is None and time.monotonic() < deadline:
                patch = patches[index]
                sift_row = sparse_rows.get(queries[index]["query_id"], {})
                if images[image_index]["image_id"] in sift_row.get("mirrored_ids", ()):
                    patch = cv.flip(patch, 1)
                pair_count += 1
                try:
                    learned = matcher.locate(patch, image, x, y)
                except (RuntimeError, NotImplementedError) as error:
                    print(f"EfficientLoFTR stopped: {error}", flush=True)
                    diagnostics["model_error"] = str(error)
                    matcher = None
                learned_hits += int(learned is not None)
                if pair_count % 250 == 0:
                    print(f"EfficientLoFTR: {pair_count} pairs, {learned_hits} accepted, "
                          f"{time.monotonic() - started:.1f}s in model pass", flush=True)
            has_geometry = learned is not None
            confidence = 0.0
            if learned:
                confidence, x, y = learned
                # A near-exact pixel match can sharpen the estimated geometry.
                local_ncc, px, py = precise_match(gray, gray_patches[index], x, y, margin=20)
                if local_ncc >= 0.88:
                    x, y = px, py
                score = 0.5 + 0.5 * confidence
            else:
                score = max(0.0, float(ncc))
            rank = fusion[index][image_index] + 0.15 * max(0.0, float(ncc))
            if r10:
                match_rank = rank + 0.18 * max(0.0, float(ncc)) + 0.55 * confidence
            else:
                match_rank = score if has_geometry else rank
            result[index].append((has_geometry, match_rank,
                                  rank, image_index, score, x, y))

    predictions = list(baseline)
    updates = 0
    for index, rows in result.items():
        if len(rows) < min(5, len(fusion[index])):
            continue
        if not any(row[0] for row in rows) and not dino_hits.get(index):
            continue
        if r10:
            rows.sort(key=lambda row: (row[1], row[2], -row[3]), reverse=True)
        else:
            rows.sort(reverse=True)
        best_geometry, _, _, best, score, x, y = rows[0]
        ranking = [images[row[3]]["image_id"] for row in rows]
        previous = baseline[2 * index + 1]["image_id"]
        if previous in sparse_fits.get(index, {}) and sparse_fits[index][previous][2] >= 5 and not best_geometry:
            ranking.insert(0, previous)
            ranking = list(dict.fromkeys([*ranking, *baseline[2 * index]["ranking"]]))[:5]
            predictions[2 * index] = {**baseline[2 * index], "ranking": ranking}
            continue
        ranking = list(dict.fromkeys([*ranking, *baseline[2 * index]["ranking"]]))[:5]
        predictions[2 * index] = {**baseline[2 * index], "ranking": ranking}
        predictions[2 * index + 1] = {
            **baseline[2 * index + 1], "image_id": images[best]["image_id"],
            "score": score, "bbox": [x, y, PATCH_SIZE, PATCH_SIZE],
        }
        updates += 1
    print(f"Model pass {profile}: {updates}/{len(active)} queries updated, "
          f"{sparse_hits} SIFT matches, {learned_hits}/{pair_count} EfficientLoFTR matches, "
          f"{time.monotonic() - started:.1f}s", flush=True)
    planned = sum(map(len, plans.values()))
    scored = sum(map(len, result.values()))
    if diagnostics["model_status"] == "completed" and (scored < planned or not scored):
        diagnostics["model_status"] = "partial_plan" if scored else "no_candidates_scored"
    diagnostics.update(updated_queries=updates, sift_matches=sparse_hits,
                       loftr_matches=learned_hits, geometry_pairs=pair_count,
                       candidate_pairs_planned=planned, candidate_pairs_scored=scored,
                       queries_without_model_candidates=sum(
                           not row["image_ids"] for row in diagnostics["model_candidates"]),
                       model_seconds=time.monotonic() - started)
    return predictions
