"""Offline LightGlue verification of the final retrieval candidates."""

import hashlib
import importlib.util
import re
import time
from collections import Counter, defaultdict

import cv2 as cv
import numpy as np
import torch

from run import PATCH_SIZE, decode_image
from visual_retrieval import device_for, fit_geometry


SOURCE_SHA256 = "dcb75b9cad1985c5e7a537c512d4318d47fbcc99df75b39a513de60e027c039f"
WEIGHTS_SHA256 = "5b52b8d9982d43532dc042606b346bb9594c9f5a4bd6f64362c63866287b4ac0"


def load_matcher(source, weights, device):
    for path, expected in ((source, SOURCE_SHA256), (weights, WEIGHTS_SHA256)):
        with path.open("rb") as file:
            if hashlib.file_digest(file, "sha256").hexdigest() != expected:
                raise ValueError(f"Unexpected LightGlue SHA-256 for {path}")
    spec = importlib.util.spec_from_file_location("pinned_lightglue", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    matcher = module.LightGlue(features=None, input_dim=128, add_scale_ori=True,
                               depth_confidence=-1, width_confidence=-1)
    checkpoint = torch.load(weights, map_location="cpu", weights_only=True)
    state = {}
    for key, tensor in checkpoint.items():
        key = re.sub(r"^(self_attn|cross_attn)\.(\d+)\.", r"transformers.\2.\1.", key)
        state[key] = tensor
    missing, unknown = matcher.load_state_dict(state, strict=False)
    if set(missing) - {"confidence_thresholds"} or unknown:
        raise ValueError(f"Unexpected LightGlue state keys: {missing=}, {unknown=}")
    return matcher.eval().to(device)


def sift_features(gray, detector, device):
    enlarged = cv.resize(gray, None, fx=1.5, fy=1.5, interpolation=cv.INTER_LINEAR)
    points, descriptors = detector.detectAndCompute(enlarged, None)
    if descriptors is None or len(points) < 5:
        return None
    position = np.array([p.pt for p in points], dtype=np.float32)
    features = {
        "keypoints": position,
        "scales": np.array([p.size for p in points], dtype=np.float32),
        "oris": np.deg2rad(np.array([p.angle for p in points], dtype=np.float32)),
        "descriptors": np.sqrt(np.maximum(descriptors / descriptors.sum(axis=1, keepdims=True), 1e-6)),
        "image_size": np.asarray(enlarged.shape[::-1], dtype=np.float32),
    }
    features["descriptors"] /= np.linalg.norm(features["descriptors"], axis=1, keepdims=True)
    tensors = {key: torch.from_numpy(value).unsqueeze(0).to(device) for key, value in features.items()}
    return tensors, (position + 0.5) / 1.5 - 0.5


def plan_pairs(queries, grouped, diagnostics, candidate_limit):
    baseline = {row["query_id"]: row for row in diagnostics["baseline_candidates"]}
    sparse = {row["query_id"]: row for row in diagnostics.get("sift_candidates", ())}
    unreadable = set(diagnostics.get("unreadable_queries", ()))
    by_image = defaultdict(list)
    eligible = 0
    for query in queries:
        qid = query["query_id"]
        base = baseline.get(qid)
        # An anchor hit (base["exact"] non-empty) already pins a precise location,
        # so skip LightGlue. An anchor miss means the patch was re-encoded and the
        # coarse NCC score is untrustworthy, so force geometric verification no
        # matter how high the coarse score is.
        anchor_pinned = bool(base and base["exact"])
        if qid in unreadable or base is None or anchor_pinned:
            continue
        sparse_row = sparse.get(qid, {})
        fits = sparse_row.get("locations", [])
        if fits and fits[0][3] >= 5:
            continue
        eligible += 1
        seeds = {image_id: (x, y) for image_id, x, y in base["locations"]}
        seeds.update({image_id: (x, y) for image_id, x, y, _ in fits})
        # exp13-B 提案：只作为**额外**来源追加在原候选之后，不挤掉 R9 自己的候选。
        # 它们的种子来自 B 的密集扫描、不在 R9 的 ranking 里，所以下面 in_ranking 为假，
        # fit_geometry 会用更严的 minimum 内点门槛复核。
        patch_seeds = [(image_id, int(x), int(y)) for image_id, x, y in base.get("patch_seeds", ())]
        patch_ids = [image_id for image_id, _, _ in patch_seeds if image_id not in seeds]
        ranking = grouped[qid]["retrieval"]["ranking"]
        sparse_ids = [image_id for image_id, _, _, _ in fits]
        mirrored_ids = set(sparse_row.get("mirrored_ids", ()))
        candidates = list(dict.fromkeys([*ranking, *sparse_ids, *seeds]))[:candidate_limit]
        candidates += [image_id for image_id in patch_ids if image_id not in candidates]
        seeds.update({image_id: (x, y) for image_id, x, y in patch_seeds if image_id not in seeds})
        for image_id in candidates:
            if image_id in seeds:
                by_image[image_id].append((query, seeds[image_id], image_id in ranking,
                                           image_id in mirrored_ids, image_id in patch_ids))
    return by_image, eligible


def crop_region(gray, seed, side=384):
    height, width = gray.shape
    margin = (side - PATCH_SIZE) // 2
    left = max(0, min(seed[0] - margin, width - side))
    top = max(0, min(seed[1] - margin, height - side))
    return gray[top:top + side, left:left + side], (left, top)


@torch.inference_mode()
def rerank(images, queries, baseline, diagnostics, source, weights, device_name,
           deadline=float("inf"), candidate_limit=5, read_gallery=None):
    started = time.monotonic()
    grouped = defaultdict(dict)
    for row in baseline:
        grouped[row["query_id"]][row["type"]] = row.copy()
    plans, eligible = plan_pairs(queries, grouped, diagnostics, candidate_limit)
    pending = Counter(query["query_id"] for pairs in plans.values() for query, _, _, _, _ in pairs)
    planned = sum(pending.values())
    planned_patch = sum(1 for pairs in plans.values() for _, _, _, _, from_patch in pairs if from_patch)
    stats = {"eligible_queries": eligible, "planned_pairs": planned, "model_pairs": 0,
             "accepted_queries": 0, "accepted_pairs": 0, "attempted_candidates": 0,
             "patch_pairs": planned_patch, "patch_model_pairs": 0,
             "patch_accepted_pairs": 0, "patch_accepted_queries": 0, "patch_rewrites": []}
    if not planned or time.monotonic() >= deadline:
        return baseline, {**stats, "seconds": time.monotonic() - started}
    print(f"LightGlue planning {planned} pairs for {eligible} eligible queries"
          f"{f', {planned_patch} of them from exp13-B seeds' if planned_patch else ''}",
          flush=True)
    cv.setNumThreads(2)
    cv.setRNGSeed(20261203)
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    device = device_for(device_name)
    matcher = load_matcher(source, weights, device)
    images = {row["image_id"]: row for row in images}
    query_detector = cv.SIFT_create(nfeatures=128, contrastThreshold=0.012)
    gallery_detector = cv.SIFT_create(nfeatures=384, contrastThreshold=0.02)
    fits, patches = defaultdict(list), {}
    for image_id, pairs in plans.items():
        if time.monotonic() >= deadline:
            break
        try:
            row = images[image_id]
            color = read_gallery(row) if read_gallery else decode_image(row["path"].read_bytes())
        except (OSError, ValueError, cv.error):
            continue
        gray = cv.cvtColor(color, cv.COLOR_BGR2GRAY)
        height, width = gray.shape
        for query, seed, in_ranking, mirrored, from_patch in pairs:
            if time.monotonic() >= deadline:
                break
            qid = query["query_id"]
            pending[qid] -= 1
            stats["attempted_candidates"] += 1
            patch_key = (qid, mirrored)
            if patch_key not in patches:
                try:
                    patch = cv.cvtColor(decode_image(query["path"].read_bytes()), cv.COLOR_BGR2GRAY)
                except (OSError, ValueError, cv.error):
                    patches[patch_key] = None
                    continue
                if patch.shape != (PATCH_SIZE, PATCH_SIZE):
                    patch = cv.resize(patch, (PATCH_SIZE, PATCH_SIZE), interpolation=cv.INTER_AREA)
                if mirrored:
                    patch = cv.flip(patch, 1)
                patches[patch_key] = sift_features(patch, query_detector, device)
            patch = patches[patch_key]
            if patch is None:
                continue
            region, origin = crop_region(gray, seed)
            gallery = sift_features(region, gallery_detector, device)
            if gallery is None:
                continue
            stats["model_pairs"] += 1
            if from_patch:
                stats["patch_model_pairs"] += 1
            if stats["model_pairs"] % 100 == 0:
                print(f"LightGlue pairs evaluated: {stats['model_pairs']}", flush=True)
            output = matcher({"image0": patch[0], "image1": gallery[0]})
            matches = output["matches"][0].cpu().numpy()
            if len(matches) < 5:
                continue
            points = patch[1][matches[:, 0]]
            targets = gallery[1][matches[:, 1]] + origin
            scores = output["scores"][0].float().cpu().numpy()
            _, unique = np.unique(points.round(), axis=0, return_index=True)
            geometry = fit_geometry(points[unique], targets[unique], scores[unique], width, height,
                                    minimum=5 if in_ranking else 6)
            if geometry is not None:
                confidence, x, y = geometry
                fits[qid].append((confidence, image_id, x, y, from_patch))
    for qid, candidates in fits.items():
        if pending[qid]:
            continue
        result = grouped[qid]
        score, image_id, x, y, from_patch = max(candidates, key=lambda value: value[0])
        previous = result["grounding"]["image_id"]
        ranking = result["retrieval"]["ranking"]
        result["retrieval"]["ranking"] = [image_id, *(value for value in ranking if value != image_id)][:5]
        result["grounding"].update(image_id=image_id, bbox=[x, y, PATCH_SIZE, PATCH_SIZE], score=score)
        stats["accepted_queries"] += 1
        stats["accepted_pairs"] += len(candidates)
        stats["patch_accepted_pairs"] += sum(1 for value in candidates if value[4])
        if from_patch:
            stats["patch_accepted_queries"] += 1
            stats["patch_rewrites"].append({"query_id": qid, "from": previous, "to": image_id,
                                            "confidence": round(score, 4)})
            print(f"LightGlue B-seed accept: query {qid} {previous} -> {image_id} "
                  f"confidence {score:.4f}", flush=True)
    output = [grouped[row["query_id"]][row["type"]] for row in baseline]
    return output, {**stats, "seconds": time.monotonic() - started}
