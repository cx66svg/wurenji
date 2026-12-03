"""Replay r6's fixed final-five candidates and test offline SIFT-LightGlue reranking."""

import argparse
import hashlib
import importlib.util
import json
import re
import time
from collections import defaultdict
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from run import PATCH_SIZE, decode_image, load_images, load_queries, write_predictions
from visual_retrieval import device_for, fit_geometry


SOURCE_SHA256 = "dcb75b9cad1985c5e7a537c512d4318d47fbcc99df75b39a513de60e027c039f"
WEIGHTS_SHA256 = "5b52b8d9982d43532dc042606b346bb9594c9f5a4bd6f64362c63866287b4ac0"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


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


def plan_pairs(queries, grouped, diagnostics):
    baseline = {row["query_id"]: row for row in diagnostics["baseline_candidates"]}
    sparse = {row["query_id"]: row for row in diagnostics.get("sift_candidates", ())}
    by_image = defaultdict(list)
    eligible = 0
    for query in queries:
        qid = query["query_id"]
        base = baseline[qid]
        if base["exact"] or grouped[qid]["grounding"]["score"] >= 0.93:
            continue
        fits = sparse.get(qid, {}).get("locations", [])
        if fits and fits[0][3] >= 5:
            continue
        eligible += 1
        seeds = {image_id: (x, y) for image_id, x, y in base["locations"]}
        seeds.update({image_id: (x, y) for image_id, x, y, _ in fits})
        for image_id in grouped[qid]["retrieval"]["ranking"]:
            if image_id in seeds:
                by_image[image_id].append((query, seeds[image_id]))
    return by_image, eligible


def crop_region(gray, seed, side=384):
    height, width = gray.shape
    margin = (side - PATCH_SIZE) // 2
    left = max(0, min(seed[0] - margin, width - side))
    top = max(0, min(seed[1] - margin, height - side))
    return gray[top:top + side, left:left + side], (left, top)


@torch.inference_mode()
def replay(images, queries, baseline, diagnostics, matcher, device):
    grouped = defaultdict(dict)
    for row in baseline:
        grouped[row["query_id"]][row["type"]] = row.copy()
    plans, eligible = plan_pairs(queries, grouped, diagnostics)
    query_detector = cv.SIFT_create(nfeatures=128, contrastThreshold=0.012)
    gallery_detector = cv.SIFT_create(nfeatures=384, contrastThreshold=0.02)
    fits, patches = defaultdict(list), {}
    attempts = 0
    started = time.monotonic()
    for image_id, pairs in plans.items():
        color = decode_image(images[image_id]["path"].read_bytes())
        gray = cv.cvtColor(color, cv.COLOR_BGR2GRAY)
        height, width = gray.shape
        for query, seed in pairs:
            qid = query["query_id"]
            if qid not in patches:
                patch = cv.cvtColor(decode_image(query["path"].read_bytes()), cv.COLOR_BGR2GRAY)
                if patch.shape != (PATCH_SIZE, PATCH_SIZE):
                    patch = cv.resize(patch, (PATCH_SIZE, PATCH_SIZE), interpolation=cv.INTER_AREA)
                patches[qid] = sift_features(patch, query_detector, device)
            patch = patches[qid]
            if patch is None:
                continue
            region, origin = crop_region(gray, seed)
            gallery = sift_features(region, gallery_detector, device)
            if gallery is None:
                continue
            attempts += 1
            output = matcher({"image0": patch[0], "image1": gallery[0]})
            matches = output["matches"][0].cpu().numpy()
            if len(matches) < 5:
                continue
            points = patch[1][matches[:, 0]]
            targets = gallery[1][matches[:, 1]] + origin
            scores = output["scores"][0].float().cpu().numpy()
            _, unique = np.unique(points.round(), axis=0, return_index=True)
            geometry = fit_geometry(points[unique], targets[unique], scores[unique], width, height, minimum=5)
            if geometry is not None:
                confidence, x, y = geometry
                fits[qid].append((confidence, image_id, x, y))
        if len(fits) and attempts % 30 < len(pairs):
            print(f"LightGlue pairs evaluated: {attempts}", flush=True)
    for qid, candidates in fits.items():
        result = grouped[qid]
        score, image_id, x, y = max(candidates, key=lambda value: value[0])
        ranking = result["retrieval"]["ranking"]
        result["retrieval"]["ranking"] = [image_id, *(value for value in ranking if value != image_id)]
        result["grounding"].update(image_id=image_id, bbox=[x, y, PATCH_SIZE, PATCH_SIZE], score=score)
    output = [grouped[row["query_id"]][row["type"]] for row in baseline]
    stats = {"eligible_queries": eligible, "planned_pairs": sum(map(len, plans.values())),
             "model_pairs": attempts, "accepted_queries": len(fits),
             "accepted_pairs": sum(map(len, fits.values())), "seconds": time.monotonic() - started}
    return output, stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("input", "baseline", "diagnostics", "source", "weights", "output"):
        parser.add_argument(f"--{argument}", type=Path, required=True)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    args = parser.parse_args()
    root = args.input.resolve()
    images = {row["image_id"]: row for row in load_images(root, read_json(root / "info.json"))}
    queries = load_queries(root, read_json(root / "queries.json"))
    cv.setNumThreads(2)
    cv.setRNGSeed(20261203)
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    device = device_for(args.device)
    matcher = load_matcher(args.source, args.weights, device)
    predictions, stats = replay(images, queries, read_json(args.baseline), read_json(args.diagnostics),
                                matcher, device)
    write_predictions(args.output, predictions)
    args.output.with_suffix(".stats.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(stats), flush=True)


if __name__ == "__main__":
    main()
