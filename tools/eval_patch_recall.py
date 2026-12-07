"""Compare learned and untrained descriptors on a frozen full-gallery fixture."""

import argparse
from collections import Counter
import json
import time
from pathlib import Path
from zipfile import ZipFile

import cv2 as cv
import numpy as np
import torch

from patch_descriptor import FEATURE_STRIDE, PatchDescriptor, VIEW_SIZE, WINDOW, pixels_from_bgr
from run import PATCH_SIZE, decode_image, load_images, load_queries
from tools.prepare_retrieval_stress import read
from tools.train_patch_descriptor import annotations
from validate import metrics


SCALES = (0.25, 0.355, 0.50, 0.71)
TILE = 448
CONTEXT = 40


def tiles(image):
    height, width = image.shape[:2]
    for top in range(0, height, TILE):
        for left in range(0, width, TILE):
            x, y = max(0, left - CONTEXT), max(0, top - CONTEXT)
            yield image[y:top + TILE + CONTEXT, x:left + TILE + CONTEXT], x, y


def query_vectors(model, queries, device):
    patches = [cv.resize(decode_image(row["path"].read_bytes()), (VIEW_SIZE, VIEW_SIZE),
                         interpolation=cv.INTER_AREA) for row in queries]
    flipped = [cv.flip(patch, 1) for patch in patches]
    return model(pixels_from_bgr(np.stack(patches + flipped), device))


def scan_image(model, image, queries, device):
    height, width = image.shape[:2]
    best = np.full(len(queries), -np.inf, dtype=np.float32)
    xy = np.zeros((len(queries), 2), dtype=np.int32)
    center = WINDOW * FEATURE_STRIDE / 2
    for scale in SCALES:
        resized = cv.resize(image, None, fx=scale, fy=scale, interpolation=cv.INTER_AREA)
        fy, fx = resized.shape[0] / height, resized.shape[1] / width
        for tile, x, y in tiles(resized):
            if min(tile.shape[:2]) < WINDOW * FEATURE_STRIDE:
                continue
            grid = model.dense(pixels_from_bgr(np.ascontiguousarray(tile[None]), device))[0]
            cols = grid.shape[-1]
            scores, positions = (queries @ grid.flatten(1)).max(dim=1)
            scores = scores.cpu().numpy()
            improve = scores > best
            positions = positions.cpu().numpy()[improve]
            best[improve] = scores[improve]
            xy[improve, 0] = np.rint((x + center + FEATURE_STRIDE * (positions % cols)) / fx
                                     - PATCH_SIZE / 2).clip(0, width - PATCH_SIZE)
            xy[improve, 1] = np.rint((y + center + FEATURE_STRIDE * (positions // cols)) / fy
                                     - PATCH_SIZE / 2).clip(0, height - PATCH_SIZE)
    count = len(queries) // 2
    orientation = np.arange(count) + count * (best[count:] > best[:count])
    return best[orientation], xy[orientation]


@torch.inference_mode()
def retrieve(checkpoint, images, queries, device, seconds):
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = PatchDescriptor().to(device).eval()
    model.load_state_dict(state["state_dict"])
    vectors = query_vectors(model, queries, device)
    by_query = [[] for _ in queries]
    start = time.monotonic()
    for index, row in enumerate(images, 1):
        if time.monotonic() - start >= seconds:
            raise TimeoutError(f"{checkpoint}: scanned {index - 1}/{len(images)} gallery images")
        image = decode_image(row["path"].read_bytes())
        scores, offsets = scan_image(model, image, vectors, device)
        for hits, score, (x, y) in zip(by_query, scores, offsets):
            hits.append((row["image_id"], int(x), int(y), float(score)))
        if index % 10 == 0 or index == len(images):
            elapsed = time.monotonic() - start
            print(f"{checkpoint.name}: {index}/{len(images)} gallery images in {elapsed:.1f}s",
                  flush=True)
    ranked = [sorted(hits, key=lambda hit: -hit[3])[:16] for hits in by_query]
    return ranked, {"epoch": state["epoch"], "scan_seconds": round(time.monotonic() - start, 2)}


def assess(queries, candidates, labels, reference_ids):
    counts = dict(r1=0, r5=0, r8=0, r16=0, seed64_at8=0, seed64_at16=0,
                  reference_union=0, new_sources_at16=0, new_seed64_at8=0,
                  new_seed64_at16=0)
    trace = []
    for query, hits in zip(queries, candidates):
        qid = query["query_id"]
        truth = labels[qid]
        true_id = truth["image_id"]
        match = next(((rank, row) for rank, row in enumerate(hits, 1) if row[0] == true_id), None)
        prior = true_id in reference_ids.get(qid, ())
        counts["reference_union"] += prior
        if match:
            rank, (_, x, y, _) = match
            for cutoff in (1, 5, 8, 16):
                counts[f"r{cutoff}"] += rank <= cutoff
            bx, by = truth["bbox"][:2]
            usable = max(abs(x - bx), abs(y - by)) <= 64
            counts["seed64_at8"] += usable and rank <= 8
            counts["seed64_at16"] += usable
            counts["new_sources_at16"] += not prior
            counts["new_seed64_at8"] += usable and rank <= 8 and not prior
            counts["new_seed64_at16"] += usable and not prior
        trace.append({"query_id": qid, "candidates": hits})
    return counts, trace


def r9_reference(root, cohort, labels):
    if not root:
        return {}, None
    trace = read(root / f"{cohort}-diag.json")
    predictions = read(root / f"{cohort}.json")
    reference = {qid: set() for qid in labels}
    for group in ("baseline_candidates", "sift_candidates"):
        for row in trace[group]:
            reference[row["query_id"]].update(row.get("exact", ()), row["image_ids"][:8])
    for row in predictions:
        if row["type"] == "retrieval":
            reference[row["query_id"]].update(row["ranking"])
    return reference, metrics(predictions, labels)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixtures", type=Path, required=True)
    parser.add_argument("--zip", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, action="append", required=True)
    parser.add_argument("--r9-dir", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default="mps")
    parser.add_argument("--seconds", type=float, default=600)
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(2)
    with ZipFile(args.zip) as archive:
        annotations_by_patch = annotations(archive, "val")
    names = ("standard", "wide")
    fixtures = args.fixtures.resolve()
    gallery = read(fixtures / names[0] / "info.json")
    images = load_images(fixtures / names[0], gallery)
    ids = {row["file_name"]: row["image_id"] for row in images}
    cohorts = {}
    all_queries = []
    for name in names:
        root = fixtures / name
        if read(root / "info.json") != gallery:
            raise ValueError("Cohorts must share the ordered gallery")
        queries = load_queries(root, read(root / "queries.json"))
        answers = [annotations_by_patch[Path(query["image_patch"]).name] for query in queries]
        labels = {query["query_id"]: {"image_id": ids[answer["image"]], "bbox": answer["bbox"]}
                  for query, answer in zip(queries, answers)}
        reference, baseline = r9_reference(args.r9_dir, name, labels)
        start = len(all_queries)
        all_queries.extend(queries)
        cohorts[name] = (queries, labels, reference, baseline, slice(start, len(all_queries)))

    report = {"gallery_images": len(images), "scales": SCALES, "device": args.device,
              "cohorts": {name: {"r9": value[3], "checkpoints": []}
                          for name, value in cohorts.items()}}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    stems = Counter(checkpoint.stem for checkpoint in args.checkpoint)
    for index, checkpoint in enumerate(args.checkpoint, start=1):
        trace_label = checkpoint.stem
        if stems[trace_label] > 1:
            trace_label = f"{index}-{trace_label}"
        candidates, performance = retrieve(checkpoint, images, all_queries,
                                           torch.device(args.device), args.seconds)
        for name, (queries, labels, reference, _, subset) in cohorts.items():
            counts, trace = assess(queries, candidates[subset], labels, reference)
            trace_path = args.output.with_name(f"{args.output.stem}-{name}-{trace_label}.json")
            outcome = {"checkpoint": checkpoint.name, "queries": len(queries), **performance,
                       "hits": counts, "trace": trace_path.name}
            report["cohorts"][name]["checkpoints"].append(outcome)
            print(json.dumps({"cohort": name, **outcome}), flush=True)
            trace_path.write_text(json.dumps(trace, allow_nan=False) + "\n")
        args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
