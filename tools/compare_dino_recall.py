"""Measure frozen local DINOv2 retrieval and its overlap with r6 candidate lists."""

import argparse
import json
import time
from pathlib import Path
from zipfile import ZipFile

import cv2 as cv

from run import decode_image, load_images, load_queries
from visual_retrieval import DinoRetriever, device_for


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def candidate_recall(queries, candidates, truth, diagnostics):
    base = {row["query_id"]: set(row["image_ids"][:8])
            for row in diagnostics["baseline_candidates"]}
    sift = {row["query_id"]: set(row["image_ids"][:8])
            for row in diagnostics["sift_candidates"]}
    result = dict(queries=len(queries), dino_recall8=0, dino_recall16=0, r6_union_recall=0,
                  r6_plus_dino_recall=0, dino_exclusive=0)
    for query, hits in zip(queries, candidates):
        qid = query["query_id"]
        true = truth[qid]
        present = true in base.get(qid, set()) or true in sift.get(qid, set())
        dino8 = true in hits[:8]
        dino16 = true in hits[:16]
        result["dino_recall8"] += dino8
        result["dino_recall16"] += dino16
        result["r6_union_recall"] += present
        result["r6_plus_dino_recall"] += present or dino16
        result["dino_exclusive"] += dino16 and not present
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", nargs=2, action="append", required=True,
                        metavar=("INPUT_DIR", "R6_DIAGNOSTICS"))
    for argument in ("zip", "model", "output"):
        parser.add_argument(f"--{argument}", type=Path, required=True)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    parser.add_argument("--max-side", type=int, default=1008)
    parser.add_argument("--seconds", type=float, default=1200)
    parser.add_argument("--half", action="store_true")
    args = parser.parse_args()
    if args.max_side <= 0 or args.seconds <= 0:
        parser.error("--max-side and --seconds must be positive")
    cv.setNumThreads(1)
    with ZipFile(args.zip) as archive:
        label, = (name for name in archive.namelist() if name.endswith("/val/patch_gt.json"))
        annotations = json.loads(archive.read(label))
    gallery, cohorts, patches = None, [], []
    for directory, diagnostics in args.cohort:
        root = Path(directory).resolve()
        info = load(root / "info.json")
        if gallery is None:
            gallery = info
            images = load_images(root, gallery)
        if info != gallery:
            raise ValueError("Cohorts must have the same ordered gallery")
        queries = load_queries(root, load(root / "queries.json"))
        cohorts.append((root.name, queries, load(Path(diagnostics))))
        patches.extend(decode_image(q["path"].read_bytes()) for q in queries)

    model_started = time.monotonic()
    device = device_for(args.device)
    if args.half and device.type == "cpu":
        parser.error("--half requires CUDA or MPS")
    retriever = DinoRetriever(args.model, device, max_side=args.max_side, candidates=16, half=args.half)
    model_seconds = time.monotonic() - model_started
    scan_started = time.monotonic()
    trace = {}
    raw = retriever.retrieve(images, patches, lambda row: decode_image(row["path"].read_bytes()),
                             scan_started + args.seconds, diagnostics=trace)
    trace.update(gallery_images=len(images), model_load_seconds=model_seconds,
                 scan_seconds=time.monotonic() - scan_started, max_side=args.max_side,
                 model=args.model.name, device=device.type, half=args.half)
    image_ids = {row["file_name"]: row["image_id"] for row in images}
    position = 0
    trace["cohorts"] = {}
    for name, queries, diagnostics in cohorts:
        truth = {q["query_id"]: image_ids[annotations[Path(q["image_patch"]).name]["image"]]
                 for q in queries}
        end = position + len(queries)
        candidates = [[images[index]["image_id"] for index, _, _ in row] for row in raw[position:end]]
        trace["cohorts"][name] = candidate_recall(queries, candidates, truth, diagnostics)
        position = end
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(trace, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(trace, indent=2))


if __name__ == "__main__":
    main()
