"""Test supplemental descriptor candidates on low-confidence R9 answers."""

import argparse
import json
from pathlib import Path
import time

from lightglue_rerank import rerank
from run import load_images, load_queries, write_predictions
from tools.prepare_retrieval_stress import read


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("input", "candidates", "r9-pred", "r9-diagnostics", "lightglue", "output"):
        parser.add_argument(f"--{field}", type=Path, required=True)
    parser.add_argument("--quota", type=int, choices=(2, 3), default=2)
    args = parser.parse_args()
    root = args.input.resolve()
    images = load_images(root, read(root / "info.json"))
    queries = load_queries(root, read(root / "queries.json"))
    ranked = {row["query_id"]: row["candidates"] for row in read(args.candidates)}
    r9 = read(args.r9_pred)
    predictions = {(row["query_id"], row["type"]): row for row in r9}
    diag = read(args.r9_diagnostics)
    baseline = {row["query_id"]: row for row in diag["baseline_candidates"]}
    sparse = {row["query_id"]: row for row in diag["sift_candidates"]}

    protected = set(diag.get("unreadable_queries", ()))
    candidates = {}
    for query in queries:
        qid = query["query_id"]
        prior = baseline[qid]
        sift = sparse.get(qid, {})
        fits = sift.get("locations", ())
        if (qid in protected or prior["exact"] or predictions[qid, "grounding"]["score"] >= 0.93
                or (fits and fits[0][3] >= 5)):
            continue
        seen = set(predictions[qid, "retrieval"]["ranking"])
        seen.update(prior["image_ids"][:8], sift.get("image_ids", ())[:8])
        fresh = [[iid, x, y, 1] for iid, x, y, _ in ranked[qid] if iid not in seen][:args.quota]
        if fresh:
            candidates[qid] = fresh

    active = [query for query in queries if query["query_id"] in candidates]
    active_rows = [row for row in r9 if row["query_id"] in candidates]
    accepted = {}
    all_stats = []
    deadline = time.monotonic() + 180
    for mirrored in (False, True):
        supplemental = {
            "baseline_candidates": [{"query_id": qid, "exact": [], "locations": []}
                                    for qid in candidates],
            "sift_candidates": [
                {"query_id": qid, "locations": locations,
                 "mirrored_ids": [iid for iid, _, _, _ in locations] if mirrored else []}
                for qid, locations in candidates.items()
            ],
        }
        result, stats = rerank(images, active, active_rows, supplemental,
                               args.lightglue / "lightglue.py",
                               args.lightglue / "sift_lightglue.pth", "cpu", deadline,
                               candidate_limit=5 + args.quota)
        all_stats.append({"mirrored": mirrored, **stats})
        by_key = {(row["query_id"], row["type"]): row for row in result}
        for qid in candidates:
            key = qid, "grounding"
            choice = by_key[key]
            if (choice["image_id"] != predictions[key]["image_id"]
                    and choice["score"] > accepted.get(key, predictions[key])["score"]):
                accepted[key] = choice
                accepted[qid, "retrieval"] = by_key[qid, "retrieval"]

    write_predictions(args.output, [accepted.get((row["query_id"], row["type"]), row) for row in r9])
    stats = {"quota": args.quota, "active_queries": len(active),
             "changed_queries": len(accepted) // 2, "passes": all_stats}
    args.output.with_suffix(".stats.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(json.dumps(stats), flush=True)


if __name__ == "__main__":
    main()
