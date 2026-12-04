"""Replay r6's fixed final-five candidates and test offline SIFT-LightGlue reranking."""

import argparse
import json
from pathlib import Path

from lightglue_rerank import rerank
from run import load_images, load_queries, write_predictions


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("input", "baseline", "diagnostics", "source", "weights", "output"):
        parser.add_argument(f"--{argument}", type=Path, required=True)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    parser.add_argument("--candidate-limit", type=int, choices=range(5, 13), default=5)
    args = parser.parse_args()
    root = args.input.resolve()
    images = load_images(root, read_json(root / "info.json"))
    queries = load_queries(root, read_json(root / "queries.json"))
    predictions, stats = rerank(
        images, queries, read_json(args.baseline), read_json(args.diagnostics),
        args.source, args.weights, args.device,
        candidate_limit=args.candidate_limit,
    )
    write_predictions(args.output, predictions)
    args.output.with_suffix(".stats.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(stats), flush=True)


if __name__ == "__main__":
    main()
