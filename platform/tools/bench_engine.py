"""Benchmark the untouched run.py on the legal demo gallery.

Builds a job-shaped input directory (images are hard links, so no copy),
runs the fixed CLI command, and records wall/CPU/memory plus the real output
compared with the known answer from the val labels.

Usage:
    python platform/tools/bench_engine.py --data-root <dir> [--queries 1,2,3]
"""

import argparse
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

try:
    import psutil
except ImportError:  # CPU/RSS numbers become unavailable, run still works
    psutil = None

REPO = Path(__file__).resolve().parents[2]
RUN_PY = REPO / "run.py"

# Fixed platform parameters: identical for CLI verification and the web worker.
ENGINE_PARAMS = {
    "shortlist": 12,
    "anchor_max_count": 64,
    "miss_shortlist": 8,
    "full_match_fallback": 0,
    "fast_top5": 1,
    "wide_search": 1,
    "budget_seconds": 600,
}


def build_input(data_root, gallery_id, query_set_id, query_ids, target):
    gallery_dir = data_root / "gallery" / gallery_id
    manifest = json.loads((gallery_dir / "manifest.json").read_text(encoding="utf-8"))
    query_dir = data_root / "queries" / query_set_id
    query_manifest = json.loads((query_dir / "queries.json").read_text(encoding="utf-8"))
    by_id = {row["query_id"]: row for row in query_manifest["queries"]}

    images_dir = target / "images"
    patches_dir = target / "patches"
    images_dir.mkdir(parents=True, exist_ok=True)
    patches_dir.mkdir(parents=True, exist_ok=True)
    for row in manifest["images"]:
        source = gallery_dir / "images" / row["file_name"]
        link = images_dir / row["file_name"]
        if not link.exists():
            os.link(source, link)
    info = [{"image_id": row["image_id"], "file_name": row["file_name"],
             "width": row["width"], "height": row["height"]}
            for row in manifest["images"]]
    (target / "info.json").write_text(json.dumps(info, ensure_ascii=False, indent=1),
                                      encoding="utf-8")
    queries = []
    for query_id in query_ids:
        row = by_id[query_id]
        source = query_dir / "patches" / row["patch"]
        link = patches_dir / row["patch"]
        if not link.exists():
            os.link(source, link)
        queries.append({"query_id": query_id, "type": "grounding",
                        "image_patch": f"patches/{row['patch']}"})
    (target / "queries.json").write_text(
        json.dumps(queries, ensure_ascii=False, indent=1), encoding="utf-8")
    return info, queries


def run_engine(input_dir, output_path, params):
    command = [sys.executable, str(RUN_PY), "--input", str(input_dir),
               "--output", str(output_path)]
    for key, value in params.items():
        command += [f"--{key.replace('_', '-')}", str(value)]
    start = time.perf_counter()
    proc = subprocess.Popen(command, cwd=str(REPO), stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True,
                            encoding="utf-8", errors="replace")
    peak_rss = 0

    def sample():
        nonlocal peak_rss
        if psutil is None:
            return
        try:
            process = psutil.Process(proc.pid)
            while proc.poll() is None:
                try:
                    peak_rss = max(peak_rss, process.memory_info().rss)
                except psutil.Error:
                    break
                time.sleep(0.05)
        except psutil.Error:
            pass

    sampler = threading.Thread(target=sample, daemon=True)
    sampler.start()
    output, _ = proc.communicate()
    wall = time.perf_counter() - start
    cpu = None
    if psutil is not None:
        try:
            times = psutil.Process(proc.pid).cpu_times()
        except psutil.Error:
            times = None
        if times is not None:
            cpu = times.user + times.system
    return {"command": command, "exit_code": proc.returncode, "wall_seconds": round(wall, 2),
            "cpu_seconds": round(cpu, 2) if cpu is not None else None,
            "peak_rss_mb": round(peak_rss / 1024 / 1024, 1) if peak_rss else None,
            "stdout_tail": output[-3000:]}


def evaluate(predictions, labels, query_ids):
    retrieval = {}
    grounding = {}
    for row in predictions:
        if row["type"] == "retrieval":
            retrieval[row["query_id"]] = row
        else:
            grounding[row["query_id"]] = row
    rows = []
    for query_id in query_ids:
        answer = labels[str(query_id)]
        got = retrieval.get(query_id)
        box = grounding.get(query_id)
        rank1 = got["ranking"][0] if got else None
        bbox = box["bbox"] if box else None
        iou = None
        if bbox and box["image_id"] == answer["image_id"]:
            ax, ay, aw, ah = answer["bbox"]
            bx, by, bw, bh = bbox
            ix = max(0, min(ax + aw, bx + bw) - max(ax, bx))
            iy = max(0, min(ay + ah, by + bh) - max(ay, by))
            inter = ix * iy
            iou = inter / (aw * ah + bw * bh - inter)
        rows.append({
            "query_id": query_id,
            "label_image_id": answer["image_id"],
            "label_bbox": answer["bbox"],
            "ranking": got["ranking"] if got else None,
            "rank1_image_id": rank1,
            "r_at_1": rank1 == answer["image_id"],
            "grounding_image_id": box["image_id"] if box else None,
            "score": box["score"] if box else None,
            "bbox": bbox,
            "iou": round(iou, 6) if iou is not None else None,
        })
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--gallery-id", default="gv-001")
    parser.add_argument("--query-set-id", default="qs-val77")
    parser.add_argument("--queries", default="1")
    parser.add_argument("--label", default="single")
    args = parser.parse_args()
    query_ids = [int(x) for x in args.queries.split(",") if x.strip()]

    stamp = time.strftime("%Y%m%d-%H%M%S")
    work = args.data_root / "bench" / f"{stamp}-{args.label}"
    input_dir = work / "input"
    output_path = work / "output" / "pred.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    info_started = time.perf_counter()
    info, queries = build_input(args.data_root, args.gallery_id, args.query_set_id,
                                query_ids, input_dir)
    prepared = time.perf_counter() - info_started
    result = run_engine(input_dir, output_path, ENGINE_PARAMS)
    if not output_path.is_file():
        print("BLOCKED: engine wrote no pred.json")
        print(result["stdout_tail"])
        sys.exit(2)
    predictions = json.loads(output_path.read_text(encoding="utf-8"))
    labels = json.loads((args.data_root / "queries" / args.query_set_id /
                         "labels.json").read_text(encoding="utf-8"))
    rows = evaluate(predictions, labels, query_ids)

    report = {
        "label": args.label,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "gallery": {"id": args.gallery_id, "images": len(info)},
        "queries": query_ids,
        "engine_params": ENGINE_PARAMS,
        "prep_seconds": round(prepared, 3),
        "run": {k: v for k, v in result.items() if k != "stdout_tail"},
        "results": rows,
        "stdout_tail": result["stdout_tail"],
    }
    report_path = work / "bench_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n",
                           encoding="utf-8")

    print(f"exit={result['exit_code']} wall={result['wall_seconds']}s "
          f"cpu={result['cpu_seconds']}s rss={result['peak_rss_mb']}MB")
    for row in rows:
        print(f"q{row['query_id']}: R@1={row['r_at_1']} rank1={row['rank1_image_id']} "
              f"label={row['label_image_id']} score={row['score']} "
              f"bbox={row['bbox']} label_bbox={row['label_bbox']} IoU={row['iou']}")
    print(f"report: {report_path}")


if __name__ == "__main__":
    main()
