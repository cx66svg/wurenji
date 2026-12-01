"""第三轮对照: 精确锚点放宽(丢弃阈值 counts==1 -> counts<=64) + 无锚点查询 B 版回退。

改动接到正式推理入口 run.py(新增 --anchor-max-count / --miss-shortlist /
--full-match-fallback 三个参数, 默认值与原行为等价)。本脚本只做数据装载、
调用 run.predict、计分与错例清单, 不改任何算法。

对照基线:
  556 图库基线 = 0.990541 / 154.9 s
  B 版(第二轮)  = 0.993243 / 316.1 s, 全图匹配 750 对

输出(默认本目录):
  exp3_pred.json     原始预测(retrieval+grounding)
  exp3_metrics.json  指标 + 各阶段耗时 + 锚点统计
  exp3_diag.json     错例清单(含真图粗筛排名) + 296 条锚点命中状态
"""

import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent          # repro_20261201/exp_round3
REPRO = HERE.parent                              # repro_20261201
PROJ = REPRO.parent                              # 无人机图像/
sys.path.insert(0, str(PROJ))
sys.path.insert(0, str(REPRO))

from run import predict
from validate import metrics
from failure_analysis import load_case


def collect_errors(queries, predictions, labels, anchor_hits, coarse_orders):
    """R@1 错或精确坐标错即记为错例; 附真图粗筛排名与锚点状态。"""
    by_query = {}
    for pred in predictions:
        by_query.setdefault(pred["query_id"], {})[pred["type"]] = pred
    anchor_rows = {row["query_id"]: row for row in anchor_hits}
    errors = []
    for index, query in enumerate(queries):
        qid = query["query_id"]
        got = by_query[qid]
        answer = labels[qid]
        retrieval, grounding = got["retrieval"], got["grounding"]
        source_ok = retrieval["ranking"][0] == answer["image_id"]
        bbox_ok = grounding["image_id"] == answer["image_id"] and grounding["bbox"] == answer["bbox"]
        if source_ok and bbox_ok:
            continue
        true_index = answer["image_id"] - 1
        rank = next((r for r, idx in enumerate(coarse_orders[index], start=1)
                     if idx == true_index), None)
        errors.append({
            "query_id": qid,
            "patch": query["patch"],
            "kind": "source_image_wrong" if not source_ok else "bbox_offset",
            "anchor_hit": anchor_rows[qid]["hit"],
            "anchor_image_id": anchor_rows[qid]["image_id"],
            "true_image_id": answer["image_id"],
            "true_bbox": answer["bbox"],
            "true_coarse_rank_in_gallery": rank,
            "predicted_ranking_top5": retrieval["ranking"],
            "predicted_grounding_image_id": grounding["image_id"],
            "predicted_bbox": grounding["bbox"],
            "grounding_score": grounding["score"],
        })
    return errors


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", type=Path,
                    default=Path(r"C:\Users\Administrator\Desktop\qiyuan_patch_train_v1.zip"))
    ap.add_argument("--anchor-max-count", type=int, default=64)
    ap.add_argument("--shortlist", type=int, default=12)
    ap.add_argument("--miss-shortlist", type=int, default=25)
    ap.add_argument("--no-full-match", action="store_true")
    ap.add_argument("--jpeg-quality", type=int, default=None)
    ap.add_argument("--tag", default="exp3")
    ap.add_argument("--out-dir", type=Path, default=HERE)
    args = ap.parse_args()

    class CaseArgs:
        zip = args.zip
        distractors = True                      # 556 图库口径
        jpeg_quality = args.jpeg_quality

    images, queries, labels, read_patch, read_image, archive = load_case(CaseArgs)
    full_match = not args.no_full_match
    print(f"[exp3] gallery={len(images)} queries={len(queries)} "
          f"anchor_max_count={args.anchor_max_count} shortlist={args.shortlist} "
          f"miss_shortlist={args.miss_shortlist} full_match={full_match} "
          f"jpeg={args.jpeg_quality}", flush=True)

    stats = {}
    try:
        start = time.monotonic()
        predictions = predict(
            images, queries, read_image, read_patch,
            shortlist=args.shortlist,
            anchor_max_count=args.anchor_max_count,
            miss_shortlist=args.miss_shortlist,
            full_match_fallback=full_match,
            stats=stats,
        )
    finally:
        archive.close()
    wall = time.monotonic() - start

    report = {
        "anchor_max_count": args.anchor_max_count,
        "shortlist": args.shortlist,
        "miss_shortlist": stats.get("miss_shortlist"),
        "full_match_fallback": full_match,
        "jpeg_quality": args.jpeg_quality,
        "gallery_images": len(images),
        "wall_seconds": round(wall, 2),
        "timing": {key: stats[key] for key in
                   ("decode_seconds", "anchor_seconds", "coarse_seconds", "scan_seconds",
                    "refine_seconds", "full_match_seconds", "full_match_pairs",
                    "total_seconds")},
        "anchor": {key: stats[key] for key in ("n_anchor_hit", "n_miss")},
        **metrics(predictions, labels),
    }
    errors = collect_errors(queries, predictions, labels,
                            stats["anchor_hits"], stats["coarse_orders"])
    diag = {
        "n_errors": len(errors),
        "errors": errors,
        "settings": {key: report[key] for key in
                     ("anchor_max_count", "shortlist", "miss_shortlist",
                      "full_match_fallback", "jpeg_quality")},
        "anchor_hits": stats["anchor_hits"],
    }

    suffix = f"_jpeg{args.jpeg_quality}" if args.jpeg_quality else ""
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    tag = args.tag
    (out / f"{tag}{suffix}_pred.json").write_text(
        json.dumps(predictions, ensure_ascii=False) + "\n", encoding="utf-8")
    (out / f"{tag}{suffix}_metrics.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8")
    (out / f"{tag}{suffix}_diag.json").write_text(
        json.dumps(diag, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    hits = report["hits"]
    print(json.dumps({
        "gallery": report["gallery_images"], "queries": report["queries"],
        "anchor_hit": report["anchor"]["n_anchor_hit"], "miss": report["anchor"]["n_miss"],
        "r1": hits["r1"], "r5": hits["r5"], "acc50": hits["acc50"],
        "acc75": hits["acc75"], "exact": hits["exact"],
        "score": report["expanded_score_estimate"],
        "n_errors": len(errors),
        "full_match_pairs": report["timing"]["full_match_pairs"],
        "predict_seconds": report["timing"]["total_seconds"],
        "wall_seconds": report["wall_seconds"],
    }, indent=1, ensure_ascii=False))
    if errors:
        print("errors:", json.dumps(
            [{k: e[k] for k in ("query_id", "patch", "kind", "anchor_hit",
                                "true_image_id", "true_coarse_rank_in_gallery")}
             for e in errors], ensure_ascii=False), flush=True)
    print(f"[saved] {out}/{tag}{suffix}_{{pred,metrics,diag}}.json", flush=True)


if __name__ == "__main__":
    main()
