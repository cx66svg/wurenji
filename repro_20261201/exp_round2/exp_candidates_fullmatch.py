"""第二轮对照实验:扩大候选 + 全图原尺寸匹配(仅作用于无精确锚点命中的查询)。

同机基线(556 图库, repro_556_metrics.json): R@1 293 / R@5 294 / 精确 293 /
估算总分 0.990541 / 154.91 s。

版本 A(--mode a): 无锚点查询的候选 shortlist 12 -> 25, 精匹配仍为粗点 ±32px 窗口。
版本 B(--mode b): 在 A 的同一批候选上, 无锚点查询的精匹配换成候选大图全范围
原尺寸模板匹配(全图含窗口区域, 分数恒 >= 窗口匹配, 直接替换)。
锚点命中的查询(基线 556 组为 266/296)保持基线路径不变。

复用 run.py 的 coarse_image / match_response / find_exact / precise_match 与
validate.metrics, 保证计分口径与基线完全一致; 不改动 run.py / validate.py。

输出(写入 --out-dir, 默认本目录):
  exp<mode>_pred.json     原始预测(retrieval+grounding, 与 pred.json 同构)
  exp<mode>_metrics.json  指标(validate.metrics 同口径) + 耗时 + 模式参数
  exp<mode>_diag.json     无锚点查询逐条诊断: 真图粗筛排名 / 是否入候选 /
                          精排后名次 / 最终 grounding
"""

import argparse
import json
import sys
import time
from pathlib import Path

import cv2 as cv

HERE = Path(__file__).resolve().parent          # repro_20261201/exp_round2
REPRO = HERE.parent                              # repro_20261201
PROJ = REPRO.parent                              # 无人机图像/
sys.path.insert(0, str(PROJ))
sys.path.insert(0, str(REPRO))

from run import (PATCH_SIZE, COARSE_SCALE, match_response, coarse_image,
                 precise_match, find_exact, query_anchors)
from validate import metrics
from failure_analysis import load_case

REFINE_SORT_KEY = lambda hit: (hit[0], hit[1], hit[2], -hit[3])


def full_image_match(image, patch):
    """候选大图全范围原尺寸模板匹配(灰度)。返回 (score, x, y)。"""
    response = match_response(image, patch)
    _, score, _, (x, y) = cv.minMaxLoc(response)
    return score, x, y


def predict_exp(images, queries, read_image, read_patch, labels=None,
                shortlist=12, miss_shortlist=25, full_match=False):
    """run.py predict 的对照变体。差异只有两处, 且都只作用于无锚点命中的查询:
    1) 候选截断数: miss_shortlist(默认 25) 代替 shortlist(12);
    2) full_match=True 时这些查询的精匹配用全图原尺寸匹配代替 ±32px 窗口。"""
    if not queries:
        return [], {}
    if len(images) < 5 or shortlist < 5:
        raise ValueError("Retrieval requires at least five gallery images and candidates")
    cv.setNumThreads(1)
    start = time.monotonic()

    color_patches = [read_patch(query) for query in queries]
    if any(patch.shape[:2] != (PATCH_SIZE, PATCH_SIZE) for patch in color_patches):
        raise ValueError("Every query patch must be 128 by 128 pixels")
    patches = [cv.cvtColor(patch, cv.COLOR_BGR2GRAY) for patch in color_patches]
    keys, query_indexes = query_anchors(color_patches)
    coarse_patches = [coarse_image(patch) for patch in patches]
    coarse_hits = [[] for _ in queries]
    exact_hits = [{} for _ in queries]

    t0 = time.monotonic()
    for image_index, row in enumerate(images):
        image = read_image(row)
        gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
        if min(gray.shape) < PATCH_SIZE:
            raise ValueError(f"Gallery image is smaller than the query: {row['file_name']}")
        for patch_index, location in find_exact(image, color_patches, keys, query_indexes).items():
            exact_hits[patch_index][image_index] = location
        small = coarse_image(gray)
        for patch_index, patch in enumerate(coarse_patches):
            response = match_response(small, patch)
            _, score, _, (x, y) = cv.minMaxLoc(response)
            coarse_hits[patch_index].append((score, image_index, x, y))
        if (image_index + 1) % 100 == 0:
            print(f"Coarse: {image_index + 1}/{len(images)} images", flush=True)
    t_coarse = time.monotonic() - t0
    miss_flags = [not exact for exact in exact_hits]
    n_miss = sum(miss_flags)
    print(f"Coarse search: {t_coarse:.1f}s. "
          f"Exact match for {len(queries) - n_miss}/{len(queries)} queries", flush=True)

    by_image = {}
    refined = [[] for _ in queries]
    miss_sl = int(miss_shortlist or shortlist)
    t0 = time.monotonic()
    n_full, t_full = 0, 0.0
    for patch_index, hits in enumerate(coarse_hits):
        hits.sort(key=lambda hit: hit[0], reverse=True)
        exact = exact_hits[patch_index]
        use_full = bool(full_match and not exact)
        sl = miss_sl if not exact else shortlist
        for score, image_index, _, _ in hits:
            if image_index in exact:
                x, y = exact[image_index]
                refined[patch_index].append((True, 1.0, score, image_index, x, y))
        for score, image_index, x, y in hits[:sl]:
            if image_index not in exact:
                by_image.setdefault(image_index, []).append(
                    (patch_index, score, x, y, use_full))

    for n_done, (image_index, candidates) in enumerate(by_image.items(), start=1):
        image = cv.cvtColor(read_image(images[image_index]), cv.COLOR_BGR2GRAY)
        for patch_index, coarse_score, x, y, use_full in candidates:
            if use_full:
                t1 = time.monotonic()
                score, px, py = full_image_match(image, patches[patch_index])
                t_full += time.monotonic() - t1
                n_full += 1
            else:
                score, px, py = precise_match(
                    image, patches[patch_index], x * COARSE_SCALE, y * COARSE_SCALE)
            refined[patch_index].append((False, score, coarse_score, image_index, px, py))
        if n_done % 100 == 0:
            print(f"Refine: {n_done}/{len(by_image)} images", flush=True)
    t_refine = time.monotonic() - t0
    print(f"Refinement: {t_refine:.1f}s "
          f"(full-match {n_full} pairs, {t_full:.1f}s)", flush=True)

    predictions = []
    for query, hits in zip(queries, refined):
        hits.sort(key=REFINE_SORT_KEY, reverse=True)
        _, score, _, best, x, y = hits[0]
        predictions.append({
            "query_id": query["query_id"], "type": "retrieval",
            "ranking": [images[hit[3]]["image_id"] for hit in hits[:5]],
        })
        predictions.append({
            "query_id": query["query_id"], "type": "grounding",
            "image_id": images[best]["image_id"],
            "score": min(1.0, max(0.0, float(score))),
            "bbox": [x, y, PATCH_SIZE, PATCH_SIZE],
        })
    total = time.monotonic() - start
    print(f"Total: {total:.1f}s", flush=True)

    # ---- 无锚点查询逐条诊断 ----
    diag_queries = []
    if labels:
        for patch_index, hits in enumerate(coarse_hits):
            if not miss_flags[patch_index]:
                continue
            q = queries[patch_index]
            ans = labels.get(q["query_id"])
            if not ans:
                continue
            true_idx = ans["image_id"] - 1          # image_index 为 0 基
            ranked = sorted(hits, key=lambda h: h[0], reverse=True)
            coarse_rank = next((r for r, h in enumerate(ranked, start=1)
                                if h[1] == true_idx), None)
            refined_sorted = sorted(refined[patch_index], key=REFINE_SORT_KEY,
                                    reverse=True)
            final_rank = next((r for r, h in enumerate(refined_sorted, start=1)
                               if h[3] == true_idx), None)
            true_hit = next((h for h in refined_sorted if h[3] == true_idx), None)
            diag_queries.append({
                "query_id": q["query_id"],
                "patch": q["patch"],
                "true_image_id": ans["image_id"],
                "true_coarse_rank_in_gallery": coarse_rank,
                "true_in_candidates": final_rank is not None,
                "true_rank_after_refine": final_rank,
                "true_score_after_refine": (None if true_hit is None
                                            else float(true_hit[1])),
                "true_bbox_from_fullmatch": (None if true_hit is None
                                             else [true_hit[4], true_hit[5]]),
                "true_bbox_gt": ans["bbox"],
                "final_grounding_image_id": images[refined_sorted[0][3]]["image_id"],
                "final_grounding_bbox": [refined_sorted[0][4], refined_sorted[0][5]],
            })
    diag = {
        "mode": ("b" if full_match else "a"),
        "miss_shortlist": miss_sl,
        "full_match": bool(full_match),
        "n_miss_queries": n_miss,
        "full_match_pairs": n_full,
        "full_match_seconds": round(t_full, 2),
        "coarse_seconds": round(t_coarse, 2),
        "refine_seconds": round(t_refine, 2),
        "total_seconds": round(total, 2),
        "queries": diag_queries,
    }
    return predictions, diag


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", type=Path,
                    default=Path(r"C:\Users\Administrator\Desktop\qiyuan_patch_train_v1.zip"))
    ap.add_argument("--mode", choices=["a", "b"], required=True)
    ap.add_argument("--jpeg-quality", type=int, default=None)
    ap.add_argument("--miss-shortlist", type=int, default=25)
    ap.add_argument("--out-dir", type=Path, default=HERE)
    args = ap.parse_args()

    class CaseArgs:
        zip = args.zip
        distractors = True          # 556 图库口径
        jpeg_quality = args.jpeg_quality

    images, queries, labels, read_patch, read_image, archive = load_case(CaseArgs)
    full_match = args.mode == "b"
    print(f"[exp] mode={args.mode} gallery={len(images)} queries={len(queries)} "
          f"miss_shortlist={args.miss_shortlist} full_match={full_match} "
          f"jpeg_quality={args.jpeg_quality}", flush=True)
    try:
        t_start = time.monotonic()
        predictions, diag = predict_exp(
            images, queries, read_image, read_patch, labels=labels,
            shortlist=12, miss_shortlist=args.miss_shortlist, full_match=full_match)
    finally:
        archive.close()
    wall = time.monotonic() - t_start

    report = {
        "mode": args.mode, "miss_shortlist": args.miss_shortlist,
        "full_match": full_match, "jpeg_quality": args.jpeg_quality,
        "gallery_images": len(images), "wall_seconds": round(wall, 2),
        "timing": {k: diag[k] for k in ("coarse_seconds", "refine_seconds",
                                        "full_match_seconds", "full_match_pairs",
                                        "total_seconds")},
        **metrics(predictions, labels),
    }
    suffix = f"_jpeg{args.jpeg_quality}" if args.jpeg_quality else ""
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    (out / f"exp{args.mode}{suffix}_pred.json").write_text(
        json.dumps(predictions, ensure_ascii=False) + "\n", encoding="utf-8")
    (out / f"exp{args.mode}{suffix}_metrics.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8")
    (out / f"exp{args.mode}{suffix}_diag.json").write_text(
        json.dumps(diag, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    hits = report["hits"]
    print(json.dumps({"gallery": report["gallery_images"], "queries": report["queries"],
                      "r1": hits["r1"], "r5": hits["r5"], "acc50": hits["acc50"],
                      "acc75": hits["acc75"], "exact": hits["exact"],
                      "score": report["expanded_score_estimate"],
                      "predict_seconds": report["timing"]["total_seconds"],
                      "wall_seconds": report["wall_seconds"]}, indent=1))
    print(f"[saved] {out}/exp{args.mode}{suffix}_{{pred,metrics,diag}}.json", flush=True)


if __name__ == "__main__":
    main()
