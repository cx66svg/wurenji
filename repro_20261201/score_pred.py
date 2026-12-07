"""核分侧:校验 pred.json 合规性并按官网公式计分。

真值只在这里读取(从训练包 ZIP 的 val/patch_gt.json),不进入推理输入。
校验项按用户验收要求:
  1. 每个 query_id 恰好两条结果(retrieval + grounding),总数 = 2 x 查询数;
  2. retrieval.ranking 至少 5 个、互不重复、全部存在于图库 info.json;
  3. grounding.image_id 存在于图库;score 为有限数值;
     bbox = [x, y, 128, 128],x/y 为原图左上角坐标且在图内;
  4. 当前实现的定位图号与检索首位一致(不一致仅告警,不算失败,
     官网只要求 image_id 填自检索结果);
  5. 按 validate.py 同一公式计分:R@1/R@5,Acc@0.5/Acc@0.75 用
     绕中心放大 3 倍(边长 384)的未裁边 IoU,另记录原尺寸 IoU 指标。
"""

import argparse
import json
import math
from pathlib import Path
from zipfile import ZipFile


def iou_for_equal_boxes(a, b, side):
    width = max(0, side - abs(a[0] - b[0]))
    height = max(0, side - abs(a[1] - b[1]))
    intersection = width * height
    return intersection / (2 * side**2 - intersection)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pred", type=Path, required=True)
    parser.add_argument("--zip", type=Path, required=True)
    parser.add_argument("--input-dir", type=Path, default=Path(__file__).resolve().parent / "local_input")
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "score_report.json")
    parser.add_argument("--min-score", type=float, help="Fail when validity or the requested score is unmet")
    args = parser.parse_args()
    if args.min_score is not None and not 0 <= args.min_score <= 1:
        parser.error("--min-score must be between 0 and 1")

    info = json.loads((args.input_dir / "info.json").read_text(encoding="utf-8-sig"))
    queries = json.loads((args.input_dir / "queries.json").read_text(encoding="utf-8-sig"))
    gallery_ids = {row["image_id"] for row in info}
    size_of = {row["image_id"]: (row["width"], row["height"]) for row in info}
    patch_names = sorted(json.loads((args.input_dir / "queries.json").read_text(encoding="utf-8-sig")),
                         key=lambda row: row["query_id"])
    name_by_query_id = {row["query_id"]: row["image_patch"].rsplit("/", 1)[-1] for row in queries}

    with ZipFile(args.zip) as archive:
        label_files = [n for n in sorted(archive.namelist()) if n.endswith("/val/patch_gt.json")]
        annotation = json.loads(archive.read(label_files[0]))
    file_to_id = {row["file_name"]: row["image_id"] for row in info}
    labels = {}
    for query_id, patch in name_by_query_id.items():
        row = annotation[patch]
        labels[query_id] = {"image_id": file_to_id[row["image"]], "bbox": row["bbox"]}

    predictions = json.loads(args.pred.read_text(encoding="utf-8-sig"))
    grouped = {}
    problems = []
    for pred in predictions:
        grouped.setdefault(pred["query_id"], []).append(pred)

    checks = {"total_records": len(predictions), "query_ids": len(grouped)}
    expected_pairs = len(labels)
    bad_pair_ids = []
    for query_id in labels:
        entries = grouped.get(query_id, [])
        kinds = sorted(entry["type"] for entry in entries)
        if kinds != ["grounding", "retrieval"] or len(entries) != 2:
            bad_pair_ids.append(query_id)
    checks["each_query_exactly_two_records"] = not bad_pair_ids
    checks["record_count_matches_2x_queries"] = len(predictions) == 2 * expected_pairs

    ranking_problems, grounding_problems, mismatch_ids = [], [], []
    counts = dict(r1=0, r5=0, acc50=0, acc75=0, raw50=0, raw75=0, exact=0)
    for query_id, answer in labels.items():
        entries = {entry["type"]: entry for entry in grouped.get(query_id, [])}
        retrieval = entries.get("retrieval")
        grounding = entries.get("grounding")
        if retrieval is None or grounding is None:
            continue
        ranking = retrieval.get("ranking", [])
        if len(ranking) < 5:
            ranking_problems.append({"query_id": query_id, "reason": f"ranking length {len(ranking)} < 5"})
        if len(set(ranking)) != len(ranking):
            ranking_problems.append({"query_id": query_id, "reason": "ranking contains duplicates"})
        unknown = [i for i in ranking if i not in gallery_ids]
        if unknown:
            ranking_problems.append({"query_id": query_id, "reason": f"ranking has unknown image_id {unknown[:3]}"})

        image_id = grounding.get("image_id")
        if image_id not in gallery_ids:
            grounding_problems.append({"query_id": query_id, "reason": f"unknown image_id {image_id}"})
        score = grounding.get("score")
        if not isinstance(score, (int, float)) or not math.isfinite(score):
            grounding_problems.append({"query_id": query_id, "reason": f"score not finite: {score}"})
        bbox = grounding.get("bbox")
        width, height = size_of.get(image_id, (None, None))
        if (not isinstance(bbox, list) or len(bbox) != 4
                or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in bbox)):
            grounding_problems.append({"query_id": query_id, "reason": f"bbox invalid: {bbox}"})
        else:
            if not (bbox[2] == 128 and bbox[3] == 128):
                grounding_problems.append({"query_id": query_id, "reason": f"bbox size != 128: {bbox[2:]}"})
            if width is not None and height is not None and not (
                    0 <= bbox[0] <= width - 128 and 0 <= bbox[1] <= height - 128):
                grounding_problems.append({"query_id": query_id, "reason": f"bbox outside image: {bbox}"})
        if ranking and grounding.get("image_id") != ranking[0]:
            mismatch_ids.append(query_id)

        if ranking and ranking[0] == answer["image_id"]:
            counts["r1"] += 1
        if answer["image_id"] in ranking:
            counts["r5"] += 1
        if image_id == answer["image_id"]:
            raw_iou = iou_for_equal_boxes(bbox, answer["bbox"], 128)
            expanded_iou = iou_for_equal_boxes(bbox, answer["bbox"], 384)
            counts["acc50"] += expanded_iou >= 0.5
            counts["acc75"] += expanded_iou >= 0.75
            counts["raw50"] += raw_iou >= 0.5
            counts["raw75"] += raw_iou >= 0.75
            counts["exact"] += raw_iou == 1

    rates = {name: value / len(labels) for name, value in counts.items()}
    weights = {"r1": 0.1, "r5": 0.2, "acc50": 0.6, "acc75": 0.1}
    report = {
        "pred_file": str(args.pred),
        "queries": len(labels),
        "checks": {
            **checks,
            "ranking_problems": ranking_problems,
            "grounding_problems": grounding_problems,
            "grounding_image_equals_top1": len(mismatch_ids) == 0,
            "mismatch_query_ids": mismatch_ids,
            "all_pass": (not bad_pair_ids and not ranking_problems
                         and not grounding_problems and not mismatch_ids
                         and len(predictions) == 2 * expected_pairs),
        },
        "hits": counts,
        "rates": rates,
        "expanded_score_estimate": sum(rates[k] * w for k, w in weights.items()),
    }
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if args.min_score is not None and (
            not report["checks"]["all_pass"] or report["expanded_score_estimate"] < args.min_score):
        raise SystemExit(f"Submission gate failed at {args.min_score:.4f}")


if __name__ == "__main__":
    main()
