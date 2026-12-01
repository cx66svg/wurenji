"""失败查询明细分析:定位每个错例是「来源图找错」「候选漏召回」还是「图号正确但坐标偏移」。

数据组装逻辑与 validate.py 完全一致(相同的排序、编号、JPEG 重压参数),
预测直接调用 run.py 的 predict(),不改任何匹配算法。

用法:
  python failure_analysis.py --zip <训练包.zip>                 # 77 图库,读已有 pred.json
  python failure_analysis.py --zip <训练包.zip> --distractors   # 556 图库,现场重跑 predict
  python failure_analysis.py --zip <训练包.zip> --jpeg-quality 85
"""

import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import cv2 as cv

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from run import decode_image, predict


def iou_for_equal_boxes(a, b, side):
    width = max(0, side - abs(a[0] - b[0]))
    height = max(0, side - abs(a[1] - b[1]))
    intersection = width * height
    return intersection / (2 * side**2 - intersection)


def load_case(args):
    # 注意:返回的 read_patch/read_image 闭包持有 archive,
    # 调用方必须在用完predict后调用 archive.close()。
    archive = ZipFile(args.zip)
    names = sorted(archive.namelist())
    label_files = [name for name in names if name.endswith("/val/patch_gt.json")]
    val_prefix = label_files[0].removesuffix("patch_gt.json")
    annotation = json.loads(archive.read(label_files[0]))
    image_paths = [name for name in names
                   if name.startswith(val_prefix + "images/") and not name.endswith("/")]
    if args.distractors:
        val_names = {p.rsplit("/", 1)[-1] for p in image_paths}
        train_prefix = val_prefix.removesuffix("val/") + "train/images/"
        image_paths.extend(
            name for name in names if name.startswith(train_prefix)
            and not name.endswith("/") and name.rsplit("/", 1)[-1] not in val_names)
    images = [{"image_id": index, "file_name": p.rsplit("/", 1)[-1], "archive_path": p}
              for index, p in enumerate(image_paths, start=1)]
    image_ids = {row["file_name"]: row["image_id"] for row in images}
    queries = [{"query_id": index, "patch": patch}
               for index, patch in enumerate(sorted(annotation), start=1)]
    labels = {
        row["query_id"]: {
            "patch": row["patch"],
            "image_id": image_ids[annotation[row["patch"]]["image"]],
            "image_file": annotation[row["patch"]]["image"],
            "bbox": annotation[row["patch"]]["bbox"],
        }
        for row in queries
    }

    def read_patch(row):
        patch = decode_image(archive.read(val_prefix + "patches/" + row["patch"]))
        if args.jpeg_quality is None:
            return patch
        ok, encoded = cv.imencode(".jpg", patch, [cv.IMWRITE_JPEG_QUALITY, args.jpeg_quality])
        if not ok:
            raise ValueError(f"JPEG encoding failed for {row['patch']}")
        return decode_image(encoded)

    return images, queries, labels, read_patch, \
        lambda row: decode_image(archive.read(row["archive_path"])), archive


def classify(pred_pair, answer):
    ranking = pred_pair["retrieval"]["ranking"]
    bbox = pred_pair["grounding"]["bbox"]
    image_id = pred_pair["grounding"]["image_id"]
    raw_iou = None
    rank = ranking.index(answer["image_id"]) + 1 if answer["image_id"] in ranking else None
    if image_id == answer["image_id"]:
        raw_iou = iou_for_equal_boxes(bbox, answer["bbox"], 128)
        if raw_iou == 1:
            return "命中", rank, raw_iou
        return "图号正确但坐标偏移", rank, raw_iou
    if rank is None:
        return "候选漏召回(真图不在Top5)", rank, raw_iou
    return "定位选错图(真图在Top5但非首位)", rank, raw_iou


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--zip", type=Path, required=True)
    parser.add_argument("--distractors", action="store_true")
    parser.add_argument("--jpeg-quality", type=int)
    parser.add_argument("--pred", type=Path, default=None,
                        help="已有的 pred.json;不传则现场跑 predict")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    images, queries, labels, read_patch, read_image, archive = load_case(args)

    try:
        if args.pred is not None:
            records = json.loads(args.pred.read_text(encoding="utf-8-sig"))
            if args.distractors:
                raise SystemExit("已有 pred.json 属于 77 图库口径,不能用于 556 图库分析")
        else:
            records = predict(images, queries, read_image, read_patch, 12)
    finally:
        archive.close()

    grouped = {}
    for rec in records:
        grouped.setdefault(rec["query_id"], {})[rec["type"]] = rec

    file_by_id = {row["image_id"]: row["file_name"] for row in images}
    failures = []
    summary = {}
    for query_id, answer in labels.items():
        pair = grouped.get(query_id)
        if not pair or "retrieval" not in pair or "grounding" not in pair:
            failures.append({"query_id": query_id, "kind": "缺记录", "answer": answer})
            continue
        kind, rank, raw_iou = classify(pair, answer)
        summary[kind] = summary.get(kind, 0) + 1
        if kind != "命中":
            failures.append({
                "query_id": query_id,
                "patch_file": answer["patch"],
                "kind": kind,
                "true_image_id": answer["image_id"],
                "true_image_file": answer["image_file"],
                "true_bbox": answer["bbox"],
                "true_rank_in_prediction": rank,
                "predicted_ranking_top5": pair["retrieval"]["ranking"][:5],
                "predicted_ranking_top5_files": [file_by_id[i] for i in pair["retrieval"]["ranking"][:5]],
                "grounding_image_id": pair["grounding"]["image_id"],
                "grounding_image_file": file_by_id[pair["grounding"]["image_id"]],
                "grounding_score": pair["grounding"]["score"],
                "predicted_bbox": pair["grounding"]["bbox"],
                "raw_iou": raw_iou,
            })

    report = {
        "case": {"gallery_images": len(images), "distractors": args.distractors,
                 "jpeg_quality": args.jpeg_quality, "queries": len(labels)},
        "summary": summary,
        "failures": failures,
    }
    out = args.out or Path(__file__).resolve().parent / (
        f"failure_report_{'556' if args.distractors else ('jpeg85' if args.jpeg_quality else '77')}.json")
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["summary"], ensure_ascii=False))
    print("failures:", len(failures), "-> saved:", out)
    for f in failures:
        print(json.dumps({k: f[k] for k in ("query_id", "patch_file", "kind", "true_image_id",
                                            "true_rank_in_prediction", "grounding_image_id",
                                            "predicted_bbox", "true_bbox", "raw_iou")
                          if k in f}, ensure_ascii=False))


if __name__ == "__main__":
    main()
