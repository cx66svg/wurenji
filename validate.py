import argparse
import json
from pathlib import Path
from time import monotonic
from zipfile import ZipFile

import cv2 as cv

from run import decode_image, predict


def iou_for_equal_boxes(a, b, side):
    width = max(0, side - abs(a[0] - b[0]))
    height = max(0, side - abs(a[1] - b[1]))
    intersection = width * height
    return intersection / (2 * side**2 - intersection)


def metrics(predictions, labels):
    counts = dict(r1=0, r5=0, acc50=0, acc75=0, raw50=0, raw75=0, exact=0)
    for pred in predictions:
        answer = labels[pred["query_id"]]
        if pred["type"] == "retrieval":
            counts["r1"] += pred["ranking"][0] == answer["image_id"]
            counts["r5"] += answer["image_id"] in pred["ranking"]
        elif pred["image_id"] == answer["image_id"]:
            raw_iou = iou_for_equal_boxes(pred["bbox"], answer["bbox"], 128)
            expanded_iou = iou_for_equal_boxes(pred["bbox"], answer["bbox"], 384)
            counts["acc50"] += expanded_iou >= 0.5
            counts["acc75"] += expanded_iou >= 0.75
            counts["raw50"] += raw_iou >= 0.5
            counts["raw75"] += raw_iou >= 0.75
            counts["exact"] += raw_iou == 1
    rates = {name: value / len(labels) for name, value in counts.items()}
    weights = {"r1": 0.1, "r5": 0.2, "acc50": 0.6, "acc75": 0.1}
    return {
        "queries": len(labels), "hits": counts, "rates": rates,
        "expanded_score_estimate": sum(rates[key] * weight for key, weight in weights.items()),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    parser.add_argument("--shortlist", type=int, default=12)
    parser.add_argument("--add-train-distractors", action="store_true")
    parser.add_argument("--jpeg-quality", type=int, choices=range(1, 101), metavar="1..100")
    parser.add_argument("--output", type=Path, default=Path("val_metrics.json"))
    args = parser.parse_args()

    with ZipFile(args.archive) as archive:
        names = sorted(archive.namelist())
        label_files = [name for name in names if name.endswith("/val/patch_gt.json")]
        if len(label_files) != 1:
            raise ValueError("Expected one val/patch_gt.json in the archive")
        val_prefix = label_files[0].removesuffix("patch_gt.json")
        annotation = json.loads(archive.read(label_files[0]))
        image_paths = [name for name in names if name.startswith(val_prefix + "images/") and not name.endswith("/")]
        if args.add_train_distractors:
            val_names = {path.rsplit("/", 1)[-1] for path in image_paths}
            train_prefix = val_prefix.removesuffix("val/") + "train/images/"
            image_paths.extend(
                name for name in names if name.startswith(train_prefix)
                and not name.endswith("/") and name.rsplit("/", 1)[-1] not in val_names
            )
        images = [
            {"image_id": index, "file_name": path.rsplit("/", 1)[-1], "archive_path": path}
            for index, path in enumerate(image_paths, start=1)
        ]
        image_ids = {row["file_name"]: row["image_id"] for row in images}
        queries = [{"query_id": index, "patch": patch} for index, patch in enumerate(sorted(annotation), start=1)]
        labels = {
            row["query_id"]: {
                "image_id": image_ids[annotation[row["patch"]]["image"]],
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

        start = monotonic()
        predictions = predict(
            images, queries,
            lambda row: decode_image(archive.read(row["archive_path"])),
            read_patch,
            args.shortlist,
        )
    report = {
        "gallery_images": len(images), "jpeg_quality": args.jpeg_quality,
        "seconds": round(monotonic() - start, 2), **metrics(predictions, labels),
    }
    print(json.dumps(report, indent=2), flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
