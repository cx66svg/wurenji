"""逐项对比复现指标 JSON 与原始报告 JSON。

用法: python compare_metrics.py
按 77 / 556 / JPEG85 三组配对,输出每组的差异表,全部一致时打印 OK。
"""

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
PAIRS = [
    ("77 图库", HERE.parent / "val_metrics.json", HERE / "repro_77_metrics.json"),
    ("556 图库", HERE.parent / "val_556_metrics.json", HERE / "repro_556_metrics.json"),
    ("JPEG85", HERE.parent / "val_jpeg85_metrics.json", HERE / "repro_jpeg85_metrics.json"),
]
FIELDS = ["gallery_images", "queries", "r1", "r5", "acc50", "acc75", "raw50", "raw75",
          "exact", "expanded_score_estimate", "seconds"]


def flatten(report):
    flat = {}
    for key in ("gallery_images", "queries", "seconds", "jpeg_quality"):
        if key in report:
            flat[key] = report[key]
    for key, value in report.get("hits", {}).items():
        flat[key] = value
    if "expanded_score_estimate" in report:
        flat["expanded_score_estimate"] = report["expanded_score_estimate"]
    return flat


def main():
    rows, all_ok = [], True
    for label, original_path, repro_path in PAIRS:
        original = flatten(json.loads(original_path.read_text(encoding="utf-8")))
        repro = flatten(json.loads(repro_path.read_text(encoding="utf-8")))
        for field in FIELDS:
            a, b = original.get(field, "缺字段"), repro.get(field, "缺字段")
            if field == "seconds":
                rows.append((label, field, a, b, "仅计时"))
                continue
            ok = a == b
            all_ok = all_ok and ok
            rows.append((label, field, a, b, "一致" if ok else "不一致"))
    width = max(len(str(cell)) for row in rows for cell in row)
    for row in rows:
        print(" | ".join(str(cell).ljust(width) for cell in row))
    metric_rows = [row for row in rows if row[1] != "seconds"]
    print("\n结论:", "全部指标字段一致" if all_ok else "存在不一致字段,见上表")


if __name__ == "__main__":
    main()
