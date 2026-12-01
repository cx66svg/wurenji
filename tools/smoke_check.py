"""按官网《提交规范与技术指引》校验 pred.json 的结构，不需要真值。

检查项：
  1. 每个 query 恰好两条记录，一条 retrieval、一条 grounding；
  2. retrieval.ranking 恰好 5 个互不重复的 image_id，且都存在于 info.json；
  3. grounding.image_id 存在于图库，score 为有限数值；
  4. grounding.bbox 为 4 个数值、宽高均为 128、左上角不越界（info 有 width/height 时）；
  5. grounding.image_id 与 retrieval.ranking[0] 一致（当前实现的约定）。

用法：
  python tools/smoke_check.py --input synthetic_input --pred synthetic_out/pred.json
"""

import argparse
import json
import math
from pathlib import Path

PATCH = 128


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--pred", type=Path, required=True)
    args = parser.parse_args()

    info = load(args.input / "info.json")
    queries = load(args.input / "queries.json")
    records = load(args.pred)
    size = {row["image_id"]: (row.get("width"), row.get("height")) for row in info}
    known = set(size)

    problems = []
    grouped = {}
    for record in records:
        grouped.setdefault(record.get("query_id"), []).append(record)

    if len(records) != 2 * len(queries):
        problems.append(f"记录数 {len(records)}，应为 {2 * len(queries)}")
    missing = [q["query_id"] for q in queries if q["query_id"] not in grouped]
    extra = sorted(set(grouped) - {q["query_id"] for q in queries})
    if missing:
        problems.append(f"缺少 query_id: {missing[:5]}")
    if extra:
        problems.append(f"多余 query_id: {extra[:5]}")

    for query in queries:
        qid = query["query_id"]
        items = grouped.get(qid, [])
        kinds = sorted(item.get("type") for item in items)
        if kinds != ["grounding", "retrieval"]:
            problems.append(f"q{qid} 记录类型为 {kinds}，应各一条")
            continue
        retrieval = next(item for item in items if item["type"] == "retrieval")
        grounding = next(item for item in items if item["type"] == "grounding")
        ranking = retrieval.get("ranking") or []
        if len(ranking) != 5 or len(set(ranking)) != 5:
            problems.append(f"q{qid} ranking {ranking} 不是 5 个互不重复的 image_id")
        elif not set(ranking) <= known:
            problems.append(f"q{qid} ranking 含图库外 image_id: {set(ranking) - known}")
        image_id = grounding.get("image_id")
        if image_id not in known:
            problems.append(f"q{qid} grounding.image_id {image_id} 不在图库")
        score = grounding.get("score")
        if not isinstance(score, (int, float)) or not math.isfinite(score):
            problems.append(f"q{qid} score 非有限数值: {score!r}")
        bbox = grounding.get("bbox")
        if not (isinstance(bbox, list) and len(bbox) == 4
                and all(isinstance(value, (int, float)) for value in bbox)):
            problems.append(f"q{qid} bbox 非法: {bbox!r}")
        else:
            x, y, width, height = bbox
            if (width, height) != (PATCH, PATCH):
                problems.append(f"q{qid} bbox 宽高 {width}x{height}，应为 128x128")
            image_width, image_height = size.get(image_id, (None, None))
            if image_width and not (0 <= x <= image_width - PATCH
                                    and 0 <= y <= image_height - PATCH):
                problems.append(f"q{qid} bbox 越界: [{x}, {y}] vs {image_width}x{image_height}")
        if ranking and image_id != ranking[0]:
            problems.append(f"q{qid} grounding {image_id} 与检索首位 {ranking[0]} 不一致")

    print(f"queries={len(queries)} records={len(records)} gallery={len(info)}")
    if problems:
        print(f"FAIL 共 {len(problems)} 处问题")
        for problem in problems[:20]:
            print(f"  - {problem}")
        raise SystemExit(1)
    print(f"PASS {len(records)} records valid")


if __name__ == "__main__":
    main()
