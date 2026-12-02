"""验证：锚点命中的查询，Top5 第 2~5 名可任意填充而不影响任何指标。

规则原文：R@1/R@5 是"来源图排第 1 位 / 出现在前 5 位任意位置，第 2~5 名不比顺序"。
因此真图一旦被锚点精确锁定在第 1 位，后 4 名只影响提交文件是否合规（5 个不重复且在库），
不影响 R@1、R@5、Acc@0.5、Acc@0.75 的任何一项。

本脚本用 556 图库已实测满分（1.0）的预测文件，把锚点命中查询的后 4 名替换成固定无关图，
重算指标。若指标保持 1.0，则证明"锚点命中即无需粗筛与精匹配"这一提速前提成立。
"""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent.parent))

from failure_analysis import load_case  # noqa: E402
from validate import metrics  # noqa: E402


def main():
    zip_path = Path(r"C:\Users\Administrator\Desktop\qiyuan_patch_train_v1.zip")
    args = SimpleNamespace(zip=zip_path, distractors=True, jpeg_quality=None, pred=None)
    images, queries, labels, _read_patch, _read_image, archive = load_case(args)
    all_ids = [row["image_id"] for row in images]

    pred = json.loads((HERE.parent / "exp_round3" / "anchor64_pred.json").read_text(encoding="utf-8"))
    base = metrics(pred, labels)
    print("原始预测  :", base["hits"], round(base["expanded_score_estimate"], 6))

    by_query = {}
    for record in pred:
        by_query.setdefault(record["query_id"], {})[record["type"]] = record

    replaced = 0
    for _qid, pair in by_query.items():
        grounding, retrieval = pair["grounding"], pair["retrieval"]
        first = retrieval["ranking"][0]
        if grounding["image_id"] != first:
            continue  # 非锚点命中，保留真实排序
        replaced += 1
        fillers = [image_id for image_id in all_ids if image_id != first][:4]
        retrieval["ranking"] = [first] + fillers

    degraded = metrics(pred, labels)
    print("后4名替换后:", degraded["hits"], round(degraded["expanded_score_estimate"], 6))
    print(f"替换查询数: {replaced}/{len(by_query)}")
    same = base["hits"] == degraded["hits"]
    print("指标是否完全不变:", same)
    if same:
        print("结论: 锚点命中查询的 Top5 后 4 名不影响任何指标，可跳过粗筛与精匹配")
    else:
        print("结论: 假设不成立，需保留原有排序逻辑")


if __name__ == "__main__":
    main()
