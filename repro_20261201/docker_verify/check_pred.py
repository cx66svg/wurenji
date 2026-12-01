"""核对容器输出 pred.json 与本地基准是否逐条一致。

用法:
    python check_pred.py --pred container_out/pred.json --expected expected_77_pred.json
"""

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pred", type=Path, required=True)
    parser.add_argument("--expected", type=Path, required=True)
    args = parser.parse_args()

    pred = json.loads(args.pred.read_text(encoding="utf-8-sig"))
    expected = json.loads(args.expected.read_text(encoding="utf-8-sig"))
    ok = True

    if len(pred) != len(expected):
        print(f"FAIL record count: {len(pred)} != {len(expected)}")
        ok = False

    by_query = {}
    for row in pred:
        by_query.setdefault(row["query_id"], []).append(row)
    bad = [qid for qid, rows in by_query.items() if len(rows) != 2]
    if bad:
        print(f"FAIL queries without exactly two records: {bad[:10]}")
        ok = False

    for index, (got, want) in enumerate(zip(pred, expected)):
        if got != want:
            print(f"FAIL first mismatch at record {index}:")
            print("  got :", json.dumps(got, ensure_ascii=False))
            print("  want:", json.dumps(want, ensure_ascii=False))
            ok = False
            break

    if ok:
        print(f"PASS {len(pred)} records identical to baseline "
              f"({len(by_query)} queries, 2 records each)")
    else:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
