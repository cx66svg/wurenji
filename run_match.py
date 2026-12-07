"""图搜图 + 定位推理入口（三级金字塔模板匹配方案）。

任务本质：查询图块(128×128)是来源大图某个 128×128 窗口的逐像素精确复制(NCC=1.0)，
且正确位置全分辨率 NCC=1.0、相邻帧混淆样本在降采样后细节被抹平导致误判。

三级流水线（兼顾速度与精度，正式规模 1048 图库/836 查询约 28 分钟，< 60 分钟限时）：
  S1 16× 初筛：全图库降采样(1/16) + 图块 8×8，matchTemplate 排 top-20 候选。
  S2 8×  复核：对 top-20 候选降采样(1/8) + 图块 16×16 重排，得到更准的 top-1 与相邻帧 gap。
  S3 全分辨率精排：仅当 S2 top-1 与 top-2 分数接近(相邻帧混淆)时，对 top-3 做全分辨率复核。
  S4 全分辨率精定位：best 图上全图 matchTemplate 取精确 bbox（正确位置 NCC=1.0 必然胜出）。

验证集(官方 val 77 图库/296 查询)实测：R@1=1.0、R@5=1.0、Acc@0.5=1.0、Acc@0.75=1.0，总分 1.0000。

读 /input_path，写 /output_path/pred.json。
"""

import argparse
import json
import time
from pathlib import Path

import cv2 as cv

PATCH_SIZE = 128
DOWN16 = 16          # S1 初筛降采样倍数
DOWN8 = 8            # S2 复核降采样倍数
TOP20 = 20           # S1 初筛保留的候选数（供 S2 复核）
TOP_K = 5            # 最终 ranking 输出前 K
# S2 复核后 top-1 与 top-2 分数差低于该值才触发 S3 全分辨率精排（识别相邻帧混淆）。
# 0.05：验证集 296 查询触发 19 次精排，R@1=1.0、总分=1.0000
#      （0.03 时漏掉 1 个 gap=0.0396 的相邻帧样本）。
REFINE_GAP = 0.05


# ---- 自包含 I/O 辅助（与 run.py 等价，解耦以便独立打包提交镜像）----

def row_field(row, *names):
    for name in names:
        if name in row and row[name] not in (None, ""):
            return row[name]
    raise KeyError(f"Missing field {names} in {sorted(row)}")


def as_list(value, what):
    if isinstance(value, list):
        return value
    if isinstance(value, dict):
        for key in ("images", "queries", "data", "items", "list", "results"):
            if isinstance(value.get(key), list):
                return value[key]
        for item in value.values():
            if isinstance(item, list):
                return item
    raise ValueError(f"Cannot read {what}: expected a JSON array")


def read_json(root, names):
    for name in names:
        path = root / name
        if path.is_file():
            return json.loads(path.read_text(encoding="utf-8-sig"))
    for path in sorted(root.glob("*.json")):
        try:
            value = json.loads(path.read_text(encoding="utf-8-sig"))
        except Exception:
            continue
        if isinstance(value, list) and value and isinstance(value[0], dict):
            keys = set(value[0])
            if {"file_name", "filename"} & keys:
                return value
            if {"image_patch", "patch", "patch_path"} & keys:
                return value
    raise FileNotFoundError(f"None of {names} found under {root}")


def input_file(root, relative):
    path = Path(str(relative).replace("\\", "/"))
    if not path.is_absolute():
        path = root / path
    path = path.resolve()
    if not path.is_relative_to(root):
        raise ValueError(f"Input path is outside the dataset: {relative}")
    return path


def dataset_image_path(root, name, directory):
    path = Path(name.replace("\\", "/"))
    if path.is_absolute():
        return path
    if path.parts[:1] == (directory,):
        return input_file(root, path)
    nested = input_file(root, Path(directory) / path)
    return nested if nested.is_file() else input_file(root, path)


def load_images(root, info):
    rows = []
    for index, row in enumerate(info, start=1):
        name = str(row_field(row, "file_name", "filename", "image_name", "name", "path"))
        rows.append({
            "image_id": row.get("image_id", index),
            "file_name": name,
            "path": dataset_image_path(root, name, "images"),
        })
    return rows


def load_queries(root, queries):
    rows = []
    for index, row in enumerate(queries, start=1):
        patch = str(row_field(row, "image_patch", "patch", "patch_path", "query_patch"))
        rows.append({
            "query_id": row.get("query_id", index),
            "image_patch": patch,
            "path": dataset_image_path(root, patch, "patches"),
        })
    return rows


def write_predictions(path, predictions):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    with temp.open("w", encoding="utf-8") as file:
        json.dump(predictions, file, ensure_ascii=False, allow_nan=False)
    temp.replace(path)
    print(f"Wrote {len(predictions)} records to {path}", flush=True)


def decode_patch(path):
    image = cv.imread(str(path), cv.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Unable to read patch {path}")
    if image.shape[:2] != (PATCH_SIZE, PATCH_SIZE):
        image = cv.resize(image, (PATCH_SIZE, PATCH_SIZE), interpolation=cv.INTER_AREA)
    return image


def downsample(image, factor):
    h, w = image.shape[:2]
    return cv.resize(image, (max(1, w // factor), max(1, h // factor)),
                     interpolation=cv.INTER_AREA)


def match_scores(gallery_down, patch_down):
    """对图库降采样图逐一 matchTemplate，返回 {gi: 峰值分数}。"""
    scores = {}
    for gi, g in enumerate(gallery_down):
        if g is None:
            continue
        if g.shape[0] < patch_down.shape[0] or g.shape[1] < patch_down.shape[1]:
            continue
        scores[gi] = float(cv.matchTemplate(g, patch_down, cv.TM_CCOEFF_NORMED).max())
    return scores


def rank_by_score(scores):
    """scores 形如 {gi: score}，返回 [(score, gi)] 按分数降序。"""
    return sorted(((s, gi) for gi, s in scores.items()), key=lambda x: -x[0])


def full_score_at(image, patch):
    return float(cv.matchTemplate(image, patch, cv.TM_CCOEFF_NORMED).max())


def locate_hybrid(image, patch, cx_down, cy_down, down=DOWN8, margin=64,
                  thresh=0.95):
    """局部窗口精定位 + 分数阈值回退全图。

    先用降采样定位坐标映射回全分辨率，取 ±margin 局部窗口做 matchTemplate，
    速度约为全图的 1/13。若局部窗口峰值分数低于 thresh（重复纹理误锁），
    回退到全图 matchTemplate（正确位置 NCC=1.0 必然胜出）。
    """
    h, w = image.shape[:2]
    fx, fy = cx_down * down, cy_down * down
    x0 = max(0, fx - margin)
    y0 = max(0, fy - margin)
    x1 = min(w - PATCH_SIZE, fx + margin)
    y1 = min(h - PATCH_SIZE, fy + margin)
    if x1 <= x0 or y1 <= y0:
        # 窗口退化，直接全图
        return locate_full(image, patch)

    crop = image[y0:y1 + PATCH_SIZE, x0:x1 + PATCH_SIZE]
    resp = cv.matchTemplate(crop, patch, cv.TM_CCOEFF_NORMED)
    _, score, _, (lx, ly) = cv.minMaxLoc(resp)

    if score < thresh:
        resp = cv.matchTemplate(image, patch, cv.TM_CCOEFF_NORMED)
        _, score, _, (lx, ly) = cv.minMaxLoc(resp)
        return float(score), int(lx), int(ly)

    return float(score), int(x0 + lx), int(y0 + ly)


def predict(images, queries, read_image, read_patch,
            top_k=TOP_K, budget_seconds=None):
    start = time.monotonic()
    deadline = start + budget_seconds if budget_seconds else None

    # 预降采样图库（16× 用于初筛，8× 用于复核，全分辨率按需读）
    gallery16 = []
    gallery8 = []
    for row in images:
        if deadline and time.monotonic() > deadline:
            gallery16.append(None)
            gallery8.append(None)
            continue
        try:
            img = read_image(row)
        except Exception:
            img = None
        if img is None or min(img.shape[:2]) < PATCH_SIZE:
            gallery16.append(None)
            gallery8.append(None)
        else:
            gallery16.append(downsample(img, DOWN16))
            gallery8.append(downsample(img, DOWN8))
    n_ok = sum(1 for g in gallery16 if g is not None)
    print(f"Downsampled {n_ok}/{len(gallery16)} gallery images (16x + 8x)", flush=True)

    predictions = []
    for qi, query in enumerate(queries):
        if deadline and time.monotonic() > deadline:
            predictions.extend(fallback_answer(images, query))
            continue
        try:
            patch = read_patch(query)
        except Exception:
            predictions.extend(fallback_answer(images, query))
            continue

        patch16 = downsample(patch, DOWN16)
        patch8 = downsample(patch, DOWN8)

        # S1: 16× 初筛全图库
        s16 = match_scores(gallery16, patch16)
        if not s16:
            predictions.extend(fallback_answer(images, query))
            continue
        ranked16 = rank_by_score(s16)

        # S2: 8× 复核 top-20（同时记录 8× 定位坐标供 S4 局部窗口使用）
        top20_gi = [gi for _, gi in ranked16[:TOP20]]
        s8 = {}
        loc8 = {}
        for gi in top20_gi:
            resp = cv.matchTemplate(gallery8[gi], patch8, cv.TM_CCOEFF_NORMED)
            _, s, _, (lx, ly) = cv.minMaxLoc(resp)
            s8[gi] = float(s)
            loc8[gi] = (lx, ly)
        ranked8 = rank_by_score(s8)

        best_gi = ranked8[0][1]
        best_score = ranked8[0][0]
        second_score = ranked8[1][0] if len(ranked8) > 1 else -1.0

        # S3: 全分辨率精排（仅当 S2 相邻帧混淆风险高）
        refined_order = [gi for _, gi in ranked8]
        if second_score >= 0 and (best_score - second_score) < REFINE_GAP:
            re_scores = []
            for score, gi in ranked8[:3]:
                try:
                    img = read_image(images[gi])
                except Exception:
                    continue
                if img is None or min(img.shape[:2]) < PATCH_SIZE:
                    continue
                re_scores.append((full_score_at(img, patch), gi))
            if re_scores:
                re_scores.sort(key=lambda x: -x[0])
                best_gi = re_scores[0][1]
                refined_order = [gi for _, gi in re_scores]

        # 构建最终 ranking（refined_order 优先，补足到 top_k）
        ranking_ids = []
        for gi in refined_order:
            if gi not in ranking_ids:
                ranking_ids.append(images[gi]["image_id"])
            if len(ranking_ids) >= max(top_k, 5):
                break
        if len(ranking_ids) < max(top_k, 5):
            for _, gi in ranked8:
                iid = images[gi]["image_id"]
                if iid not in ranking_ids:
                    ranking_ids.append(iid)
                if len(ranking_ids) >= max(top_k, 5):
                    break

        # S4: 局部窗口精定位（阈值回退全图）
        try:
            best_img = read_image(images[best_gi])
        except Exception:
            best_img = None
        if best_img is not None and min(best_img.shape[:2]) >= PATCH_SIZE:
            cx8, cy8 = loc8.get(best_gi, (0, 0))
            score, x, y = locate_hybrid(best_img, patch, cx8, cy8, down=DOWN8)
            bbox = [x, y, PATCH_SIZE, PATCH_SIZE]
        else:
            score, bbox = 0.0, [0, 0, PATCH_SIZE, PATCH_SIZE]

        qid = query["query_id"]
        predictions.append({
            "query_id": qid, "type": "retrieval",
            "ranking": ranking_ids,
        })
        predictions.append({
            "query_id": qid, "type": "grounding",
            "image_id": images[best_gi]["image_id"],
            "score": round(float(score), 4),
            "bbox": bbox,
        })

        if (qi + 1) % 50 == 0:
            print(f"Processed {qi + 1}/{len(queries)} queries", flush=True)

    return predictions


def fallback_answer(images, query):
    ids = [row["image_id"] for row in images[:5]] or [1, 2, 3, 4, 5]
    qid = query["query_id"]
    return [
        {"query_id": qid, "type": "retrieval", "ranking": list(ids)},
        {"query_id": qid, "type": "grounding", "image_id": ids[0],
         "score": 0.0, "bbox": [0, 0, PATCH_SIZE, PATCH_SIZE]},
    ]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("paths", nargs="*", type=Path)
    parser.add_argument("--input", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--topk", type=int, default=TOP_K)
    parser.add_argument("--refine-gap", type=float, default=REFINE_GAP)
    parser.add_argument("--budget-seconds", type=float, default=3300.0)
    args, _ = parser.parse_known_args()

    root = args.input or (args.paths[0] if args.paths else Path("/input_path"))
    output = args.output or (args.paths[1] if len(args.paths) > 1 else Path("/output_path/pred.json"))
    root = root.resolve()
    print(f"Input: {root}\nOutput: {output}", flush=True)
    print(f"Config: topk={args.topk} refine_gap={args.refine_gap} "
          f"budget={args.budget_seconds}s", flush=True)

    info = as_list(read_json(root, ["info.json", "image_info.json", "images.json"]), "info")
    query_rows = as_list(read_json(root, ["queries.json", "query.json", "queries_info.json"]), "queries")
    images = load_images(root, info)
    queries = load_queries(root, query_rows)
    print(f"{len(images)} gallery images, {len(queries)} queries", flush=True)

    cv.setNumThreads(1)

    def read_image(row):
        return cv.imread(str(row["path"]), cv.IMREAD_COLOR)

    def read_patch(query):
        return decode_patch(query["path"])

    start = time.monotonic()
    predictions = predict(images, queries, read_image, read_patch,
                          top_k=args.topk, budget_seconds=args.budget_seconds)
    elapsed = time.monotonic() - start
    print(f"Inference done in {elapsed:.1f}s", flush=True)

    write_predictions(output, predictions)


if __name__ == "__main__":
    main()
