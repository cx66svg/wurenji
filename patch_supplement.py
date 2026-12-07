"""exp13-B：把 B 图块描述子产出的新来源交给既有 LightGlue 几何验证。

本模块只做「提案」这一件事：对低置信查询扫描图库，给出至多 `quota` 个**未见来源**的
粗略位置，写成 baseline 位置种子（`diagnostics["baseline_candidates"][qid]["patch_seeds"]`）。
是否采纳、坐标改成什么，全部由 `lightglue_rerank` 既有的 `fit_geometry` 决定——
和 R9 完全同一条几何口径、同一个内点/尺度/散布门槛、同一句「严格按 confidence 取最优」。
本模块内部不做任何 accept，也不改写预测。

扫描逻辑移植自 tools/eval_patch_recall.py（同一组 SCALES / TILE / CONTEXT、同样的
flip 取向选择、同样的 dense-grid 打分），候选筛选口径移植自 tools/replay_patch_recall.py
（保护不可读查询、跳过精确锚点、跳过 sparse 已几何确认的强匹配、排除已见来源）。
之所以移植而不直接 import，是因为镜像里只放可运行推理与权重，不带 tools/ 下的离线
评估脚手架（那会连带 validate.py、prepare_retrieval_stress 等只用于本地评分的东西）。

输出契约：返回 `(proposals, stats)`，**不碰 predictions**。B 阶段任何失败都只回退成
「零提案」，不影响已经写盘的 R9 结果。
"""

import hashlib
import time
import traceback
from collections import Counter

import cv2 as cv
import numpy as np
import torch

from patch_descriptor import FEATURE_STRIDE, PatchDescriptor, VIEW_SIZE, WINDOW, pixels_from_bgr

# 与 run.py 保持一致；单独定义是为了本模块可以独立导入，不必依赖 run 的模块名。
PATCH_SIZE = 128

# 与 tools/eval_patch_recall.py 完全一致的扫描参数（exp13 的 B 训练与评估都用这组）。
SCALES = (0.25, 0.355, 0.50, 0.71)
TILE = 448
CONTEXT = 40

# 每个查询在扫描里保留的 top-K 图库命中，再从中筛出 quota 个未见来源。
TOP_K = 8


def tiles(image):
    height, width = image.shape[:2]
    for top in range(0, height, TILE):
        for left in range(0, width, TILE):
            x, y = max(0, left - CONTEXT), max(0, top - CONTEXT)
            yield image[y:top + TILE + CONTEXT, x:x + TILE + CONTEXT], x, y


def query_vectors(model, patches, device):
    flipped = [cv.flip(patch, 1) for patch in patches]
    return model(pixels_from_bgr(np.stack(patches + flipped), device))


def scan_image(model, image, vectors, device):
    """返回每个查询在本图上最好的描述子分数与全图坐标。"""
    height, width = image.shape[:2]
    best = np.full(len(vectors), -np.inf, dtype=np.float32)
    xy = np.zeros((len(vectors), 2), dtype=np.int32)
    center = WINDOW * FEATURE_STRIDE / 2
    for scale in SCALES:
        resized = cv.resize(image, None, fx=scale, fy=scale, interpolation=cv.INTER_AREA)
        fy, fx = resized.shape[0] / height, resized.shape[1] / width
        for tile, x, y in tiles(resized):
            if min(tile.shape[:2]) < WINDOW * FEATURE_STRIDE:
                continue
            grid = model.dense(pixels_from_bgr(np.ascontiguousarray(tile[None]), device))[0]
            cols = grid.shape[-1]
            scores, positions = (vectors @ grid.flatten(1)).max(dim=1)
            scores = scores.cpu().numpy()
            improve = scores > best
            positions = positions.cpu().numpy()[improve]
            best[improve] = scores[improve]
            xy[improve, 0] = np.rint((x + center + FEATURE_STRIDE * (positions % cols)) / fx
                                     - PATCH_SIZE / 2).clip(0, width - PATCH_SIZE)
            xy[improve, 1] = np.rint((y + center + FEATURE_STRIDE * (positions // cols)) / fy
                                     - PATCH_SIZE / 2).clip(0, height - PATCH_SIZE)
    count = len(vectors) // 2
    orientation = np.arange(count) + count * (best[count:] > best[:count])
    return best[orientation], xy[orientation]


def device_for(name):
    if name == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    if name == "mps" and torch.backends.mps.is_available():
        return torch.device("mps")
    if name == "auto" and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def load_descriptor(checkpoint, device):
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    try:
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    except Exception:
        # 训练脚本若存了非张量字段，weights_only 会拒绝；权重仍是可信的本地产物。
        state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model = PatchDescriptor().to(device).eval()
    model.load_state_dict(state["state_dict"])
    return model, {"sha256": digest, "epoch": int(state.get("epoch", -1))}


def _maps(diagnostics):
    diagnostics = diagnostics or {}
    baseline = {row["query_id"]: row for row in diagnostics.get("baseline_candidates", ())}
    sparse = {row["query_id"]: row for row in diagnostics.get("sift_candidates", ())}
    protected = set(diagnostics.get("unreadable_queries", ()))
    return baseline, sparse, protected


def select_active(queries, grouped, baseline, sparse, protected, gate_score, gate_inliers):
    """低置信口径与 lightglue_rerank.plan_pairs / replay_patch_recall 一致，另加分数门槛。"""
    active, reasons = [], Counter()
    for index, query in enumerate(queries):
        qid = query["query_id"]
        if qid in protected:
            reasons["unreadable"] += 1
            continue
        row = baseline.get(qid)
        if row is None:
            reasons["no_baseline"] += 1
            continue
        if row["exact"]:
            reasons["exact_anchor"] += 1
            continue
        if grouped[qid]["grounding"]["score"] >= gate_score:
            reasons["confident"] += 1
            continue
        fits = sparse.get(qid, {}).get("locations", ())
        if fits and fits[0][3] >= gate_inliers:
            reasons["sift_verified"] += 1
            continue
        active.append(index)
    return active, dict(reasons)


def promise_order(images, queries, active, baseline, sparse):
    """按「低置信查询候选池里出现次数」排序图库，预算不够时先扫最可能出结果的图。"""
    weight = Counter()
    for index in active:
        qid = queries[index]["query_id"]
        for image_id in baseline[qid]["image_ids"][:8]:
            weight[image_id] += 1
        for image_id in sparse.get(qid, {}).get("image_ids", ())[:8]:
            weight[image_id] += 1
    keyed = [(weight[row["image_id"]], position) for position, row in enumerate(images)]
    return [position for _, position in sorted(keyed, key=lambda value: (-value[0], value[1]))]


def _load_patches(queries, active, read_patch, stats):
    views, kept, failed = {}, [], 0
    for index in active:
        query = queries[index]
        try:
            patch = read_patch(query)
            if patch.shape[:2] != (PATCH_SIZE, PATCH_SIZE):
                patch = cv.resize(patch, (PATCH_SIZE, PATCH_SIZE), interpolation=cv.INTER_AREA)
            if patch.min() == patch.max():
                raise ValueError("uniform patch")
        except Exception as error:
            failed += 1
            print(f"Patch descriptor skips query {query['query_id']}: {error}", flush=True)
            continue
        views[query["query_id"]] = cv.resize(patch, (VIEW_SIZE, VIEW_SIZE),
                                             interpolation=cv.INTER_AREA)
        kept.append(index)
    stats["patch_read_failed"] = failed
    return views, kept


def _push(heap, entry, limit):
    """维护每个查询的 top-K 图库命中（按描述子分数降序）。"""
    if not np.isfinite(entry[0]):
        return
    if len(heap) < limit:
        heap.append(entry)
        heap.sort(key=lambda value: -value[0])
    elif entry[0] > heap[-1][0]:
        heap[-1] = entry
        heap.sort(key=lambda value: -value[0])


def _fresh_plans(queries, active, best, grouped, baseline, sparse, images, quota):
    """每个低置信查询取至多 quota 个未见来源。

    `best` 是扫描得到的 top-K（描述子分数、图库位置、坐标），按分数从高到低取；
    「每题最多试三个 B 新来源」这条口径就落在这里。exp13 的离线评估里 B 的真来源
    多落在第 8~16 名，只取全局第 1 名几乎没有命中机会，所以保留 top-K 再筛。
    """
    plans = {}
    for index in active:
        qid = queries[index]["query_id"]
        seen = set(grouped[qid]["retrieval"]["ranking"])
        seen.update(baseline[qid]["image_ids"][:8])
        seen.update(sparse.get(qid, {}).get("image_ids", ())[:8])
        picked = []
        for score, position, x, y in best[index]:
            if position is None or not np.isfinite(score):
                continue
            image_id = images[position]["image_id"]
            if image_id in seen or any(image_id == entry[0] for entry in picked):
                continue
            picked.append((image_id, position, int(x), int(y), float(score)))
            if len(picked) == quota:
                break
        if picked:
            plans[qid] = picked
    return plans


def export_seeds(diagnostics, proposals):
    """把 B 的提案写成 baseline 位置种子，交给 LightGlue 的 plan_pairs 当额外来源。

    只写 `patch_seeds`，不写 `locations`/`image_ids`：后两者是 R9 自己产出的口径，
    混进去会改变「已见来源」集合，让 R9 的候选被排除掉。plan_pairs 读 `patch_seeds`
    并在原候选之后追加，因此 R9 的候选顺序与数量不受影响。
    """
    rows = {row["query_id"]: row for row in diagnostics.get("baseline_candidates", ())}
    added = 0
    for qid, entries in proposals.items():
        row = rows.get(qid)
        if row is None:
            continue
        bucket = row.setdefault("patch_seeds", [])
        for image_id, _, x, y, _ in entries:
            if any(image_id == value[0] for value in bucket):
                continue
            bucket.append([image_id, int(x), int(y)])
            added += 1
    return added


def supplement(images, queries, read_image, read_patch, predictions, diagnostics,
               checkpoint, device_name="auto", quota=3, gate_score=0.93,
               gate_inliers=5, deadline=float("inf"), min_window=0.0, window_started=None):
    """B 阶段的对外入口：产出提案；任何内部异常都只回退成零提案。"""
    try:
        return _supplement(images, queries, read_image, read_patch, predictions, diagnostics,
                           checkpoint, device_name, quota, gate_score, gate_inliers,
                           deadline, min_window, window_started)
    except Exception as error:  # 保住基线预测，绝不因为 B 失败而少写文件
        traceback.print_exc()
        print(f"Patch descriptor stage aborted: {error}", flush=True)
        return {}, {"checkpoint": str(checkpoint), "error": repr(error), "ran": False,
                    "proposals": 0, "seeds_added": 0, "queries": []}


def _supplement(images, queries, read_image, read_patch, predictions, diagnostics,
                checkpoint, device_name="auto", quota=3, gate_score=0.93,
                gate_inliers=5, deadline=float("inf"), min_window=0.0, window_started=None):
    """在低置信查询上产出 B 新来源提案；采纳与否完全交给 LightGlue。"""
    started = time.monotonic()
    window_started = started if window_started is None else window_started
    cv.setNumThreads(1)
    torch.set_num_threads(min(torch.get_num_threads(), 2))
    baseline, sparse, protected = _maps(diagnostics)
    grouped = {}
    for row in predictions:
        grouped.setdefault(row["query_id"], {})[row["type"]] = row

    window = max(0.0, deadline - started)
    stats = {"checkpoint": str(checkpoint), "ran": False, "device": None,
             "active_queries": 0, "skipped": {}, "gallery_total": len(images),
             "images_scanned": 0, "coverage": 0.0, "proposals": 0, "proposed_queries": 0,
             "quota": quota, "gate_score": gate_score, "gate_inliers": gate_inliers,
             "window_seconds": round(window, 2), "min_window_seconds": round(min_window, 2),
             "degraded": bool(min_window and window < min_window), "queries": []}

    active, reasons = select_active(queries, grouped, baseline, sparse, protected,
                                   gate_score, gate_inliers)
    stats["active_queries"] = len(active)
    stats["skipped"] = reasons
    if not active:
        stats["seconds"] = round(time.monotonic() - started, 2)
        print("Patch descriptor: no low-confidence query left, stage idle", flush=True)
        return {}, stats
    if window <= 0:
        stats["seconds"] = round(time.monotonic() - started, 2)
        print("Patch descriptor: zero window left under the shared deadline, stage skipped",
              flush=True)
        return {}, stats
    if stats["degraded"]:
        print(f"Patch descriptor: degraded window {window:.0f}s < minimum "
              f"{min_window:.0f}s; coverage will be partial", flush=True)

    device = device_for(device_name)
    model, meta = load_descriptor(checkpoint, device)
    stats.update(meta)
    stats["device"] = str(device)
    stats["ran"] = True
    print(f"Patch descriptor: loaded {checkpoint.name} epoch {meta['epoch']} "
          f"sha256 {meta['sha256'][:16]}… on {device}, "
          f"{len(active)} low-confidence queries, window {window:.0f}s", flush=True)

    views, active = _load_patches(queries, active, read_patch, stats)
    if not active:
        stats["seconds"] = round(time.monotonic() - started, 2)
        return {}, stats
    vectors = query_vectors(model, list(views.values()), device)

    best = {index: [] for index in active}
    scanned = 0
    with torch.inference_mode():
        for position in promise_order(images, queries, active, baseline, sparse):
            if time.monotonic() > deadline:
                stats["timed_out"] = True
                print(f"Patch scan hit its deadline after {scanned}/{len(images)} gallery images",
                      flush=True)
                break
            try:
                # 描述子吃三通道 BGR：与 tools/eval_patch_recall.py 扫描时一致。
                image = read_image(images[position])
            except Exception as error:
                print(f"Patch scan skips unreadable gallery image: {error}", flush=True)
                continue
            scores, offsets = scan_image(model, image, vectors, device)
            for slot, index in enumerate(active):
                _push(best[index], (float(scores[slot]), position,
                                    int(offsets[slot][0]), int(offsets[slot][1])), TOP_K)
            scanned += 1
            if scanned % 25 == 0:
                print(f"Patch scan: {scanned}/{len(images)} gallery images, "
                      f"{time.monotonic() - window_started:.1f}s elapsed", flush=True)
            del image

    stats["images_scanned"] = scanned
    stats["coverage"] = round(scanned / len(images), 4) if images else 0.0
    stats["scan_seconds"] = round(time.monotonic() - started, 2)

    plans = _fresh_plans(queries, active, best, grouped, baseline, sparse, images, quota)
    stats["proposals"] = sum(len(value) for value in plans.values())
    stats["proposed_queries"] = len(plans)
    stats["queries"] = [{"query_id": qid,
                         "candidates": [{"image_id": image_id, "descriptor": round(score, 4),
                                         "seed": [int(x), int(y)]}
                                        for image_id, _, x, y, score in entries]}
                        for qid, entries in plans.items()]
    stats["seconds"] = round(time.monotonic() - started, 2)
    print(f"Patch supplement: {stats['images_scanned']}/{len(images)} scanned "
          f"({stats['coverage']:.1%}), {stats['proposals']} proposals on "
          f"{stats['proposed_queries']} queries, {stats['seconds']:.1f}s; "
          f"handed to LightGlue geometry", flush=True)
    return plans, stats
