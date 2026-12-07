"""Train a shared crop descriptor on public training patches and disjoint capture days."""

import argparse
import json
import re
import time
from collections import Counter
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

import cv2 as cv
import numpy as np
import torch
from torch.nn import functional as F

from patch_descriptor import PatchDescriptor, VIEW_SIZE, pixels_from_bgr


def capture_day(image):
    stem = Path(image).stem.casefold()
    date = re.search(r"(?<!\d)(20\d{6})\d{6}", stem)
    if date:
        return date.group(1)
    month_day = re.search(r"(\d{1,2})月(\d{1,2})日", stem)
    if month_day:
        return "{}月{}日".format(*map(int, month_day.groups()))
    return stem


def annotations(archive, split):
    name, = (name for name in archive.namelist() if name.endswith(f"/{split}/patch_gt.json"))
    labels = json.loads(archive.read(name))
    return {Path(patch).name: row for patch, row in labels.items()}


def load_crops(train_zip, excluded_zip, test_days=None):
    with ZipFile(excluded_zip) as heldout:
        outside = annotations(heldout, "val")
    excluded = {capture_day(row["image"]) for row in outside.values()}
    if test_days is not None:
        if not test_days or not test_days <= excluded:
            raise ValueError("test days must be a nonempty subset of the official validation dates")
        excluded = test_days
    excluded_names = {Path(row["image"]).name.casefold() for row in outside.values()}
    crops, days = [], []
    skipped = Counter()
    with ZipFile(train_zip) as archive:
        labels = annotations(archive, "train")
        members = {Path(name).name: name for name in archive.namelist() if "/train/patches/" in name}
        for name, row in sorted(labels.items()):
            day = capture_day(row["image"])
            if day in excluded or Path(row["image"]).name.casefold() in excluded_names:
                skipped["overlap"] += 1
                continue
            data = archive.read(members[name])
            image = cv.imdecode(np.frombuffer(data, np.uint8),
                                cv.IMREAD_COLOR | cv.IMREAD_IGNORE_ORIENTATION)
            if image is None or image.shape[:2] != (128, 128):
                skipped["unreadable_or_non_128"] += 1
                continue
            crops.append(image)
            days.append(day)
    if not crops or len(set(days)) < 3:
        raise ValueError(f"Too few non-overlapping captures after exclusion: {len(crops)} crops")
    return np.stack(crops), np.asarray(days), dict(skipped)


def partition(days, seed):
    sizes = Counter(days)
    groups = sorted(sizes, key=lambda day: sha256(f"{seed}/{day}".encode()).digest())
    dev_groups = set()
    remaining = max(1, len(days) // 5)
    for day in groups:
        if sizes[day] <= remaining:
            dev_groups.add(day)
            remaining -= sizes[day]
    dev = np.asarray([day in dev_groups for day in days])
    return np.flatnonzero(~dev), np.flatnonzero(dev)


def augment(image, rng, strong):
    angle = rng.uniform(-35, 35) if strong else rng.uniform(-8, 8)
    scale = rng.uniform(0.68, 1.30) if strong else rng.uniform(0.96, 1.05)
    matrix = cv.getRotationMatrix2D((63.5, 63.5), angle, scale)
    matrix[:, 2] += rng.uniform(-4, 4, 2) if strong else 0
    image = cv.warpAffine(image, matrix, (128, 128), flags=cv.INTER_LINEAR,
                          borderMode=cv.BORDER_REFLECT_101)
    if strong and rng.random() < 0.5:
        image = cv.flip(image, 1)
    gamma = rng.uniform(0.65, 1.45) if strong else rng.uniform(0.92, 1.08)
    curve = np.rint(255 * (np.arange(256) / 255) ** gamma).astype(np.uint8)
    image = cv.LUT(image, curve)
    if strong and rng.random() < 0.25:
        image = cv.GaussianBlur(image, (5, 5), rng.uniform(0.5, 1.25))
    if strong and rng.random() < 0.20:
        x, y = rng.integers(18, 90, size=2)
        image[y:y + 16, x:x + 20] = image[y, x]
    if strong and rng.random() < 0.25:
        encoded = cv.imencode(".jpg", image, [cv.IMWRITE_JPEG_QUALITY, int(rng.integers(30, 76))])[1]
        image = cv.imdecode(encoded, cv.IMREAD_COLOR)
    return cv.resize(image, (VIEW_SIZE, VIEW_SIZE), interpolation=cv.INTER_AREA)


def contrastive_loss(first, second, group):
    logits = (first @ second.T) / 0.10
    labels = torch.arange(len(group), device=logits.device)
    same_day = group[:, None] == group[None, :]
    negative_mask = same_day & (labels[:, None] != labels[None, :])
    logits = logits.masked_fill(negative_mask, -1e4)
    return (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels)) / 2


@torch.inference_mode()
def evaluate(model, reference, shifted, device):
    model.eval()
    tensors = [
        torch.cat([model(pixels_from_bgr(rows[start:start + 64], device)).cpu()
                   for start in range(0, len(rows), 64)])
        for rows in (reference, shifted)
    ]
    ranked = (tensors[1] @ tensors[0].T).argsort(dim=1, descending=True)
    correct = ranked == torch.arange(len(reference))[:, None]
    return {
        "queries": len(reference),
        "r1_hits": int(correct[:, 0].sum()),
        "r5_hits": int(correct[:, :5].sum()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-zip", type=Path, required=True)
    parser.add_argument("--exclude-val-zip", type=Path, required=True)
    parser.add_argument("--test-split", type=Path,
                        help="Optional frozen subset of validation dates to exclude from training")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=14)
    parser.add_argument("--batch", type=int, default=40)
    parser.add_argument("--seed", type=int, default=20261205)
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default="mps")
    args = parser.parse_args()
    if args.epochs < 1 or args.batch < 2:
        parser.error("positive epochs and a batch size of at least two are required")
    args.output.mkdir(parents=True, exist_ok=True)
    cv.setNumThreads(1)
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    validation_rng = np.random.default_rng(args.seed + 1)
    started = time.monotonic()
    test_days = None
    if args.test_split:
        test_days = set(json.loads(args.test_split.read_text())["capture_days"])
    crops, days, skipped = load_crops(args.train_zip, args.exclude_val_zip, test_days)
    train, dev = partition(days, args.seed)
    if min(len(train), len(dev)) < 2:
        raise ValueError("capture-day split is too small")
    assert set(days[train]).isdisjoint(days[dev])
    _, group_ids = np.unique(days, return_inverse=True)
    reference = np.stack([cv.resize(crops[index], (VIEW_SIZE, VIEW_SIZE), interpolation=cv.INTER_AREA)
                          for index in dev])
    shifted = np.stack([augment(crops[index], validation_rng, strong=True) for index in dev])
    data = {
        "train_crops": len(train), "dev_crops": len(dev), "train_groups": len(set(days[train])),
        "dev_groups": len(set(days[dev])), "exclusions": skipped, "seed": args.seed, "device": args.device,
        "holdout": str(args.test_split) if args.test_split else "all official validation dates",
    }
    print(json.dumps({"data": data}), flush=True)
    device = torch.device(args.device)
    model = PatchDescriptor().to(device)
    # Save the untrained model to isolate the contribution of learning in gallery retrieval.
    torch.save({"state_dict": model.state_dict(), "epoch": 0}, args.output / "untrained.pt")
    initial = evaluate(model, reference, shifted, device)
    print(json.dumps({"epoch": 0, **initial}), flush=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=1e-4)
    history = []
    best = (-1, -1)
    for epoch in range(1, args.epochs + 1):
        mark = time.monotonic()
        model.train()
        losses = []
        order = rng.permutation(train)
        for start in range(0, len(order), args.batch):
            ids = order[start:start + args.batch]
            if len(ids) < 2:
                continue
            first = np.stack([augment(crops[index], rng, strong=False) for index in ids])
            second = np.stack([augment(crops[index], rng, strong=True) for index in ids])
            pair = model(pixels_from_bgr(np.concatenate((first, second)), device))
            group = torch.as_tensor(group_ids[ids], device=device)
            loss = contrastive_loss(pair[:len(ids)], pair[len(ids):], group)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        metrics = evaluate(model, reference, shifted, device)
        rank = (metrics["r5_hits"], metrics["r1_hits"])
        if rank > best:
            best = rank
            temp = args.output / "best.tmp"
            torch.save({"state_dict": model.state_dict(), "epoch": epoch}, temp)
            temp.replace(args.output / "best.pt")
        row = {"epoch": epoch, "loss": round(float(np.mean(losses)), 5), **metrics,
               "seconds": round(time.monotonic() - mark, 2)}
        history.append(row)
        print(json.dumps(row), flush=True)
        summary = args.output / "training.tmp"
        summary.write_text(json.dumps(
            {"data": data, "untrained": initial, "epochs": history, "seconds": time.monotonic() - started},
            indent=2) + "\n")
        summary.replace(args.output / "training.json")


if __name__ == "__main__":
    main()
