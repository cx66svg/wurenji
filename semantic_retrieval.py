"""exp15 — frozen DINOv2 regional semantic retrieval (gallery-indexed).

Encodes the whole gallery once into a compact region index (FP16 vectors + spatial
coords), then retrieves per query by cosine similarity, dedup to Top-N images with a
hotspot coordinate per image. Grounding is left to the existing LightGlue geometric
pass. This module is importable and also runnable standalone for dev evaluation.
"""

import heapq
import json
import math
import time
from pathlib import Path

import cv2 as cv
import numpy as np
import torch
from torch.nn import functional as F

PATCH_SIZE = 128

# DINOv2 preprocessing constants (ImageNet-style).
_MEAN = (0.485, 0.456, 0.406)
_STD = (0.229, 0.224, 0.225)


def device_for(name):
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class RegionalEncoder:
    """Frozen DINOv2 encoder producing pooled regional descriptors."""

    def __init__(self, directory, device, half=True):
        from transformers import Dinov2Model

        self.device = device
        self.dtype = torch.float16 if half else torch.float32
        self.encoder = Dinov2Model.from_pretrained(
            directory, local_files_only=True, use_safetensors=True, dtype=self.dtype,
        ).eval().to(device)
        self.patch_size = self.encoder.config.patch_size
        self.mean = torch.tensor(_MEAN, device=device)[None, :, None, None]
        self.std = torch.tensor(_STD, device=device)[None, :, None, None]

    @torch.inference_mode()
    def tokens(self, image_bgr):
        """Return normalized patch-token grid [C, H/p, W/p] for a BGR image."""
        rgb = cv.cvtColor(image_bgr, cv.COLOR_BGR2RGB)
        pixels = torch.from_numpy(rgb).to(self.device).permute(2, 0, 1).float() / 255.0
        pixels = pixels[None]
        normalized = ((pixels - self.mean) / self.std).to(self.dtype)
        values = self.encoder(pixel_values=normalized).last_hidden_state  # [1, 1+N, C]
        h, w = pixels.shape[-2:]
        grid = values[:, 1:].transpose(1, 2).reshape(1, -1, h // self.patch_size, w // self.patch_size)
        return F.normalize(grid.float(), dim=1)[0]  # [C, H/p, W/p]

    @torch.inference_mode()
    def tokens_batch(self, images_bgr):
        batch = np.stack([cv.cvtColor(i, cv.COLOR_BGR2RGB) for i in images_bgr])
        pixels = torch.from_numpy(batch).to(self.device).permute(0, 3, 1, 2).float() / 255.0
        normalized = ((pixels - self.mean) / self.std).to(self.dtype)
        values = self.encoder(pixel_values=normalized).last_hidden_state
        h, w = pixels.shape[-2:]
        grid = values[:, 1:].transpose(1, 2).reshape(len(batch), -1, h // self.patch_size, w // self.patch_size)
        return F.normalize(grid.float(), dim=1)  # [B, C, H/p, W/p]


def regional_pool(grid, window):
    """Average-pool a token grid by `window` (stride 1), return normalized flat vectors.

    Returns (vectors [N, C], grid_h, grid_w) where grid_h/grid_w are the pooled
    spatial dims (input dims minus window-1 when window > 1).
    """
    if window == 1:
        pooled = grid
    else:
        pooled = F.avg_pool2d(grid[None], window, stride=1)[0]
    c, gh, gw = pooled.shape
    vectors = pooled.permute(1, 2, 0).reshape(-1, c)
    return F.normalize(vectors, dim=1), gh, gw


def encode_gallery_index(encoder, images, read_image, device, half=True,
                         windows=(2, 4), max_side=1008, region_stride=2,
                         deadline=None, log=print):
    """One-time multi-scale overlapping regional encoding of the whole gallery.

    Returns a list of per-image dicts:
      {image_index, vectors: fp16 [N,C], centers: fp32 [N,2] (original-image px,
       center of each region), scale: float (downscale used)}.
    Regions are pooled at several windows (spatial supports) for scale robustness.
    """
    dtype = np.float16 if half else np.float32
    index = []
    encoded = 0
    for image_index, row in enumerate(images):
        if deadline is not None and time.monotonic() >= deadline:
            break
        try:
            pixels = read_image(row)
        except (OSError, ValueError):
            index.append(None)
            continue
        h, w = pixels.shape[:2]
        if min(h, w) < PATCH_SIZE:
            index.append(None)
            continue
        scale = min(1.0, max_side / max(w, h))
        sw, sh = max(1, round(w * scale)), max(1, round(h * scale))
        scaled = cv.resize(pixels, (sw, sh), interpolation=cv.INTER_AREA)
        # pad to patch-size multiples so tokens tile cleanly
        ph = (-sh) % encoder.patch_size
        pw = (-sw) % encoder.patch_size
        if ph or pw:
            scaled = cv.copyMakeBorder(scaled, 0, ph, 0, pw, cv.BORDER_REPLICATE)
        grid = encoder.tokens(scaled)  # [C, shp, swp]
        vecs, centers = [], []
        for window in windows:
            vectors, ghh, gww = regional_pool(grid, window)  # [N, C], pooled dims
            yy, xx = np.indices((ghh, gww))
            # region center in scaled px (window pooled, center offset window/2)
            cy = (yy + window / 2) * encoder.patch_size
            cx = (xx + window / 2) * encoder.patch_size
            valid = (cy < sh) & (cx < sw)
            # stride the region grid to keep the index compact
            sel = (yy % region_stride == 0) & (xx % region_stride == 0) & valid
            cy = cy[sel].ravel() * (h / sh)
            cx = cx[sel].ravel() * (w / sw)
            vecs.append(vectors[sel.ravel()].cpu().numpy().astype(dtype))
            centers.append(np.stack([cx, cy], axis=1).astype(np.float32))
        index.append({
            "image_index": image_index,
            "vectors": np.concatenate(vecs, axis=0) if vecs else np.empty((0, grid.shape[0]), dtype),
            "centers": np.concatenate(centers, axis=0) if centers else np.empty((0, 2), np.float32),
        })
        encoded += 1
        if (image_index + 1) % 20 == 0:
            log(f"gallery encode {image_index + 1}/{len(images)}")
    log(f"gallery index encoded {encoded}/{len(images)} images")
    return index


def encode_queries(encoder, patches, device, half=True, windows=(2, 4), side=128):
    """Encode each query patch into pooled regional vectors (query is single region).

    Query patches are 128x128. We feed at native size; with patch_size=14 the token
    grid is 9x9 (128//14=9). We pool at the query level to a single descriptor by
    averaging windows 1 and 2, giving a small set of vectors per query.
    """
    dtype = np.float16 if half else np.float32
    descriptors = []
    batch = []
    idxs = []
    # process in batches of 16
    for q, patch in enumerate(patches):
        if patch.shape[:2] != (side, side):
            patch = cv.resize(patch, (side, side), interpolation=cv.INTER_AREA)
        batch.append(patch)
        idxs.append(q)
        if len(batch) == 16 or q == len(patches) - 1:
            grid = encoder.tokens_batch(batch)  # [B, C, H/p, W/p]
            for g in grid:
                vecs = []
                for window in windows:
                    pooled, _, _ = regional_pool(g, window)  # [N, C]
                    vecs.append(pooled.cpu().numpy().astype(dtype))
                descriptors.append(np.concatenate(vecs, axis=0))
            batch = []
    return descriptors


def retrieve(queries_descriptors, index, images, top_n=20):
    """Cosine retrieval of each query against the gallery index (memory-safe).

    Returns for each query a list of (score, image_index, x, y) Top-N, dedup by image.
    Computes per-image best region match in a streaming loop to avoid a giant
    intermediate similarity matrix.
    """
    results = []
    for qd in queries_descriptors:
        qn = qd.astype(np.float32)
        qn = qn / np.maximum(np.linalg.norm(qn, axis=1, keepdims=True), 1e-8)
        # per-image best (score, region-index) using chunked matmul
        best_score = -1.0
        best_hits = []  # list of (score, img, x, y)
        image_seen = {}
        for entry in index:
            if entry is None or entry["vectors"].size == 0:
                continue
            vecs = entry["vectors"].astype(np.float32)
            norm = np.linalg.norm(vecs, axis=1, keepdims=True)
            norm = np.maximum(norm, 1e-8)
            # chunk the dot product over regions to bound memory
            sim = None
            for s in range(0, vecs.shape[0], 4096):
                block = vecs[s:s + 4096] / norm[s:s + 4096]
                block_sim = qn @ block.T  # [Nq, chunk]
                block_sim = block_sim.max(axis=0)  # [chunk]
                if sim is None:
                    sim = block_sim
                else:
                    sim = np.concatenate([sim, block_sim])
            k = int(np.argmax(sim))
            score = float(sim[k])
            img = entry["image_index"]
            cx, cy = entry["centers"][k]
            x = int(round(cx - PATCH_SIZE / 2))
            y = int(round(cy - PATCH_SIZE / 2))
            if img not in image_seen or score > image_seen[img][0]:
                image_seen[img] = (score, x, y)
        # rank images by best score, dedup (already dedup via dict)
        ranked = sorted(image_seen.items(), key=lambda kv: -kv[1][0])
        hits = []
        for img, (score, x, y) in ranked[:top_n]:
            hits.append((score, img, x, y))
        results.append(hits)
    return results
