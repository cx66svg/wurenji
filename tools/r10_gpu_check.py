"""Load both pinned models and run their production paths on the offline GPU."""

import json
import sys
import time
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from visual_retrieval import DinoRetriever, GeometryMatcher


def main():
    device = torch.device("cuda")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. Check the NVIDIA driver and Docker GPU runtime.")
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/workspace/models")
    rng = np.random.default_rng(314159)
    image = rng.integers(0, 256, (384, 448, 3), dtype=np.uint8)
    image = cv.GaussianBlur(image, (5, 5), 0.8)
    patch = image[70:198, 90:218].copy()
    with torch.inference_mode():
        dino = DinoRetriever(root / "dinov2-large", device, half=True, spatial=True)
        scores, centers = dino.match_image(image, dino.query_features([patch]), time.monotonic() + 60)
        if not np.isfinite(scores).all() or not np.isfinite(centers).all():
            raise RuntimeError("DINOv2 returned no finite candidate")
        del dino
        torch.cuda.empty_cache()
        loc = GeometryMatcher(root / "efficientloftr", device).locate(patch, image, 90, 70)
    torch.cuda.synchronize()
    print(json.dumps({"cuda": torch.version.cuda, "device": torch.cuda.get_device_name(),
                      "dino_score": float(scores[0]), "geometry_result": loc,
                      "peak_vram_mib": round(torch.cuda.max_memory_allocated() / 2**20)}))


if __name__ == "__main__":
    main()
