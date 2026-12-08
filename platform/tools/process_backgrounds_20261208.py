"""Process the approved 2026-12-08 background images.

Only the approved images are exported:
  asset1 pale valley -> BG-01 app ambient
  asset5 survey paper -> BG-04 lab/deliverables
  asset6 dusk valley -> BG-06 portal CTA
  asset7 contour ribbon -> BG-07 divider

The three sunny/purple valley variants are deliberately rejected: they do not
match the BG-02/BG-03 specifications and are not used by the platform.
"""

import hashlib
import json
from pathlib import Path

from PIL import Image, ImageOps

SRC = Path(r"D:\AI_Management\data\qiyuan-uav-preview\imports\20261208")
DEST = Path(r"D:\AI_Management\work\qiyuan-uav-preview\platform\app\static\media\v1")

ITEMS = {
    "asset1_pale.png": ("bg-app-aerial-wash", "BG-01 app ambient"),
    "asset5_paper.png": ("bg-lab-survey-paper", "BG-04 lab/deliverables paper"),
    "asset6_dusk.png": ("bg-portal-cta", "BG-06 portal CTA"),
    "asset7_ribbon.png": ("bg-contour-ribbon", "BG-07 transparent divider"),
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def export(name, role):
    source = SRC / name
    image = ImageOps.exif_transpose(Image.open(source))
    stem = name.rsplit(".", 1)[0]
    target_stem, _ = ITEMS[name]
    original_size = image.size

    if name == "asset7_ribbon.png":
        image.save(DEST / f"{target_stem}.png", "PNG", optimize=True)
        image.save(DEST / f"{target_stem}.webp", "WEBP", quality=82, method=6)
        out = DEST / f"{target_stem}.png"
        out_webp = DEST / f"{target_stem}.webp"
    else:
        rgb = image.convert("RGB")
        rgb.save(DEST / f"{target_stem}.jpg", "JPEG", quality=82,
                 optimize=True, progressive=True)
        rgb.save(DEST / f"{target_stem}.webp", "WEBP", quality=78, method=6)
        out = DEST / f"{target_stem}.jpg"
        out_webp = DEST / f"{target_stem}.webp"

    return {
        "role": role,
        "source": name,
        "source_size": original_size,
        "file": out.name,
        "file_size": out.stat().st_size,
        "webp": out_webp.name,
        "webp_size": out_webp.stat().st_size,
        "sha256": digest(out),
    }


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    manifest = {
        "date": "2026-12-08",
        "approved": [],
        "rejected": [
            {"source": "asset2_sunny.png", "reason": "暖阳河谷，与 BG-02 航片拼接/档案底图规范不符，未采用"},
            {"source": "asset3_sunny.png", "reason": "暖阳河谷，与 BG-02 航片拼接/档案底图规范不符，未采用"},
            {"source": "asset4_purple.png", "reason": "紫调日出河谷，与 BG-03 暗色地形规范不符，未采用"},
        ],
        "missing": ["BG-02 gallery archive", "BG-03 workstation dark", "BG-05 login paper"],
    }
    for name in ITEMS:
        entry = export(name, ITEMS[name][1])
        manifest["approved"].append(entry)
        print(entry["file"], entry["file_size"], "webp", entry["webp_size"])

    # Recompress the two contour textures used by CSS.
    for texture in ("texture-contour-light", "texture-contour-dark"):
        source = DEST / f"{texture}.png"
        image = Image.open(source)
        image.thumbnail((900, 600), Image.LANCZOS)
        image.save(DEST / f"{texture}.webp", "WEBP", quality=78, method=6)
        print(texture, "webp", (DEST / f"{texture}.webp").stat().st_size)

    (DEST / "backgrounds-manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print("manifest:", DEST / "backgrounds-manifest.json")


if __name__ == "__main__":
    main()
