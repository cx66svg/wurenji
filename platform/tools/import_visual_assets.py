"""Import user-generated visual assets into platform/app/static/media/v1.

Reads the ChatGPT PNGs from D:\\ceris\\Downloads, crops logo alpha bounds,
writes production JPEG/PNG files and a manifest. Does not generate imagery.
"""

import hashlib
import json
from pathlib import Path

from PIL import Image

SOURCE = Path(r"D:\ceris\Downloads")
DEST = Path(r"D:\AI_Management\work\qiyuan-uav-preview\platform\app\static\media\v1")

MAPPING = {
    "ChatGPT Image 2026年12月7日 07_58_54.png": ("hero-main-01.jpg", "portal-hero", "jpeg"),
    "ChatGPT Image 2026年12月7日 07_59_00.png": ("login-brand-01.jpg", "login-left", "jpeg"),
    "ChatGPT Image 2026年12月7日 07_59_02.png": ("texture-contour-light.png", "light-section-texture", "png"),
    "ChatGPT Image 2026年12月7日 07_59_04.png": ("texture-contour-dark.png", "dark-canvas-texture", "png"),
    "ChatGPT Image 2026年12月7日 07_59_05.png": ("scene-urban-01.jpg", "portal-scene-urban", "jpeg"),
    "ChatGPT Image 2026年12月7日 07_59_07.png": ("scene-forest-01.jpg", "portal-scene-forest", "jpeg"),
    "ChatGPT Image 2026年12月7日 07_59_09.png": ("scene-coast-01.jpg", "portal-scene-coast", "jpeg"),
    "ChatGPT Image 2026年12月7日 07_59_10.png": ("scene-farmland-01.jpg", "portal-scene-farmland", "jpeg"),
    "ChatGPT Image 2026年12月7日 07_59_12.png": ("logo-mark-01.png", "logo-direction-1", "logo"),
    "ChatGPT Image 2026年12月7日 07_59_13.png": ("logo-mark-02.png", "logo-direction-2", "logo"),
}


def crop_logo(image, size=1024):
    alpha = image.getchannel("A")
    bbox = alpha.getbbox()
    if bbox:
        image = image.crop(bbox)
    scale = int(size * 0.86)
    image.thumbnail((scale, scale), Image.LANCZOS)
    canvas = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    canvas.paste(image, ((size - image.width) // 2, (size - image.height) // 2), image)
    return canvas


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    manifest = {"source": "user-provided AI generated images",
                "license": "AI-generated for this project; source files provided by user",
                "assets": []}
    for source_name, (target_name, role, kind) in MAPPING.items():
        source = SOURCE / source_name
        if not source.is_file():
            raise FileNotFoundError(source)
        image = Image.open(source)
        original_size = image.size
        if kind == "jpeg":
            image = image.convert("RGB")
            image.save(DEST / target_name, "JPEG", quality=92, optimize=True)
        elif kind == "png":
            image.save(DEST / target_name, "PNG", optimize=True)
        else:
            crop_logo(image).save(DEST / target_name, "PNG", optimize=True)
        target = DEST / target_name
        manifest["assets"].append({
            "file": target_name,
            "role": role,
            "source_file": source_name,
            "source_size": original_size,
            "output_size": Image.open(target).size,
            "bytes": target.stat().st_size,
            "sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
        })
        print(target_name, original_size, "->", Image.open(target).size,
              round(target.stat().st_size / 1024, 1), "KB")

    # Small favicon from the chosen folded-strata mark.
    logo = Image.open(DEST / "logo-mark-02.png")
    logo.resize((128, 128), Image.LANCZOS).save(
        DEST / "logo-mark-02-128.png", "PNG", optimize=True)
    (DEST / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print("manifest:", DEST / "manifest.json")


if __name__ == "__main__":
    main()
