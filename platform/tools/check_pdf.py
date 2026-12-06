import json
from pathlib import Path

import pymupdf

pdf = Path(r"D:\AI_Management\data\qiyuan-uav\reports\export_test.pdf")
doc = pymupdf.open(pdf)
print("pages:", doc.page_count, "size:", pdf.stat().st_size)
page = doc[0]
print("text chars:", len(page.get_text()))
print(page.get_text()[:500])
pix = page.get_pixmap(dpi=110)
out = pdf.with_suffix(".png")
pix.save(out)
print("rendered:", out, pix.width, pix.height)
