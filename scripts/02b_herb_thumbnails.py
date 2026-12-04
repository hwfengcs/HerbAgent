"""步骤 2b：生成药材缩略图（前端结果卡片与数据集页使用）。

来源：HERB_IMAGE_SRC 目录下的药材图片（可选）
输出：frontend/assets/herbs/<拼音>.jpg（短边 320px，JPEG 质量 82）
"""
import sys
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from herbagent.config import FRONTEND_DIR, HERB_IMAGE_SRC  # noqa: E402

if __name__ == "__main__":
    out = FRONTEND_DIR / "assets" / "herbs"
    out.mkdir(parents=True, exist_ok=True)
    n = 0
    for d in sorted(HERB_IMAGE_SRC.iterdir()):
        cands = sorted((d / "images" / "herb").glob("*.jpg")) + sorted((d / "images" / "plant").glob("*.jpg"))
        if not cands:
            continue
        im = Image.open(cands[0]).convert("RGB")
        w, h = im.size
        s = 320 / min(w, h)
        im = im.resize((max(1, int(w * s)), max(1, int(h * s))), Image.LANCZOS)
        w, h = im.size
        left, top = (w - 320) // 2, (h - 320) // 2
        im.crop((left, top, left + 320, top + 320)).save(out / f"{d.name}.jpg", quality=82, optimize=True)
        n += 1
    print("thumbnails:", n)
