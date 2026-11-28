"""Creates the sample files used by e2e.cjs:  python make_fixtures.py <output-folder>"""
import sys
from pathlib import Path
from PIL import Image, ImageDraw

out = Path(sys.argv[1] if len(sys.argv) > 1 else "fixtures")
out.mkdir(parents=True, exist_ok=True)
im = Image.new("RGB", (640, 420))
d = ImageDraw.Draw(im)
for y in range(420):
    d.line([(0, y), (640, y)], fill=(40 + y // 3, 90 + y // 4, 200 - y // 3))
d.ellipse((420, 40, 560, 180), fill=(255, 220, 80))
d.rectangle((60, 260, 300, 400), fill=(60, 140, 70))
im.save(out / "sample.jpg", quality=92)                       # valid 640x420 JPEG
(out / "notes.txt").write_text("this is not an image")        # wrong type
Image.new("RGB", (50, 50), (1, 2, 3)).save(out / "anim.gif")   # unsupported format
print("fixtures written to", out.resolve())
