"""contact sheet: sheet.py OUT.jpg WIDTH COLS pictures..."""
import sys
from pathlib import Path
from PIL import Image, ImageDraw

out, width, cols, paths = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4:]
cw = width // cols
ims = [Image.open(p).convert("RGB") for p in paths]
ch = int(ims[0].height * cw / ims[0].width)
s = Image.new("RGB", (width, ch * -(-len(ims) // cols)), (255, 255, 255))
d = ImageDraw.Draw(s)
for i, (p, im) in enumerate(zip(paths, ims)):
    x, y = i % cols * cw, i // cols * ch
    s.paste(im.resize((cw, ch), Image.LANCZOS), (x, y))
    d.text((x + 4, y + 2), Path(p).stem, fill=(200, 0, 0))
s.save(out, quality=86)
