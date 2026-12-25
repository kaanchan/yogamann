"""Pictures of the player page: shoot.py PAGE.html OUT.jpg [--size WxH] [--turn YAW,PITCH] [--each DIR] T T ... (seconds), one sheet."""
import io, sys
from pathlib import Path
from PIL import Image
from playwright.sync_api import sync_playwright

a = sys.argv[1:]
opt = {}
for k in ("--size", "--turn", "--mode", "--cols", "--each"):
    if k in a:
        i = a.index(k); opt[k] = a[i + 1]; del a[i:i + 2]
w, h = map(int, opt.get("--size", "760x700").split("x"))
with sync_playwright() as p:
    b = p.chromium.launch(args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"])
    g = b.new_page(viewport=dict(width=w, height=h))
    g.on("console", lambda m: print("CONSOLE", m.type, m.text[:500]))
    g.on("pageerror", lambda e: print("ERROR", str(e)[:800]))
    g.goto(Path(a[0]).resolve().as_uri() + "?" + opt.get("--mode", "video"))
    g.wait_for_function("window.flow", timeout=60000)
    if "--turn" in opt:
        g.evaluate("([y,p])=>flow.turn(y,p)", [float(x) for x in opt["--turn"].split(",")])
    ims = []
    for t in a[2:]:
        x = g.evaluate("i=>(flow.steps[i-1].start+flow.steps[i-1].end)/2", int(t[1:])) if t[0] == "s" else float(t)
        g.evaluate("t=>flow.at(t)", x)
        ims.append(Image.open(io.BytesIO(g.screenshot())).convert("RGB"))
    b.close()
if "--each" in opt:  # one file per picture: DIR/01.jpg ...
    Path(opt["--each"]).mkdir(parents=True, exist_ok=True)
    for i, m in enumerate(ims):
        m.save(Path(opt["--each"]) / f"{i + 1:02d}.jpg", quality=84)
c = min(int(opt.get("--cols", 4)), len(ims))
S = Image.new("RGB", (w * c, h * -(-len(ims) // c)), "white")
for i, m in enumerate(ims):
    S.paste(m, (i % c * w, i // c * h))
if S.width > 2000:
    S = S.resize((2000, S.height * 2000 // S.width), Image.LANCZOS)
S.save(a[1], quality=88)
