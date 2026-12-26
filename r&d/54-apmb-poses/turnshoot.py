"""Pictures of the page to turn: turnshoot.py DIR OUT.jpg POSE VIEW VIEW ... ; VIEW = name of a button or yaw,pitch[,zoom[,joint]]"""
import io, json, sys
from pathlib import Path
from PIL import Image, ImageDraw
from playwright.sync_api import sync_playwright

d, out, key, *views = sys.argv[1:]
n = 560
with sync_playwright() as p:
    b = p.chromium.launch(args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"])
    g = b.new_page(viewport=dict(width=n, height=n))
    g.on("console", lambda m: print("CONSOLE", m.type, m.text[:500]))
    g.on("pageerror", lambda e: print("ERROR", str(e)[:800]))
    g.goto(Path(d, "index.html").resolve().as_uri() + "?bare#" + key)
    g.wait_for_function("document.body.dataset.ready", timeout=90000)
    ims = []
    for v in views:
        if v[0].isdigit() or v[0] == "-":
            c = v.split(",")
            at = f"cur.P[D.joints.indexOf({json.dumps(c[3])})]" if len(c) > 3 else "cur.center"
            g.evaluate(f"turnTo({c[0]},{c[1]},fit(cur.radius)/{c[2] if len(c) > 2 else 1},{at},true)")
        else:
            g.evaluate(f"look({json.dumps(v)},true)")
        g.wait_for_function("document.body.dataset.ready", timeout=60000)
        im = Image.open(io.BytesIO(g.screenshot())).convert("RGB")
        ImageDraw.Draw(im).text((6, 6), key + " " + v, fill="black")
        ims.append(im)
    b.close()
c = min(4, len(ims))
S = Image.new("RGB", (n * c, n * -(-len(ims) // c)), "white")
for i, m in enumerate(ims):
    S.paste(m, (i % c * n, i // c * n))
S.save(out, quality=88)
