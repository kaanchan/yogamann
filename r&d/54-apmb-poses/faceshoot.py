"""Pictures of the face page: faceshoot.py OUT.jpg GAZE,LID,MOUTH,YAW,ZOOM ... (zoom over 2 = the eyes near)"""
import io, json, sys
from PIL import Image, ImageDraw
from playwright.sync_api import sync_playwright
out, *vs = sys.argv[1:]
with sync_playwright() as p:
    b = p.chromium.launch(args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"])
    g = b.new_page(viewport=dict(width=480, height=480))
    for w in ("console", "pageerror"):
        g.on(w, lambda m: print(w, str(getattr(m, "text", m))[:300]))
    g.goto("http://mooladhara.localhost/reports/tonight/yogamann/gnm/face/index.html?bare&feedback=off")
    ims = []
    for v in vs:
        a, l, m, y, z = v.split(",")
        g.wait_for_function("document.body.dataset.ready", timeout=60000)
        near = float(z) > 2
        g.evaluate(f"feedbackView.set({{gaze:'{a}',lid:{l},mouth:'{m}',yaw:{y},pitch:0,zoom:{z},at:{'[0,A.eye[0][1],A.eye[0][2]]' if near else 'HOME'}}})")
        g.wait_for_function("document.body.dataset.ready", timeout=60000)
        im = Image.open(io.BytesIO(g.screenshot())).convert("RGB")
        if near:
            im = im.crop((0, 120, 480, 360))
        ImageDraw.Draw(im).text((5, 5), v, fill="black")
        ims.append(im)
    b.close()
x = y = h = 0
S = Image.new("RGB", (1920, 3000), "white")
for m in ims:
    if x + m.width > 1920:
        x, y, h = 0, y + h, 0
    S.paste(m, (x, y)); x += m.width; h = max(h, m.height)
S.crop((0, 0, 1920, y + h)).save(out, quality=88)
