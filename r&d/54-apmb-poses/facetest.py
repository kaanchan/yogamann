"""Headless test of the face page: facetest.py OUT_DIR. Nothing is sent. Catches: sideways scroll, a dead button or slider, lids that show the eye when closed, a mark that does not bring the same view back."""
import io, re, sys
from pathlib import Path
from PIL import Image
from playwright.sync_api import sync_playwright
URL, out = "http://mooladhara.localhost/reports/tonight/yogamann/gnm/face/index.html", Path(sys.argv[1])
with sync_playwright() as p:
    b = p.chromium.launch(args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"])
    for w, h in ((390, 844), (1447, 908)):
        g, err = b.new_page(viewport=dict(width=w, height=h)), []
        g.on("pageerror", lambda e: err.append(str(e)))
        g.route("**/*", lambda r: r.continue_() if r.request.method == "GET" and r.request.url.startswith("http://mooladhara.localhost/reports/") else r.abort())
        ready = lambda: g.wait_for_function("document.body.dataset.ready", timeout=60000)  # noqa: E731
        g.goto(URL); ready()
        assert g.evaluate("document.documentElement.scrollWidth<=innerWidth"), "scrolls sideways"
        assert not re.search(r"127\.0\.0\.1|[A-Z]:[\\/]", g.evaluate("document.body.innerText"))
        g.screenshot(path=str(out / f"page-{w}.png"))
        if w > 1000:
            for name, key, val in (("Tip of the nose", "gaze", "nose"), ("Closed", "lid", 1), ("Open", "lid", 0), ("Soft smile", "mouth", "smile"), ("Neutral", "mouth", "neutral"), ("Ahead", "gaze", "ahead")):
                g.get_by_role("button", name=name, exact=True).click(); ready()
                assert g.evaluate("feedbackView.get()")[key] == val, name
                if name in ("Closed", "Open"):
                    im = Image.open(io.BytesIO(g.locator("#c").screenshot())).convert("RGB")
                    white = sum(1 for x in im.crop((int(im.width * 0.38), int(im.height * 0.35), int(im.width * 0.62), int(im.height * 0.52))).get_flattened_data() if min(x) > 200 and x[0] - x[2] < 30)
                    print(name, "white of the eye, pixels:", white)
                    assert (white == 0) == (name == "Closed")
            g.locator("#lid").fill("30"); ready()
            assert g.evaluate("feedbackView.get().lid") == 0.3
            g.evaluate("feedbackView.set({gaze:'left',lid:.2,mouth:'smile',yaw:25,pitch:5,zoom:1.4,at:HOME})"); ready()
            g.get_by_role("button", name=re.compile("feedback", re.I)).first.click(); ready()
            g.locator("#t-write").click(); g.locator("#point").click()
            was, r = g.evaluate("feedbackView.get()"), g.evaluate("(()=>{const r=document.getElementById('c').getBoundingClientRect();return[r.left+r.width/2,r.top+r.height/2]})()")
            g.mouse.click(*r); g.wait_for_timeout(300)
            g.evaluate("feedbackView.set({gaze:'up',lid:1,mouth:'tongue',yaw:-60,pitch:0,zoom:1,at:HOME})"); ready()
            g.get_by_role("button", name=re.compile("Show the place 1")).first.click(); ready()
            now = g.evaluate("feedbackView.get()")
            assert now == was, (was, now)
            print("mark brings the same view back", now, g.evaluate("feedbackView.get(50,50).hit"))
        assert not err, err
        print(w, "ok"); g.close()
    b.close()
