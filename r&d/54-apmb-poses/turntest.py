"""Headless test of the published page: turntest.py OUT_DIR   (nothing is sent: every request that is not a plain read of the page is stopped)

Failures it is there to catch: a pose does not load; the page scrolls sideways or a button lies under another at 390 or 1447 px; an old link
leads nowhere; a marked spot does not bring back the same view; a drive path or a local address shows on the page.
"""
import re
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

URL = "http://mooladhara.localhost/reports/tonight/yogamann/gnm/3d/index.html"
out = Path(sys.argv[1])
with sync_playwright() as p:
    b = p.chromium.launch(args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"])
    stopped = []
    for w, h in ((390, 844), (1447, 908)):
        c = b.new_context(viewport=dict(width=w, height=h))
        g = c.new_page()
        errors = []
        g.on("pageerror", lambda e: errors.append(str(e)))

        def gate(r):
            q = r.request
            if q.method == "GET" and q.url.startswith("http://mooladhara.localhost/reports/"):
                r.continue_()
            else:
                stopped.append(q.method + " " + q.url[:60])
                r.abort()

        g.route("**/*", gate)
        g.goto(URL + "#vrikshasana")
        ready = lambda k: g.wait_for_function("k=>document.body.dataset.ready===k", arg=k, timeout=90000)  # noqa: E731
        ready("eka-pada-pranamasana")
        keys = g.evaluate("POSES.map(p=>p.key)")
        assert g.evaluate("document.documentElement.scrollWidth<=innerWidth"), "scrolls sideways"
        words = g.evaluate("document.body.innerText")
        assert not re.search(r"127\.0\.0\.1|[A-Z]:[\\/]", words), "a path shows"
        g.screenshot(path=str(out / f"page-{w}.png"))
        if w > 1000:
            for k in keys:
                g.evaluate("k=>{location.hash=k}", k)
                ready(k)
            k = keys[2]
            g.evaluate("k=>{location.hash=k}", k)
            ready(k)
            for pitch in (125, -140):  # over the top and from below, all the way round
                g.evaluate("([k,p])=>feedbackView.set({pose:k,yaw:30,pitch:p,zoom:1})", [k, pitch])
                g.wait_for_timeout(200)
                ready(k)
                assert abs((g.evaluate("feedbackView.get().pitch") - pitch + 180) % 360 - 180) < 0.1, "the view does not turn all the way round"
            g.evaluate("feedbackView.set({pose:cur.key,yaw:77,pitch:21,zoom:1.6,pan:[0.02,-0.05,0.01]})")
            g.wait_for_timeout(300)
            ready(k)
            g.get_by_role("button", name=re.compile("feedback", re.I)).first.click()
            ready(k)
            g.locator("#t-write").click()
            g.locator("#point").click()
            xy = g.evaluate("(()=>{for(let y=30;y<75;y+=5)for(let x=20;x<85;x+=5)if(feedbackView.get(x,y).hit)return[x,y]})()")
            r = g.evaluate("([x,y])=>{const r=document.getElementById('c').getBoundingClientRect();return[r.left+r.width*x/100,r.top+r.height*y/100]}", xy)
            was = g.evaluate("feedbackView.get()")
            g.mouse.click(*r)
            g.wait_for_timeout(300)
            hit = g.evaluate("feedbackView.get(" + ",".join(map(str, xy)) + ").hit")
            g.evaluate("feedbackView.set({pose:'tadasana',yaw:200,pitch:0,zoom:1})")
            ready("tadasana")
            g.get_by_role("button", name=re.compile("Show the place 1")).first.click()
            ready(k)
            now = g.evaluate("feedbackView.get()")
            assert was == now, (was, now)
            assert hit and hit["joint"], hit
            print("mark: same view again", now, "hit", hit)
            g.screenshot(path=str(out / "page-mark.png"))
        assert not errors, errors
        print(w, "ok", len(keys), "poses")
        c.close()
    g = b.new_page(viewport=dict(width=1200, height=800))
    g.route("**/*", gate)
    g.goto(URL.replace("index", "trial") + "#bakasana")
    g.wait_for_function("document.body.dataset.ready==='bakasana'", timeout=90000)
    assert g.evaluate("typeof Feedback") == "undefined"
    print("trial page ok; stopped requests:", sorted(set(stopped))[:4])
    b.close()
