"""Frame rate of the player with the real graphics card: fps.py PAGE.html -> renderer, frames a second, longest gap (window, 20 s of play)."""
import sys
from pathlib import Path
from playwright.sync_api import sync_playwright
with sync_playwright() as p:
    for (w, h), dpr in (((1366, 768), 1), ((390, 844), 3)):
        b = p.chromium.launch(args=["--use-angle=d3d11", "--enable-gpu", "--ignore-gpu-blocklist"])
        g = b.new_page(viewport=dict(width=w, height=h), device_scale_factor=dpr)
        g.goto(Path(sys.argv[1]).resolve().as_uri()); g.wait_for_function("window.flow")
        r = g.evaluate("()=>{const c=document.createElement('canvas').getContext('webgl2'),e=c.getExtension('WEBGL_debug_renderer_info');return e?c.getParameter(e.UNMASKED_RENDERER_WEBGL):'?'}")
        g.evaluate("flow.play(true)"); g.wait_for_timeout(2000); g.evaluate("Object.assign(flow.stat,{n:0,ms:0,worst:0})"); g.wait_for_timeout(20000)
        s = g.evaluate("flow.stat"); print(f"{w}x{h} x{dpr}:", r, "|", round(1000 * s["n"] / s["ms"], 1), "frames a second, longest gap", round(s["worst"]), "ms")
        # pause stands still, space starts from there
        g.keyboard.press("Space"); a = g.evaluate("flow.t"); g.wait_for_timeout(500); c = g.evaluate("flow.t"); g.keyboard.press("Space"); g.wait_for_timeout(300); d = g.evaluate("flow.t")
        print("paused at", round(a, 3), "after half a second", round(c, 3), "then goes on from there:", 0 < d - c < 0.5)
        g.keyboard.press("Space"); g.keyboard.press("ArrowRight"); g.wait_for_timeout(1500); print("step forward ->", g.inner_text("#no"), "| back:", end=" "); g.keyboard.press("ArrowLeft"); g.wait_for_timeout(1500); print(g.inner_text("#no"))
        b.close()
