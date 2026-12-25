"""The player page as a plain video file: video.py PAGE.html OUT.mp4 [SIZE]. Step names and breath, no book text.

Pictures go straight into ffmpeg; the finished file replaces the old one only at the end. Prints one line in 200 pictures."""
import subprocess, sys, time
from pathlib import Path
from playwright.sync_api import sync_playwright

page, out, n = Path(sys.argv[1]).resolve(), Path(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else 1080
part = out.with_suffix(".part.mp4")
with sync_playwright() as p:
    b = p.chromium.launch(args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"])
    g = b.new_page(viewport=dict(width=n, height=n))
    g.goto(page.as_uri() + "?video")
    g.wait_for_function("window.flow")
    total = round(g.evaluate("flow.DUR") * 30)
    f = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "image2pipe", "-framerate", "30", "-c:v", "mjpeg", "-i", "-", "-threads", "2", "-c:v", "libx264", "-crf", "19",
                          "-preset", "medium", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(part)], stdin=subprocess.PIPE)  # fmt: skip
    t0 = time.time()
    for i in range(total):
        g.evaluate("t=>flow.at(t)", i / 30)
        f.stdin.write(g.screenshot(type="jpeg", quality=96))
        if i % 200 == 0:
            print(i, "of", total, round(time.time() - t0), "s", flush=True)
    f.stdin.close()
    f.wait()
    b.close()
part.replace(out)
print("DONE", out, round(out.stat().st_size / 1e6, 1), "MB", flush=True)
