"""The local result page (own pictures only): page.py OUT_DIR DEST_DIR TIMES.jsonl"""
import json
import shutil
import sys
from pathlib import Path

from PIL import Image

out, dest, times = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
(dest / "img").mkdir(parents=True, exist_ok=True)
LOOKS = [("book", "Book line", "good", "Black line that swells on the shadow side, black shorts and black top with short cap sleeves (the book's is sleeveless), short hair, mat with stripe. Closest to the book. Every line is computed from the body; in the three worst frames of a one-frame-change test (the fast arm swing) no line drops out."),
         ("xray", "X-ray", "good", "Skeleton inside a clear body: hips, spine and knees read at once. The bones are simple shapes (no finger bones, plain ribs), not anatomy."),
         ("paper", "Layered paper", "usable", "Calm and clear. Where one leg hides the other, the two tones and the small shadow separate them only weakly."),
         ("clay", "Clay", "usable", "Good for volume and balance; least 'designed' of the six."),
         ("painted", "Painted", "usable", "A lit 3D figure with paint grain; it does not pass as hand painting."),
         ("contour", "Contour lines", "not yet", "Level lines flicker into clutter at small size and at joints.")]


def put(name):
    src = out / f"{name}.png"
    im = Image.open(src).convert("RGB")
    if name.startswith("book"):
        dst = dest / "img" / f"{name}.png"
        im.convert("L").quantize(32).save(dst, optimize=True)
    else:
        dst = dest / "img" / f"{name}.jpg"
        im.save(dst, quality=86)
    return f"img/{dst.name}"


def fig(name, cap):
    p = put(name)
    return f'<figure><a href="{p}"><img loading="lazy" src="{p}" alt="{cap}"></a><figcaption>{cap}</figcaption></figure>'


runs = [json.loads(l) for l in times.read_text().splitlines()]
rows = []
for k, title, verdict, _ in LOOKS:
    r = [x for x in runs if x["look"] == k and x["w"] == 1600]
    if not r:
        continue
    s = min((x["prepare"] + x["blender"] + x["compose"]) / x["n"] for x in r)  # the run that waited least for the card
    total = s * 242 * 12
    rows.append(f"<tr><td>{title}</td><td>{s:.1f} s</td><td>{s * 242 / 60:.0f} min</td><td>{total / 3600:.1f} h</td></tr>")
html = ["""<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>One 3D figure, many looks</title><style>
body{font:16px/1.5 system-ui,sans-serif;margin:0 auto;max-width:1200px;padding:16px;background:#fbfaf7;color:#222}
.g{display:grid;grid-template-columns:repeat(auto-fill,minmax(340px,1fr));gap:12px}
figure{margin:0;background:#fff;border:1px solid #ddd}img,video{width:100%;display:block}figcaption{padding:4px 8px;font-size:14px}
table{border-collapse:collapse}td,th{border:1px solid #ccc;padding:4px 10px;text-align:left}h2{margin-top:32px}</style>
<h1>One solved 3D figure, many looks</h1>
<p>Surya Namaskara, 12 steps, made by script from one 3D body. No picture model, no Claude per picture. Private results. Click a picture for full size.</p>"""]
film = [f for f in ("film-book.mp4",) if (out / f).exists()]
for f in film:
    shutil.copy(out / f, dest / f)
    html.append(f'<h2>The whole movement, book line</h2><video controls loop preload="metadata" src="{f}"></video>')
for step in (2, 5):
    html.append(f"<h2>Six looks, step {step}</h2><div class=g>")
    html += [fig(f"{k}-{step:02d}", f"{t}: {v}") for k, t, v, _ in LOOKS]
    html.append("</div>")
html.append("<h2>Honest judgement</h2><table><tr><th>Look</th><th>Verdict</th><th>Why</th></tr>" + "".join(
    f"<tr><td>{t}</td><td>{v}</td><td>{w}</td></tr>" for _, t, v, w in LOOKS) + "</table>")
for k, t in (("book", "Book line"), ("xray", "X-ray")):
    if all((out / f"{k}-{i:02d}.png").exists() for i in range(1, 13)):
        html.append(f"<h2>The 12 steps, {t}</h2><div class=g>" + "".join(fig(f"{k}-{i:02d}", f"Step {i}") for i in range(1, 13)) + "</div>")
html.append("<h2>Computing time (1600x1200, one graphics card GTX 1060)</h2><table><tr><th>Look</th><th>per picture</th>"
            "<th>242 practices, 1 picture each</th><th>242 practices, 12 pictures each</th></tr>" + "".join(rows) + "</table>"
            "<p>From the run that waited least for the shared graphics card, two compositing processes, Blender's start included. Solving the poses is not included. The film (1842 frames, 61 s, 1280x960) took about 39 minutes of work, 1.3 s a frame, plus waiting for the card.</p>")
html.append("""<h2>What still needs a hand</h2><ul>
<li>Poses: the other job solves them; each new practice must be solved and checked before any look is worth making.</li>
<li>Hands and feet: fingers follow the hand as one piece (no grasps or mudras), so hand pictures are not possible yet.</li>
<li>Face: eyes, brows and mouth are fixed strokes on the head; no expression, and in a side view they are tiny.</li>
<li>Book line: no motion arrows or dotted second position, no numbers or captions; the book's loose hand-drawn hair and cloth folds are only approximated.</li>
<li>One camera (side view): front or top views must be chosen per practice by a person.</li>
<li>Sign-off of every picture by a person.</li></ul>
<h2>Licence of the body model</h2>
<p>GNM (Google): the LICENSE file is Apache 2.0, and README.md says it is "suitable for both non-commercial and commercial applications". No separate terms for the body weights were found in the repository. Pictures made with it may be published and sold on that basis; this is a reading of the licence, not legal advice.</p>""")
(dest / "index.html").write_text("\n".join(html), encoding="utf-8")
size = sum(f.stat().st_size for f in dest.rglob("*") if f.is_file())
print(dest / "index.html", f"{size / 1e6:.1f} MB")
