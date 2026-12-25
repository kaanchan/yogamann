"""Builds the result page D:/projects-data/yogamann/gnm/index.html with its own img/ folder. Numbers come from the
result files, never typed; verdict.json holds what a person judged by looking."""
import html
import json
import shutil
import statistics
from pathlib import Path

from PIL import Image, ImageDraw

from gallery import CLOSE, SHAPES
from studio import PAGE, WORK

HERE = Path(__file__).resolve().parent
IMG = PAGE / "img"
LIMBS = [(5, 7), (7, 9), (6, 8), (8, 10), (5, 6), (11, 12), (5, 11), (6, 12), (11, 13), (13, 15), (12, 14), (14, 16),
         (15, 19), (15, 17), (16, 22), (16, 20), (0, 1), (0, 2), (1, 3), (2, 4)]  # fmt: skip
LEFT = {1, 3, 5, 7, 9, 11, 13, 15, 17, 18, 19}


def load(name, default=None):
    p = WORK / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else default


def pic(src, name, longest=900, crop=None):
    """Copy a picture into the page folder as JPEG; returns its relative address."""
    im = Image.open(src).convert("RGB")
    if crop:
        im = im.crop(crop)
    im.thumbnail((longest, longest))
    im.save(IMG / f"{name}.jpg", quality=86)
    return f"img/{name}.jpg"


def fig(src, caption, cls="", alt=None):
    alt = html.escape(alt or caption, quote=True)
    return f'<figure class="{cls}"><a href="{src}"><img src="{src}" alt="{alt}" loading="lazy"></a><figcaption>{caption}</figcaption></figure>'


def points_picture(name, reading):
    im = Image.open(WORK / f"photo_{name}.png").convert("RGB")
    im = Image.blend(im, Image.new("RGB", im.size, "black"), 0.35)
    g, p, c = ImageDraw.Draw(im), reading["points"], reading["conf"]
    w = max(3, max(im.size) // 170)
    for a, b in LIMBS:
        if min(c[a], c[b]) > 0.3:
            col = "#4cc9f0" if a in LEFT and b in LEFT else "#ffa62b" if a not in LEFT and b not in LEFT else "#d9f99d"
            g.line([*p[a], *p[b]], fill=col, width=w)
    for k in range(23):
        if c[k] > 0.3:
            g.ellipse([p[k][0] - w, p[k][1] - w, p[k][0] + w, p[k][1] + w], fill="white")
    im.save(WORK / f"points_{name}.png")
    return WORK / f"points_{name}.png"


def main():
    IMG.mkdir(parents=True, exist_ok=True)
    poses, fits, said, labels = load("poses.json"), load("fits.json"), load("described.json"), json.loads((HERE / "labels.json").read_text(encoding="utf-8"))
    points, vol, shapes, cmp_ = load("points.json"), load("volume.json"), load("shapes.json"), load("compare.json", {})
    verdict = json.loads((HERE / "verdict.json").read_text(encoding="utf-8"))
    tests = {}
    for i in "123":
        tests.update(load(f"selftest_on{i}.json", {}) if not (WORK / "selftest_final.json").exists() else {})
    tests = load("selftest_final.json", tests)
    d3 = sorted(t["joint3d_share"] for t in tests.values())
    mean3, median3, bad3 = sum(d3) / len(d3), statistics.median(d3), sum(v > 6 for v in d3)
    cm3 = sum(t["joint3d_cm"] for t in tests.values()) / len(tests)
    photos = [n for n in fits if labels[n]["source"] == "photo"]
    others = [n for n in fits if n not in photos]

    def mean(names, key):
        return sum(fits[n][key] for n in names) / len(names)

    named = [n for n in fits if labels[n]["name"] != "unknown"]
    right = [n for n in named if said[n]["check"]["name_right"]]
    wrong = [n for n in fits if said[n]["name"] not in ("unknown", labels[n]["name"])]
    facts = [v for n in fits for v in said[n]["check"]["facts_right"].values()]

    # --- pose gallery
    gallery = ""
    for level, title in (("easy", "Easy"), ("medium", "Middle"), ("hard", "Hard")):
        cells = ""
        for n, p in poses.items():
            if p["level"] != level:
                continue
            note = verdict["poses"].get(n, "")
            a, b = (pic(WORK / f"final_{p['key']}_{v}.png", f"pose-{p['key']}-{v}", 800) for v in "ab")
            cells += (f'<div class="pose"><div class="pair">{fig(a, "", alt=n)}{fig(b, "", alt=n + ", second view")}</div>'
                      f'<h4>{html.escape(n)}</h4><p>{note} <a href="3d/index.html#{p['key']}">Turn it</a> <span class="m">Volume {vol[n][1]:+.1f}%</span></p></div>')  # fmt: skip
        gallery += f"<h3>{title}</h3><div class='grid poses'>{cells}</div>"
    close = ""
    for n, v in CLOSE.items():
        for k, c in enumerate(v):
            a, b = (pic(WORK / f"close_{poses[n]['key']}_{k}_{w}.png", f"close-{poses[n]['key']}-{k}-{w}", 600) for w in ("raw", "new"))
            close += (f"<div class='pose'><div class='pair'>{fig(a, "Google's body in our pose", alt=c[0] + ', raw model')}{fig(b, 'With our corrections', alt=c[0] + ', corrected')}</div>"
                      f"<p><b>{c[0]}.</b> {verdict['close'][n]}</p></div>")  # fmt: skip
    worst = max(vol, key=lambda n: abs(vol[n][0]))

    # --- photos
    def row(n):
        f, d, lab = fits[n], said[n], labels[n]
        reading = next(r for r in points[n]["readings"] if r["turn"] == f["turn"])
        cells = (fig(pic(WORK / f"photo_{n}.png", f"{n}-photo"), "Picture") + fig(pic(points_picture(n, reading), f"{n}-points"), "2D points found")
                 + fig(pic(WORK / f"fit_{n}_overlay.png", f"{n}-overlay"), "Body laid over it")
                 + fig(pic(WORK / f"fit_{n}_side.png", f"{n}-side"), "The same body from the side"))  # fmt: skip
        ok = d["check"]["facts_right"]
        words = {"left_knee": "left knee", "right_knee": "right knee", "spine": "spine", "support": "what carries the body"}
        miss = [words[k] for k, v in ok.items() if not v]
        name_line = ("<b class='good'>Name right</b>" if d["check"]["name_right"] and lab["name"] != "unknown" else
                     "<b class='good'>Rightly says it does not know</b>" if d["check"]["name_right"] else "<b class='bad'>Name not found</b>")  # fmt: skip
        return (f"<section class='photo' id='{n}'><h3>{html.escape(lab['name'] if lab['name'] != 'unknown' else 'No named pose')} "
                f"<small>{lab['source']}</small></h3><div class='four'>{cells}</div><div class='two'><div><p>{verdict['pictures'][n]}</p>"
                f"<p class='m'>Off by {f['body_px']} px on average, worst joint {f['body_px_worst']} px: {f['body_share']}% of body height. "
                f"{'Picture read upright.' if f['turn'] == 0 else 'Best read with the picture turned ' + str(f['turn']) + '°.'}</p></div>"
                f"<div class='said'><p>{name_line} (says: {html.escape(d['name'])}). "
                f"{'All four checked facts are right.' if not miss else 'Wrong about: ' + ', '.join(miss) + '.'}</p>"
                f"<details><summary>What the describer writes</summary><p>{' '.join(html.escape(t) for t in d['text'])}</p></details></div></div></section>")  # fmt: skip

    rows1, rows2 = "".join(row(n) for n in photos), "".join(row(n) for n in others)

    # --- known-pose test
    byname = {}
    for t in tests.values():
        byname.setdefault(t["pose"], []).append(t)
    table = "".join(f"<tr><td>{html.escape(n)}</td>" + "".join(
        f"<td class='{'bad' if t['joint3d_share'] > 6 else ''}'>{t['joint3d_cm']:.0f} cm ({t['joint3d_share']}%)</td>" for t in sorted(v, key=lambda t: t["yaw"]))
        + f"<td>{sum(t['share'] for t in v) / len(v):.1f}%</td></tr>" for n, v in byname.items())  # fmt: skip

    # --- films, machines
    films = ""
    for src, cap in (("turn_virabhadrasana-2.mp4", "Virabhadrasana 2"), ("turn_padmasana.mp4", "Padmasana"), ("turn_natarajasana.mp4", "Natarajasana")):
        if (WORK / src).exists():
            shutil.copy(WORK / src, IMG / src)
            films += f"<figure><video src='img/{src}' controls loop muted playsinline preload='metadata'></video><figcaption>{cap}</figcaption></figure>"
    glide = ""
    if (WORK / "glide.mp4").exists():
        shutil.copy(WORK / "glide.mp4", IMG / "glide.mp4")
        glide = "<figure class='glide'><video src='img/glide.mp4' controls loop muted playsinline preload='metadata'></video><figcaption>Standing, dancing Shiva, Natarajasana and back. The joint angles are blended; we added a small lift of the free leg by hand so that the standing foot stays down.</figcaption></figure>"
    machines = "<p>The laptop's picture was not made: its graphics card was taken all night.</p>"
    if {"msi", "laptop"} <= set(cmp_):
        t = {w: sum(cmp_[w]["per_picture_s"].values()) / 3 for w in ("msi", "laptop")}
        pics = "".join(fig(pic(WORK / f"cmp_{w}_{k}.png", f"cmp-{w}-{k}", 700), f"{'MSI' if w == 'msi' else 'Laptop'}: {cmp_[w]['per_picture_s'][k.split('_')[-1]]:.0f} s")
                       for k in ("virabhadrasana-2", "padmasana", "natarajasana") for w in ("msi", "laptop"))  # fmt: skip
        diff = max(cmp_["difference_of_255"].values())
        machines = (f"<p>Same picture on both: the average colour difference is at most {diff} of 255. Laptop {t['laptop']:.1f} s per picture (RTX 5080, "
                    f"{cmp_['laptop']['report'][0].title()}), MSI {t['msi']:.1f} s (GTX 1060, {cmp_['msi']['report'][0].title()}), 1000 × 1000 at 128 samples. "
                    f"{verdict['machines']}</p><div class='grid six'>{pics}</div>")  # fmt: skip
    if (WORK / "gnm_natarajasana.glb").exists():
        shutil.copy(WORK / "gnm_natarajasana.glb", PAGE / "gnm_natarajasana.glb")
    hero = "".join(fig(f"img/pose-{k}-{v}.jpg", "", alt=k) for k, v in (("natarajasana", "a"), ("virabhadrasana-2", "a"), ("padmasana", "a"), ("ananda-tandava", "a")))
    shape_line = "; ".join(f"{t}: {shapes[t]['height_m']} m, {shapes[t]['volume_l']:.0f} l" for t, *_ in SHAPES)
    s1, s2 = pic(WORK / "shapes_tadasana.png", "shapes-standing", 1600), pic(WORK / "shapes_virabhadrasana-2.png", "shapes-warrior", 1600)
    verdicts = "".join(f"<div class='v {v['tone']}'><h3>{v['q']}</h3><p class='ans'>{v['a']}</p><p>{v['why']}</p></div>" for v in verdict["questions"])
    fill = dict(photo_px=f"{mean(photos, 'body_px'):.1f}", photo_share=f"{mean(photos, 'body_share'):.2f}", other_px=f"{mean(others, 'body_px'):.1f}",
                other_share=f"{mean(others, 'body_share'):.2f}", mean3=f"{mean3:.1f}", median3=f"{median3:.1f}", cm3=f"{cm3:.0f}", bad3=bad3, n3=len(d3),
                named=len(named), right=len(right), wrong=len(wrong), pics=len(fits), facts_ok=sum(facts), facts=len(facts), nposes=len(poses),
                worst=worst, worst_raw=f"{vol[worst][0]:+.1f}", worst_new=f"{vol[worst][1]:+.1f}")  # fmt: skip
    page = (HERE / "page.html").read_text(encoding="utf-8")
    for k, v in dict(HERO=hero, VERDICTS=verdicts, GALLERY=gallery, CLOSE=close, PHOTOS=rows1, OTHERS=rows2, TABLE=table, FILMS=films, GLIDE=glide,
                     MACHINES=machines, SHAPES=fig(s1, shape_line, "wide", "Eight body shapes standing") + fig(s2, "One set of joint angles on three bodies.", "wide")).items():  # fmt: skip
        page = page.replace(f"@@{k}@@", v)
    for k, v in fill.items():
        page = page.replace(f"[[{k}]]", str(v))
    assert "@@" not in page and "[[" not in page, "unfilled place in the page"
    (PAGE / "index.html").write_text(page, encoding="utf-8")
    size = sum(f.stat().st_size for f in PAGE.rglob("*") if f.is_file()) / 1e6
    print(PAGE / "index.html", f"{size:.1f} MB", fill)


if __name__ == "__main__":
    main()
