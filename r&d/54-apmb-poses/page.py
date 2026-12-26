"""Private review page for KA -> index.html (works from the disk). Run after collect.sh has copied the files.

    python page.py D:/projects-data/yogamann/apmb-poses
"""
from __future__ import annotations

import html
import json
import sys
from pathlib import Path

REASON = {"contact": "a hand or foot does not reach its place", "floor": "body through or above the floor", "balance": "would fall over",
          "limb through body": "a limb goes through the body", "joint limit": "beyond the joint limits", "too fast": "movement jumps",
          "contact slides": "a resting hand or foot slides", "hover": "body floats during the movement", "no steps read": "no steps could be read from the instruction"}  # fmt: skip


def status(p, rec, seq, jl, jh):
    """-> (class, still ok, clip ok, reasons). A still passes on the code score AND a judge (Haiku where asked, else the local one)."""
    if not rec or not rec["panels"]:
        return ("no body pose", False, False, ["no picture" if not p["pics"] else "picture shows only a hand, foot or head"])
    if not seq:
        return ("body pose", False, False, ["not computed yet"])
    f = rec["panels"][seq["panel"]]["pic"]
    why = [REASON.get(b, b) for b in f["bad"]]
    if f["joints"] < 0.75:
        why.append("joints do not match the picture")
    v = jh or jl
    if not v:
        why.append("no judge yet")
    elif not v["ok"]:
        parts = [k for k in ("legs", "arms", "trunk", "head") if v["v"][k] == "wrong"]
        why.append(("Haiku" if jh else "local judge") + " says no" + (": " + ", ".join(parts) if parts else ""))
    still = not why
    cw = [REASON.get(b, b) for b in seq["bad"]]
    return ("body pose", still, still and not cw, why + [f"movement: {w}" for w in cw])


def load_judge(f: Path, tags):
    out = {}
    if f.exists():
        for r in map(json.loads, f.read_text(encoding="utf-8").splitlines()):
            if not r["wrong"] and tags.get(r["order"], "r1") == r["tag"]:
                out[r["order"]] = r
    return out


def collect(root: Path):
    L = json.load(open(root / "practices.json", encoding="utf-8"))
    work = {int(f.stem): json.loads(f.read_text()) for f in (root / "work").glob("???.json")}
    seq = {int(f.stem): json.loads(f.read_text()) for f in (root / "seq").glob("???.json")}
    tags = {o: s.get("tag", "r1") for o, s in seq.items()}
    jl, jh = load_judge(root / "judge-local.jsonl", tags), load_judge(root / "judge-haiku.jsonl", tags)
    rows = []
    for p in L:
        o = p["order"]
        cls, s, c, why = status(p, work.get(o), seq.get(o), jl.get(o), jh.get(o))
        clip = (root / f"clips/{o:03d}.mp4").exists()
        rows.append(dict(o=o, id=p["id"], name=p["name"].title(), cls=cls, still=s, clip=c and clip, why=why + (["movement clip not rendered yet"] if c and not clip else []),
                         rec=work.get(o), seq=seq.get(o), jl=jl.get(o), jh=jh.get(o), has_still=(root / f"stills/{o:03d}.jpg").exists(), has_clip=clip))  # fmt: skip
    return rows


CSS = """body{font:16px/1.45 system-ui,sans-serif;margin:0;background:#f5f4f1;color:#222}header{position:sticky;top:0;background:#fffffff0;
border-bottom:1px solid #ccc;padding:10px 18px;z-index:5}h1{font-size:20px;margin:0 0 6px}.n b{font-size:22px}.n span{margin-right:22px;white-space:nowrap}main{max-width:1240px;margin:0 auto;padding:12px}
.p{background:#fff;border:1px solid #ddd;border-radius:8px;margin:12px 0;padding:12px}.p h2{font-size:17px;margin:0 0 8px}.g{display:grid;grid-template-columns:repeat(3,1fr);gap:10px}
.g figure{margin:0}.g img,.g video{width:100%;height:300px;object-fit:contain;background:#fff;border:1px solid #eee}figcaption{font-size:14px;color:#555}.t{display:inline-block;border-radius:4px;padding:1px 8px;font-size:14px;margin-left:8px;font-weight:400}
.y{background:#d8efd9;color:#155d22}.w{background:#fbe3d6;color:#8a3410}.x{background:#eee;color:#555}.v{margin-top:8px}.v button,.ex{font:inherit;padding:5px 14px;margin-right:6px;border:1px solid #999;border-radius:6px;background:#fff;cursor:pointer}
.v button.on{background:#264f78;color:#fff}.v input{font:inherit;width:46%;padding:4px}.s{font-size:15px;color:#444;margin-top:6px}select{font:inherit;padding:4px 8px}@media(max-width:800px){.g{grid-template-columns:1fr}header{position:static}}"""

JS = """const K='apmb-poses-54';let S={};try{S=JSON.parse(localStorage.getItem(K)||'{}')}catch(e){}
function save(){try{localStorage.setItem(K,JSON.stringify(S))}catch(e){}n()}
function n(){document.getElementById('done').textContent=Object.values(S).filter(x=>x.vote).length}
document.querySelectorAll('.p').forEach(p=>{const o=p.dataset.o;const st=()=>S[o]||(S[o]={});
p.querySelectorAll('button').forEach(b=>{if((S[o]||{}).vote===b.dataset.v)b.classList.add('on');b.onclick=()=>{const was=st().vote===b.dataset.v;st().vote=was?'':b.dataset.v;
p.querySelectorAll('button').forEach(c=>c.classList.toggle('on',!was&&c===b));save()}});
const i=p.querySelector('input');if(i){i.value=(S[o]||{}).note||'';i.oninput=()=>{st().note=i.value;save()}}});
document.getElementById('f').onchange=e=>{const v=e.target.value;document.querySelectorAll('.p').forEach(p=>p.hidden=v&&!p.dataset.c.split(' ').includes(v))};
document.getElementById('ex').onclick=()=>{const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([JSON.stringify({page:K,votes:S},null,1)],{type:'application/json'}));a.download='apmb-poses-votes.json';a.click()};
const io=new IntersectionObserver(es=>es.forEach(e=>{const v=e.target;if(e.isIntersecting){if(!v.src)v.src=v.dataset.src;v.play().catch(()=>{})}else v.pause()}),{rootMargin:'200px'});
document.querySelectorAll('video').forEach(v=>io.observe(v));n()"""


def card(r):
    e = html.escape
    cls = " ".join(k for k, v in (("still", r["still"]), ("clip", r["clip"]), ("not", r["cls"] == "body pose" and not r["still"]), ("none", r["cls"] != "body pose")) if v)
    if r["cls"] != "body pose":
        return f'<section class="p" data-o="{r["o"]}" data-c="{cls}"><h2>{r["o"]}. {e(r["name"])} <span class="t x">no body pose: {e(r["why"][0])}</span></h2></section>'
    tags = "".join(f'<span class="t {"y" if r[k] else "w"}">{n} {"passed" if r[k] else "not yet"}</span>' for k, n in (("still", "still"), ("clip", "movement")))
    f3 = f"{r['o']:03d}"
    k = r["seq"]["panel"] if r["seq"] else next(iter(r["rec"]["panels"]))
    f, t = r["rec"]["panels"][k]["pic"], r["rec"]["panels"][k]["text"]
    g = [f'<figure><img loading="lazy" src="panels/{k}.png" alt="book picture"><figcaption>Book picture</figcaption></figure>']
    g.append(f'<figure><img loading="lazy" src="stills/{f3}.jpg" alt="still"><figcaption>Still</figcaption></figure>' if r["has_still"] else "<figure><figcaption>No still yet</figcaption></figure>")
    g.append(f'<figure><video data-src="clips/{f3}.mp4" loop muted playsinline controls></video><figcaption>Movement from the instruction, with breath mark</figcaption></figure>' if r["has_clip"] else "<figure><figcaption>No movement clip</figcaption></figure>")
    j = " · ".join(f"{n} {x['v']['match']}/10{'' if x['ok'] else ' (no)'}" for n, x in (("local judge", r["jl"]), ("Haiku", r["jh"])) if x)
    s = f"Joints on the picture: {f['joints'] * 100:.0f} % (from the text alone {(t or {'joints': 0})['joints'] * 100:.0f} %) · {j or 'no judge yet'}"
    if r["why"]:
        s += "<br><b>Missing:</b> " + e("; ".join(r["why"]))
    return (f'<section class="p" data-o="{r["o"]}" data-c="{cls}"><h2>{r["o"]}. {e(r["name"])}{tags}</h2><div class="g">{"".join(g)}</div><div class="s">{s}</div>'
            f'<div class="v"><button data-v="yes">Yes</button><button data-v="wrong">Wrong</button><input placeholder="Note" aria-label="Note"></div></section>')  # fmt: skip


def main(root: Path):
    rows = collect(root)
    body = [r for r in rows if r["cls"] == "body pose"]
    c = dict(practices=len(rows), body=len(body), stills=sum(r["still"] for r in rows), clips=sum(r["clip"] for r in rows))
    c["not"] = c["body"] - c["stills"]
    head = f"""<header><h1>APMB poses as stills and movements</h1><div class="n"><span><b>{c['practices']}</b> practices</span><span><b>{c['body']}</b> with a body pose</span>
<span><b>{c['stills']}</b> stills passed</span><span><b>{c['clips']}</b> movements passed</span><span><b>{c['not']}</b> not yet</span><span><b id="done">0</b> voted by you</span>
<select id="f" aria-label="Show"><option value="">Show all</option><option value="still">Stills passed</option><option value="clip">Movements passed</option><option value="not">Not yet</option><option value="none">No body pose</option></select>
<button class="ex" id="ex">Save my votes</button></div></header>"""
    if (root / "surya-namaskara.html").exists():
        head += '<p style="margin:14px 18px;font-size:18px"><a href="surya-namaskara.html"><b>Surya Namaskara as one movement</b></a>: 12 steps, to play, pause and turn'
        head += (' · <a href="surya-namaskara.mp4">video file</a>' if (root / "surya-namaskara.mp4").exists() else "") + "</p>"
    out = f'<!DOCTYPE html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>APMB poses</title><style>{CSS}</style>{head}<main>{"".join(card(r) for r in rows)}</main><script>{JS}</script></html>'
    tmp = root / "index.html.part"
    tmp.write_text(out, encoding="utf-8")
    tmp.replace(root / "index.html")
    (root / "counts.json").write_text(json.dumps(c))
    why = {}
    for r in body:
        for w in {x.split(":")[0] if "says no" in x else x for x in r["why"]}:
            why[w] = why.get(w, 0) + 1
    print(c, sorted(why.items(), key=lambda t: -t[1])[:12])


if __name__ == "__main__":
    main(Path(sys.argv[1]))
