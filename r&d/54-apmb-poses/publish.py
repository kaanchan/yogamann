"""Puts the finished poses on the private page: publish.py POSE ...   (laptop)

First time: the old page stays beside it as trial.html, without the feedback panel. Then page, panel (module 1545) and one question per pose.
"""
import json
import subprocess
import sys
from pathlib import Path

import turnpage
from asanas import PAGE, QUESTIONS

HUB = Path("C:/Users/kaanchan/Projects/GitHub/repos/kaanchan/mooladhara")
OUT = HUB / "reports/tonight/yogamann/gnm/3d"
MODULE = HUB / ".claude/worktrees/1545-built-in/skills/feedback-module/module.py"
STILL = turnpage.DATA / "work/still"

if __name__ == "__main__":
    poses = [k for k in PAGE if k in sys.argv[1:]]
    trial = OUT / "trial.html"
    if not trial.exists():
        old = (OUT / "index.html").read_bytes()
        assert b"POSES=[" in old, "this is not the trial page"
        trial.write_bytes(old)
        subprocess.run([sys.executable, str(MODULE), "strip", str(trial)], check=True)
    turnpage.main(STILL, OUT, *poses)
    names = {k: k for k in poses}
    q = [dict(id=f"q-{k}", ask=QUESTIONS[k][0], why=QUESTIONS[k][1], options=QUESTIONS[k][2], recommend=QUESTIONS[k][3], links=[["Show the figure", f"#{names[k]}"]]) for k in poses if k in QUESTIONS]
    opt = dict(title="Asanas of the book, to turn", questions=q, where="Claude's inbox on this computer", sink=True)
    subprocess.run([sys.executable, str(MODULE), "embed", str(OUT / "index.html"), "--page", "review-poses-3d", "--options", json.dumps(opt)], check=True)
    t = (OUT / "index.html").read_text(encoding="utf8")
    assert "127.0.0.1" not in t.split("/*! feedback-module")[0] and "D:/" not in t.split("/*! feedback-module")[0]
