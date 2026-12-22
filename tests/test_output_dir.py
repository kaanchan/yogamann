"""make_mannequin's default output folder is the one the gallery reads (#48)."""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parent.parent / "src"


def _run(cwd, *args):
    env = {**os.environ, "PYTHONUTF8": "1", "PYTHONDONTWRITEBYTECODE": "1"}
    return subprocess.run([sys.executable, *args], cwd=cwd, env=env,
                          capture_output=True, text=True, encoding="utf-8")


def test_default_output_dir_matches_gallery(tmp_path):
    # Run copies, so the folders the scripts create land under tmp_path.
    (tmp_path / "src").mkdir()
    for name in ("make_mannequin.py", "make_gallery.py"):
        shutil.copy(SRC / name, tmp_path / "src" / name)
    worklist = tmp_path / "worklist.json"

    # --dump-only exits before the model worker is started.
    made = _run(tmp_path, "src/make_mannequin.py", "photo.jpg",
                "--dump-worklist", str(worklist), "--dump-only")
    assert made.returncode == 0, made.stderr
    out_png = Path(json.loads(worklist.read_text())[0]["output_png"])
    assert out_png.parent.resolve() == (tmp_path / "output").resolve()

    gallery = _run(tmp_path, "src/make_gallery.py")
    assert gallery.returncode == 0, gallery.stderr
