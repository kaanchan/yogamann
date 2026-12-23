"""make.ps1 and Makefile must point at sample inputs that exist (#47)."""
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
IMAGES = {".jpg", ".jpeg", ".png", ".webp"}


@pytest.mark.parametrize("name, pattern", [
    ("make.ps1", r'\$Sample\s*=\s*"([^"]+)"'),
    ("Makefile", r"SAMPLE\s*:=\s*(\S+)"),
])
def test_sample_image_exists(name, pattern):
    sample = re.search(pattern, (ROOT / name).read_text(encoding="utf-8")).group(1)
    assert (ROOT / sample.replace("\\", "/")).is_file(), sample


@pytest.mark.parametrize("name", ["make.ps1", "Makefile"])
def test_test_all_folder_has_images(name):
    folder = re.search(r"--folder\s+(\S+)", (ROOT / name).read_text(encoding="utf-8")).group(1)
    assert any(p.suffix.lower() in IMAGES for p in (ROOT / folder).iterdir() if p.is_file()), folder
