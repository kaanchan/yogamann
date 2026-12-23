"""multi-batch.ps1 must run the repo-root make.ps1 to ingest (#49)."""
import shutil
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "multi-batch.ps1"


@pytest.mark.skipif(shutil.which("pwsh") is None, reason="pwsh not installed")
def test_ingest_runs_root_make_script(tmp_path):
    (tmp_path / "scripts").mkdir()
    shutil.copy(SCRIPT, tmp_path / "scripts" / SCRIPT.name)
    # Stubs: no images are processed and nothing is ingested.
    (tmp_path / "scripts" / "batch.ps1").write_text("exit 0\n")
    (tmp_path / "make.ps1").write_text(
        "param($Target, $OutputRoot, $LogLevel)\n"
        "Set-Content (Join-Path $PSScriptRoot 'called.txt') $Target\n")

    run = subprocess.run(
        ["pwsh", "-NoProfile", "-File", str(tmp_path / "scripts" / SCRIPT.name),
         "-OutputRoot", str(tmp_path / "out")],
        cwd=tmp_path, capture_output=True, timeout=60)

    marker = tmp_path / "called.txt"
    assert marker.exists(), run.stderr.decode(errors="replace")
    assert marker.read_text().strip() == "ingest"
