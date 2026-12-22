# output/ — Local Development Output

**Last updated: 2026-12-22**

---

This directory is where the HTML gallery (`src/make_gallery.py`) looks for local test renders.
`src/make_mannequin.py` writes to `out/` by default, so pass `--output-dir output` to put renders here.
It is **gitignored** (except this README) — nothing here is committed to the repository.

## What goes here

| File pattern | Written by | Represents |
|---|---|---|
| `*.png` | `src/make_mannequin.py` | Mannequin renders, pose masks, contact sheets for local test runs |
| `*.metrics.json` | `src/make_mannequin.py` | Per-render metadata (seed, steps, profile, timing) |
| `*-controlnet.json` | `src/make_mannequin.py` | Provenance sidecar (keypoint list may be empty) |
| `index.html` | `src/make_gallery.py` | Browser gallery built from the PNGs in this directory |

## How it is populated

**Single test run** (via `make.ps1` or `make`):
```powershell
python src/make_mannequin.py input/reference/yoga-pose-sample-4.jpg --profile yoga_asana --output-dir output
```

`.\make.ps1` and `.\make.ps1 -Target test-all` still use the old sample paths under `input/`
(see the known mismatch in the root README).

**Gallery rebuild** (reads existing PNGs, writes `index.html`):
```powershell
.\make.ps1 -Target gallery
```

## Notes

- For full library batch runs, output goes to `D:\Temp\yogamann-output` (set via
  `-OutputRoot` in `scripts/batch.ps1`) — not this directory.
- The `output/` directory is created automatically on first run if it doesn't exist.
- Contents can be safely deleted at any time; re-run the pipeline to regenerate.
