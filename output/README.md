# output/ — Local Development Output

**Last updated: 2026-12-22**

---

This directory is where the HTML gallery (`src/make_gallery.py`) looks for local test renders.
`src/make_mannequin.py` writes here by default.
It is **gitignored** (except this README) — nothing here is committed to the repository.

## What goes here

| File pattern | Written by | Represents |
|---|---|---|
| `*.png` | `src/sd_make.py`, `src/extract_pose.py`, `src/create_contact_sheet.py` | Mannequin renders, pose masks, contact sheets for local test runs |
| `*.metrics.json` | `src/sd_make.py` | Per-render metadata (seed, steps, profile, timing) |
| `*-controlnet.json` | `src/sd_make.py` | Provenance sidecar (keypoint list is currently always empty) |
| `eval-report.json` | `src/eval_pose.py` | Pose match score of every render against its source photo |
| `index.html` | `src/make_gallery.py` | Browser gallery built from the PNGs in this directory |

## How it is populated

**Single test run** (via `make.ps1` or `make`):
```powershell
.\make.ps1                  # processes input/reference/yoga-pose-sample-4.jpg
.\make.ps1 -Target test-all # processes all input/reference/ images
```

**Gallery rebuild** (reads existing PNGs, writes `index.html`):
```powershell
.\make.ps1 -Target gallery
```

## Notes

- For full library batch runs, output goes to `D:\Temp\yogamann-output` (set via
  `-OutputRoot` in `scripts/batch.ps1`) — not this directory.
- The `output/` directory is created automatically on first run if it doesn't exist.
- Contents can be safely deleted at any time; re-run the pipeline to regenerate.
