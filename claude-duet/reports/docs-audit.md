# Documentation audit: kaanchan/yogamann

> TL;DR Gap map of this repo's documentation, checked against its code, config and history on 2026-12-15. Proposals only: nothing in the docs was changed. Tracked in kaanchan/mooladhara epic #1284.

- Default branch at audit: `main`, last commit 2026-10-15; 149 tracked files, 33 operational docs (README, CLAUDE.md/AGENTS.md, docs/, specs, setup guides; content such as chapters and transcripts excluded).
- Sources: a mechanical pass (`docaudit.py`, 0.2 s for this repo) over every operational doc, plus, where present below, a judgment pass by a Claude reviewer who read the main docs and checked claims against code. Mechanical leads are leads, not verdicts: in the repos reviewed by hand, roughly half of the path and push leads were false alarms (relative paths, other repos, runtime files).
- Full machine-readable findings: `claude-duet/reports/docs-audit-findings.json` on this branch.

## Judgment pass (claims checked by reading docs and code)

### What the docs say vs what is there
Partly. The README is a thorough user guide for the ControlNet/SDXL mannequin pipeline (setup, make.ps1, batch scripts, profiles, gallery, CLIs) and most of it matches the code. It does not cover the VLM pose-analysis half of `src/` (vlm_inference.py, compare_vlm.py, analyze.py, pose_oks.py, profiles/vlm.yml) or the two make.ps1 targets that drive it, has no Tests section, and two example commands point at paths that are not there. The model cache location it states differs from the code default. CLAUDE.md only covers graphify.

### Checked claims
| Doc:line | Claim (short) | Result | Evidence |
|---|---|---|---|
| README.md:17 | requires Python 3.13+ | OK | pyproject.toml:5 `requires-python = ">=3.13"` |
| README.md:26 | weights cached in `~/.cache/huggingface/` | WRONG | src/download_models.py:101 defaults `HF_HUB_CACHE` to `D:\models\hub` |
| README.md:50-61 | make.ps1 targets download/test/test-all/diag/gallery/open/ingest/review | PARTLY | all exist (make.ps1:34-75), plus undocumented `vlm-download` (:85) and `analyze` (:94) |
| README.md:48 | `-OutputRoot` default `D:\Temp\yogamann-output` | OK | make.ps1:4 (hardcoded, see rule 3) |
| README.md:111 | profile `yoga_asana_cs14` | WRONG | profiles/ has yoga_asana, _batch_1, _batch_2, _cs_sweep, _strong, _v1_archival, vlm; no cs14 |
| README.md:197 | `profiles/yoga_asana_cs_sweep.yml` | OK | tracked |
| README.md:211, :256 | sample input `input\yoga-pose-sample-4.jpg` | WRONG (path) | file is at `input/reference/yoga-pose-sample-4.jpg` |
| README.md:9 | sample image under docs/reference-outputs/batch-feature/ | OK | tracked |
| README.md:242 | metrics JSON includes timing | OK | src/sd_make.py:177 `"timing"` block |
| CLAUDE.md:3-9 | graphify graph at graphify-out/ with wiki/index.md | OK | graphify-out/graph.json, wiki/index.md, GRAPH_REPORT.md tracked |
| .claude/pm/PENDING-TASK.md:5 | `swarm/20261012-wave` unmerged | STALE | merged: de043dd, PR #43 c328c8a (2026-10-15) |

### Missing documentation
- No Tests section: 5 test files in tests/ (test_pose_oks, test_vlm_inference, test_db_vlm, ...) and no command to run them.
- VLM analysis workflow (make.ps1 `vlm-download`, `analyze`; src/compare_vlm.py, src/analyze.py) is only in docs/superpowers plans/specs from May 2026, not in README.
- Env vars: `YOGAMANN_LOG_LEVEL` (make.ps1:10), `HF_HUB_CACHE` default (download_models.py:101) not documented; README names only HF_TOKEN.
- Two build entry points (Makefile and make.ps1, plus requirements.txt and uv.lock) with no note on which is canonical.
- Data location: the default source library `D:\Temp\yogamann-data\...` (scripts/batch.ps1:4) has no note on where it comes from or how to get it.

### KA rules
- Rule 1 (push): silent. CLAUDE.md:11 defers to global rules outside the repo; PM file records an unmerged branch (now merged).
- Rule 2 (timing): partly. Per-run timing is recorded in metrics (sd_make.py:177; README.md:67 "timing per step" at DEBUG). The pytest suite has no duration reporting documented (mechanical test_timing true is from the pipeline, not the tests).
- Rule 3 (config): partly. Generation parameters come from profiles/*.yml (good), but paths are hardcoded defaults: make.ps1:4, scripts/batch.ps1:4-13, scripts/multi-batch.ps1:10-27 (README tells users to edit the script's `$batches` array, README.md:144), src/analyze.py:88, src/compare_vlm.py:388. No notification pipeline.

### Mechanical leads reviewed
- hardcoded-setting make.ps1 / scripts/*.ps1 / src/analyze.py / compare_vlm.py / download_models.py -> confirmed (rule 3).
- moved-path docs/superpowers/plans/2026-05-15-vlm-batch-orchestration.md:816-818 `../src/*.py` -> dismissed: relative from docs/, files exist in src/.
- broken-path docs/superpowers/specs/2026-05-16-vlm-profile-system-design.md:138,150 `profiles/vlm/*.yml` -> confirmed as design-not-built: only profiles/vlm.yml exists.
- broken-path `stabilityai/...`, `xinsir/...` -> dismissed: Hugging Face model ids, not paths.
- undocumented-env YOGAMANN_LOG_LEVEL -> confirmed.

## KA rule 1: pushing is mandatory (old "never push" rule retired)

No push-rule wording found in this repo's docs or PM files.

## Mechanical findings

| Kind | Count |
|---|---|
| Doc names a path that moved (a file with that name exists elsewhere) | 4 |
| Doc names a path that does not exist at HEAD | 12 |
| Environment variable read by code but named in no doc | 2 |
| Hardcoded path, host or port in code (KA standard: everything from config) | 12 |
| Doc names a repo that is not reachable now | 2 |
| TODO / TBD / FIXME left in an operational doc | 1 |

### Doc names a path that moved (a file with that name exists elsewhere)

- `docs/superpowers/plans/2026-05-15-vlm-batch-orchestration.md:816` `../src/compare_vlm.py`: path not found; a file with that name is at src/compare_vlm.py
- `docs/superpowers/plans/2026-05-15-vlm-batch-orchestration.md:817` `../src/_batch_utils.py`: path not found; a file with that name is at src/_batch_utils.py
- `docs/superpowers/plans/2026-05-15-vlm-batch-orchestration.md:818` `../src/vlm_inference.py`: path not found; a file with that name is at src/vlm_inference.py
- `docs/superpowers/specs/2026-05-16-vlm-profile-system-design.md:61` `profiles/vlm/vlm.yml`: path not found; a file with that name is at profiles/vlm.yml

### Doc names a path that does not exist at HEAD

- `docs/archive/v1-mediapipe-2025-07-20/README.md:10` `stabilityai/stable-diffusion-xl-base-1.0`: no file or folder with that path in the tracked tree at HEAD (and not a gitignored local file)
- `docs/archive/v1-mediapipe-2025-07-20/README.md:11` `xinsir/controlnet-openpose-sdxl-1.0`: no file or folder with that path in the tracked tree at HEAD (and not a gitignored local file)
- `docs/research/issue-32-transformers-version-pinning/PROMPT.md:70` `transformers/quantizers/base.py`: no file or folder with that path in the tracked tree at HEAD (and not a gitignored local file)
- `docs/superpowers/plans/2026-05-15-vlm-batch-orchestration.md:24` `tests/test_vlm_helpers.py`: no file or folder with that path in the tracked tree at HEAD (and not a gitignored local file)
- `docs/superpowers/specs/2026-05-11-fast-model-download-design.md:11` `xinsir/controlnet-openpose-sdxl-1.0`: no file or folder with that path in the tracked tree at HEAD (and not a gitignored local file)
- `docs/superpowers/specs/2026-05-11-fast-model-download-design.md:12` `stabilityai/stable-diffusion-xl-base-1.0`: no file or folder with that path in the tracked tree at HEAD (and not a gitignored local file)
- `docs/superpowers/specs/2026-05-16-vlm-profile-system-design.md:138` `profiles/vlm/default.yml`: no file or folder with that path in the tracked tree at HEAD (and not a gitignored local file)
- `docs/superpowers/specs/2026-05-16-vlm-profile-system-design.md:150` `profiles/vlm/strict-v2.yml`: no file or folder with that path in the tracked tree at HEAD (and not a gitignored local file)
- `docs/superpowers/specs/2026-05-16-vlm-profile-system-design.md:165` `profiles/vlm/vlm.schema.json`: no file or folder with that path in the tracked tree at HEAD (and not a gitignored local file)
- `docs/superpowers/specs/2026-05-16-vlm-profile-system-design.md:170` `profiles/vlm/profile.schema.json`: no file or folder with that path in the tracked tree at HEAD (and not a gitignored local file)
- `docs/superpowers/specs/2026-05-16-vlm-profile-system-design.md:267` `tests/test_profile_loader.py`: no file or folder with that path in the tracked tree at HEAD (and not a gitignored local file)
- `docs/superpowers/specs/2026-05-16-vlm-profile-system-design.md:270` `tests/test_compare_vlm.py`: no file or folder with that path in the tracked tree at HEAD (and not a gitignored local file)

### Environment variable read by code but named in no doc

- `docs/archive/v1-mediapipe-2025-07-20/src/make_mannequin.py:31` `RECREATE_MASK`: read by code, not named in any operational doc
- `make.ps1:10` `YOGAMANN_LOG_LEVEL`: read by code, not named in any operational doc

### Hardcoded path, host or port in code (KA standard: everything from config)

- `make.ps1:4` literal `D:\Temp\yogamann-output` (guess)
- `scripts/batch.ps1:4` literal `D:\Temp\yogamann-data\Yoga Deck - Kaushalam Ways` (guess)
- `scripts/batch.ps1:10` literal `D:\Temp\yogamann-data\Yoga Deck - Kaushalam Ways` (guess)
- `scripts/batch.ps1:13` literal `D:\Temp\yogamann-output` (guess)
- `scripts/multi-batch.ps1:10` literal `D:\Temp\yogamann-output` (guess)
- `scripts/multi-batch.ps1:22` literal `D:\Temp\yogamann-data\Yoga Deck - Kaushalam Ways\Asanas` (guess)
- `scripts/multi-batch.ps1:23` literal `D:\Temp\yogamann-data\Yoga Deck - Kaushalam Ways` (guess)
- `scripts/multi-batch.ps1:26` literal `D:\Temp\yogamann-data\Yoga Deck - Kaushalam Ways\Pranayama` (guess)
- `scripts/multi-batch.ps1:27` literal `D:\Temp\yogamann-data\Yoga Deck - Kaushalam Ways` (guess)
- `src/analyze.py:88` literal `--output-root` (guess)
- `src/compare_vlm.py:388` literal `--output-root` (guess)
- `src/download_models.py:101` literal `HF_HUB_CACHE` (guess)

### Doc names a repo that is not reachable now

- `docs/superpowers/plans/2026-05-15-vlm-batch-orchestration.md:102` `kaanchan/projects`: no repo by that name is reachable now (renamed, deleted, or never existed) (guess)
- `docs/superpowers/plans/2026-05-15-vlm-batch-orchestration.md:580` `kaanchan/projects`: no repo by that name is reachable now (renamed, deleted, or never existed) (guess)

### TODO / TBD / FIXME left in an operational doc

- `docs/research/issue-32-transformers-version-pinning/PROMPT.md:229` `4. **The trade-off matrix in §Q4 is filled in completely** — no empty cells, no "TBD". If a cell is genuinely unknowable, say "unknown — needs benchmark" and ex`: unfinished marker in an operational doc

## Proposed next steps (for KA to accept or decline)

1. Fix or remove dead path references (start with moved paths: the new location is known).
2. Document every config key and env var in one place (a config reference table), and move literals to config.

The common docs standard and the cross-repo summary are on kaanchan/mooladhara, branch `claude-duet/inbox`, folder `claude-duet/proposals/` (see the epic).
