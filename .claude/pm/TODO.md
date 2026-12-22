# TODO

## Open Issues (as of 2026-12-22)

| # | Title | Priority |
|---|-------|----------|
| [#42](https://github.com/kaanchan/yogamann/issues/42) | Backlog triage 2026-08-17 | — |
| [#34](https://github.com/kaanchan/yogamann/issues/34) | research: GPU resource management for long VLM runs (partially applied) | MEDIUM |
| [#31](https://github.com/kaanchan/yogamann/issues/31) | feat: vision model bot reviewer via LM Studio | — |
| [#30](https://github.com/kaanchan/yogamann/issues/30) | research: SDXL base model restrictions and replacement | — |
| [#18](https://github.com/kaanchan/yogamann/issues/18) | Baseline: standard test set | MEDIUM |
| [#16](https://github.com/kaanchan/yogamann/issues/16) | Feature: OKS self-eval (scoring primitive in `src/pose_oks.py`) | MEDIUM |
| [#14](https://github.com/kaanchan/yogamann/issues/14) | Perf: torch.compile cudagraphs — fix is on `swarm/20260907-14` (98d9b6b), not on main | LOW |
| [#10](https://github.com/kaanchan/yogamann/issues/10) | torchao + NVFP4 benchmark | — |

## Recently Closed (for reference)

| # | Title | Commit |
|---|-------|--------|
| #41 | sd_make.py dtype mismatch on RTX 5080 | 3074ca9 |
| #40 | Molmo prompt compliance | 95251cd |
| #39 | semantic knowledge graph + wiki | 4bb5630 |
| #38 | MiniCPM-V JSON compliance | 7613242 |
| #37 | tighten VLM body-part checklist | 5737f07 |
| #35 | batched GPU inference for VLM annotation | a066eee |
| #36 | bug: gallery no images for runs 957-981 | f3ab374 |
| #33 | research: alternative pose analyzers and renderers | — |
| #32 | tech-debt: pin transformers version | — |
| #29 | research: local vision model for pose annotation | — |
| #19 | Batch run + rapid feedback loop | — |
| #28 | Feature: patterns catalogue | ccc8570 |
| #27 | Feature: multi-user annotations + gallery UX | ccc8570 |
| #26 | Feature: multi-batch.ps1 overnight queue | d428c63 |
| #25 | Docs: README usage guide | 3c6b800 |
| #23 | Feature: skip-existing flag + ingest/review targets | b87b52a |
| #17 | Fix: head direction — cond_scale sweep | e4633ff |

## Backlog (no issue yet)

- Replace nvidia-smi subprocess in gpu_monitor.py with pynvml (zero overhead, no zombie procs)
- nvitop integration for throttle bitmask + VRAM-by-PID visibility (issue #34 recommendation)
- PM2 process supervisor for unattended overnight runs (issue #34 recommendation)
- Qwen first-84-image re-annotation with new prompt (--force --models qwen2_5_vl_7b)
- Folder-based scheduling strategy for compare_vlm.py (--strategy folder)
- Add `.avif` support to `--folder` photo collector in `make_mannequin.py`
