# PENDING TASK

**#54 APMB book poses as stills and animations** (branch swarm/20261225-54, night of 25-26 Dec 2026).
Code: `r&d/54-apmb-poses/`. Work folder on the MSI: `~/work/apmb-poses` (code copied from here by scp, `. ./env.sh`, `venv/bin/python`).
Page and private data: `D:/projects-data/yogamann/apmb-poses/`.
Resume: `ssh msi 'tail ~/work/apmb-poses/logs/*.log'`, then rerun the stage; every stage skips finished practices.
Rules: no book text in git; GPU work only with `flock /srv/apps/gpu.lock`; at most 6 cores and 8 GB on the MSI.
