#!/bin/bash
# sync.sh ARGS: copy the code to the MSI and run one script there with one thread
cd "$(dirname "$0")" && scp -q -o BatchMode=yes *.py *.sh msi:work/apmb-poses/code/ && ssh -o BatchMode=yes msi "cd work/apmb-poses; . ./env.sh; nice -n 10 venv/bin/python code/$*"
