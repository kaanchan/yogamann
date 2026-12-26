#!/bin/bash
# try.sh POSE ...: copy the code, solve on the MSI (laptop)
cd "$(dirname "$0")" && scp -q -o BatchMode=yes *.py *.sh msi:work/apmb-poses/code/ && ssh -o BatchMode=yes msi "bash work/apmb-poses/code/go.sh $*"
