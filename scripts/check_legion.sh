#!/usr/bin/env bash
# Snapshot the lab files to a fresh /tmp/asst4-trainium2.XXXXXXXX directory on
# legion, install the mamba environment there if missing, and run NKI CPU
# simulation smoke tests on the starter kernels. It does not copy .git,
# __pycache__ or compiled artifacts, and never overwrites earlier snapshots.
#
# Neither the local machine nor legion has Trainium hardware: everything here
# uses nki.simulate_kernel (CPU functional simulation, correctness only).
set -euo pipefail
cd "$(dirname "$0")/.."

remote=$(ssh legion 'mktemp -d /tmp/asst4-trainium2.XXXXXXXX')
[[ $remote =~ ^/tmp/asst4-trainium2\.[[:alnum:]]+$ ]] || { echo "Unexpected mktemp output: $remote" >&2; exit 1; }
echo "Remote snapshot: legion:$remote"

rsync -a \
    --exclude '.git' --exclude '__pycache__' --exclude '*.pyc' \
    --exclude '*.neff' --exclude '*.ntff' --exclude 'asst4.tar.gz' \
    ./ "legion:$remote/"

ssh legion "cd '$remote' && \
    (./scripts/find_env.sh >/dev/null 2>&1 || ./scripts/install_env.sh) && \
    . ./scripts/env.sh && ./scripts/machine_info.sh && \
    cd part1 && \
    python3 run_benchmark.py --kernel naive -n 128 --simulate && \
    python3 run_benchmark.py --kernel tiled -n 1024 --simulate && \
    python3 run_benchmark.py --kernel stream -n 1024 --simulate && \
    (python3 run_benchmark.py --kernel transpose -n 128 --simulate || \
        echo 'transpose failed as expected (starter kernel never stores to out)') && \
    cd ../part2 && \
    (python3 test_harness.py --simulate --quick || \
        echo 'part2 test failed as expected (starter kernel raises RuntimeError)')"

printf '\nSmoke test ok. For development: ssh legion, then cd %s\n' "$remote"
printf 'Inside the remote shell run: source scripts/env.sh\n'
