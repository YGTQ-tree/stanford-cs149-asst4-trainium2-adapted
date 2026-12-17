#!/usr/bin/env bash
# Print the hardware and toolchain facts you need for the write-up.
# Run it on both machines (local and `ssh legion`) and paste the output.
set -u
export LC_ALL=C

script_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)

echo "== Host =="
uname -srmo
printf 'hostname: %s\n' "$(hostname)"
if grep -qi microsoft /proc/sys/kernel/osrelease 2>/dev/null; then
    echo "Environment: WSL (no Trainium passthrough; NKI CPU simulation only)"
fi

echo
echo "== CPU =="
lscpu | grep -E '^Model name:|^CPU\(s\):|^Thread\(s\) per core:|^Core\(s\) per socket:' | sed 's/^/  /'
printf '  Available logical CPUs (T): %s\n' "$(nproc)"

echo
echo "== Memory =="
free -h | sed -n '1,2p' | sed 's/^/  /'
echo "  Disk: $(df -h . | awk 'NR==2 {print $4 " free on " $6}')"

echo
echo "== Trainium device =="
if ls /dev/neuron* >/dev/null 2>&1 || command -v neuron-smi >/dev/null 2>&1; then
    echo "  neuron devices:"
    ls -l /dev/neuron* 2>/dev/null | sed 's/^/    /'
    command -v neuron-smi >/dev/null 2>&1 && neuron-smi 2>/dev/null | sed 's/^/  /'
    echo "  NOTE: if a real Trainium2 device is visible, run the tools without --simulate."
else
    echo "  No Trainium device found (/dev/neuron* missing, no neuron-smi)."
    echo "  Only NKI CPU simulation is available: add --simulate to run_benchmark.py / test_harness.py."
    echo "  Hardware timing, neuron-profile and MFU need an AWS Trainium2 instance (see cloud_readme.md)."
fi

echo
echo "== Python environment (Trainium/NKI) =="
ENV_ROOT=$("${script_dir}/find_env.sh" 2>/dev/null || true)
if [ -n "${ENV_ROOT}" ]; then
    echo "  ASST4_ENV_ROOT=${ENV_ROOT}"
    "${ENV_ROOT}/bin/python" --version 2>&1 | sed 's/^/  /'
    "${ENV_ROOT}/bin/python" - <<'PY' 2>/dev/null | sed 's/^/  /'
try:
    import neuronxcc
    print("neuronx-cc", getattr(neuronxcc, "__version__", "?"))
except Exception as e:
    print("neuronx-cc import failed:", e)
try:
    import neuronxcc.nki as nki
    print("neuronxcc.nki ok:", hasattr(nki, "simulate_kernel"), "(simulate_kernel)")
except Exception as e:
    print("neuronxcc.nki import failed:", e)
try:
    import numpy
    print("numpy", numpy.__version__)
except Exception as e:
    print("numpy missing:", e)
try:
    import torch
    print("torch", torch.__version__)
except Exception as e:
    print("torch missing (part2 test_harness needs it):", e)
PY
else
    echo "  trainium env not found (run ./scripts/install_env.sh)"
fi

echo
echo "== Host toolchain =="
g++ --version 2>/dev/null | head -1 | sed 's/^/  /'
make --version 2>/dev/null | head -1 | sed 's/^/  /'
command -v neuron-profile >/dev/null 2>&1 \
    && echo "  neuron-profile: $(command -v neuron-profile)" \
    || echo "  neuron-profile: not installed (AWS Neuron venv only; profiling needs Trainium hardware)"
