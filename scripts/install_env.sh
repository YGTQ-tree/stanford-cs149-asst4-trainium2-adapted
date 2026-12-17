#!/usr/bin/env bash
# Create the mamba environment used by asst4-trainium2 on a machine WITHOUT
# Trainium hardware (local machine / `ssh legion`). It installs:
#   - Python 3.11
#   - neuronx-cc==2.21.33363.0 from the AWS Neuron pip repository. This is the
#     last SDK line that bundles the assignment's `neuronxcc.nki` API
#     (nki.jit, nki.baremetal, nki.benchmark, nki.simulate_kernel, ...).
#     Newer neuronx-cc releases (2.22+) split NKI into a separate `nki`
#     package with a different API and the starter code will not import.
#   - numpy<2 (required by torch 2.0.1)
#   - torch==2.0.1+cpu (only used by part2/conv2d_numpy.py reference and
#     part2/test_harness.py)
#
# On a real Trainium2 machine you normally use the AWS Neuron AMI's
# /opt/aws_neuronx_venv_pytorch_2_8 environment instead (see cloud_readme.md).
#
#   ./scripts/install_env.sh
#   ASST4_ENV=trainium NEURONXCC_VERSION=2.21.33363.0 ./scripts/install_env.sh
#
# Behind a proxy on the local machine:
#   export https_proxy=http://127.0.0.1:7897 http_proxy=http://127.0.0.1:7897
set -euo pipefail

ENV_NAME="${ASST4_ENV:-trainium}"
PYTHON_VERSION="${PYTHON_VERSION:-3.11}"
NEURONXCC_VERSION="${NEURONXCC_VERSION:-2.21.33363.0}"
TORCH_VERSION="${TORCH_VERSION:-2.0.1+cpu}"
REPO_ROOT=$(cd "$(dirname "$0")/.." && pwd)

find_env_python() {
    for root in "${HOME}/miniforge3" "${HOME}/mambaforge" "${HOME}/miniconda3" "/opt/conda"; do
        if [ -x "$root/envs/$ENV_NAME/bin/python" ]; then
            echo "$root/envs/$ENV_NAME/bin/python"
            return 0
        fi
    done
    return 1
}

if PY=$(find_env_python); then
    if "$PY" -c "import neuronxcc.nki as nki, numpy, torch" >/dev/null 2>&1; then
        echo "Environment '$ENV_NAME' already ready: $PY"
        "$PY" -c "import neuronxcc.nki as nki, numpy, torch; print('neuronx-cc NKI ok, torch', torch.__version__, 'numpy', numpy.__version__)"
        exit 0
    fi
    echo "Environment '$ENV_NAME' exists but is incomplete; updating it ..."
else
    MAMBA="${MAMBA:-}"
    if [ -z "$MAMBA" ]; then
        for c in mamba micromamba conda; do
            if command -v "$c" >/dev/null 2>&1; then MAMBA="$c"; break; fi
        done
    fi
    if [ -z "$MAMBA" ]; then
        echo "No mamba/micromamba/conda found on PATH. Install miniforge first." >&2
        exit 1
    fi
    echo "Creating mamba environment '$ENV_NAME' (Python $PYTHON_VERSION) using $MAMBA ..."
    "$MAMBA" create -y -n "$ENV_NAME" --override-channels -c conda-forge \
        "python=${PYTHON_VERSION}" pip
    PY=$(find_env_python) || {
        echo "ERROR: mamba finished but no python found in env '$ENV_NAME'." >&2
        echo "If the log mentions a corrupted package cache, try: mamba clean -a" >&2
        exit 1
    }
fi

echo "Installing neuronx-cc==${NEURONXCC_VERSION} (about 700 MB) from the AWS Neuron pip repo ..."
if ! "$PY" -m pip show "neuronx-cc" 2>/dev/null | grep -q "Version: ${NEURONXCC_VERSION}"; then
    "$PY" -m pip install \
        --index-url https://pip.repos.neuron.amazonaws.com \
        --extra-index-url https://pypi.org/simple \
        "neuronx-cc==${NEURONXCC_VERSION}"
fi

echo "Installing numpy<2 and torch==${TORCH_VERSION} (CPU) ..."
"$PY" -m pip install "numpy<2"
"$PY" -m pip install --index-url https://download.pytorch.org/whl/cpu "torch==${TORCH_VERSION}"

echo "Checking imports ..."
if "$PY" -c "import neuronxcc.nki as nki, numpy, torch; print('imports ok')"; then
    echo
    echo "Installed. Now run:  source ./scripts/env.sh"
else
    echo "ERROR: imports failed. Make sure neuronx-cc==${NEURONXCC_VERSION} (which bundles neuronxcc.nki) is installed." >&2
    exit 1
fi
