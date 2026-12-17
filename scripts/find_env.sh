#!/bin/sh
# Print the mamba environment root that holds the asst4 Trainium/NKI Python
# environment (the directory containing bin/python).
# Lookup order: $CONDA_PREFIX (if the active env is the target env),
# $ASST4_ENV_ROOT, $HOME/miniforge3/envs/$ASST4_ENV, other common conda roots.
set -u

ENV_NAME="${ASST4_ENV:-trainium}"
candidates=""
if [ -n "${CONDA_PREFIX:-}" ] && [ "${CONDA_DEFAULT_ENV:-}" = "$ENV_NAME" ]; then
    candidates="$candidates $CONDA_PREFIX"
fi
if [ -n "${ASST4_ENV_ROOT:-}" ]; then
    candidates="$candidates $ASST4_ENV_ROOT"
fi
for root in "${HOME}/miniforge3" "${HOME}/mambaforge" "${HOME}/miniconda3" "/opt/conda"; do
    candidates="$candidates $root/envs/$ENV_NAME"
done

for dir in $candidates; do
    if [ -x "$dir/bin/python" ]; then
        echo "$dir"
        exit 0
    fi
done

echo "find_env.sh: mamba env '$ENV_NAME' not found. Run ./scripts/install_env.sh first." >&2
exit 1
