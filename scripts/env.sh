# Source this file to put the mamba-installed Trainium/NKI Python environment
# on PATH:  source ./scripts/env.sh   (zsh / bash)
# It works on the local machine and on `ssh legion` alike.
if [ -n "${BASH_SOURCE:-}" ]; then
    _asst4_src="${BASH_SOURCE[0]}"
else
    _asst4_src="$0"
fi
_asst4_root=$(cd "$(dirname "$_asst4_src")/.." && pwd)

if _asst4_env=$("$_asst4_root/scripts/find_env.sh"); then
    export ASST4_ENV_ROOT="$_asst4_env"
    case ":$PATH:" in
        *":$_asst4_env/bin:"*) ;;
        *) export PATH="$_asst4_env/bin:$PATH" ;;
    esac
    echo "trainium/NKI env: $ASST4_ENV_ROOT ($("$_asst4_env/bin/python" --version 2>&1))"
else
    unset ASST4_ENV_ROOT
    echo "Python env not found. Run ./scripts/install_env.sh first." >&2
fi
unset _asst4_src _asst4_root _asst4_env
