#!/bin/sh
set -eu
cd "$(dirname "$0")"
bundle=$PWD
if [ "$#" -gt 1 ] || { [ "$#" -eq 1 ] && [ "$1" != "--cpu" ]; }; then
    echo "usage: $0 [--cpu]" >&2
    exit 2
fi
case "$(uname -s)" in
    Darwin) root="$HOME/Library/Application Support/Transcriber"; python=3.11 ;;
    Linux) root="${XDG_DATA_HOME:-$HOME/.local/share}/transcriber"; python=3.12 ;;
    *) echo "Unsupported system" >&2; exit 2 ;;
esac
mkdir -p "$root"
export UV_PYTHON_INSTALL_DIR="$root/python" UV_NO_CONFIG=1
set -- "${1:-}" "$bundle"/transcriber-*.whl
wheel=$2
version=${wheel##*/transcriber-}
version=${version%%-*}
case "$version" in
    ""|*[!0-9.]*) echo "Unexpected release filename" >&2; exit 2 ;;
esac
env="$root/env-$version"
py="$env/bin/python"
uv="$bundle/uv"
echo "1/4  Preparing Python $python in $root"
if [ ! -x "$py" ]; then
    "$uv" venv --managed-python --python "$python" "$env"
fi
if [ "$(uname -s)" = Linux ]; then
    variant=cpu
    if [ "${1:-}" != "--cpu" ] && [ "$(uname -m)" = x86_64 ] && nvidia-smi >/dev/null 2>&1; then
        variant=cu128
    fi
    echo "2/4  Installing PyTorch ($variant)"
    "$uv" pip install --python "$py" --index-url "https://download.pytorch.org/whl/$variant" \
        torch==2.8.0 torchaudio==2.8.0
else
    echo "2/4  Installing PyTorch for Apple Silicon"
    "$uv" pip install --python "$py" torch==2.8.0 torchaudio==2.8.0
fi
echo "3/4  Installing Transcriber"
"$uv" pip install --python "$py" --reinstall-package transcriber "$wheel"
echo "4/4  Checking the installation"
"$env/bin/transcribe" --check
"$env/bin/transcribe" --install-shortcut
printf 'Ready. Open Transcriber in Applications or the app menu.\nCLI: "%s" --help\n' "$env/bin/transcribe"
