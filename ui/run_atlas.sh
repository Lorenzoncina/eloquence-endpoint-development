#!/usr/bin/env bash
# Run the Gradio UI inside the ATLAS (Coder) workspace, talking to the MEUSLI ASR service.
#
# Open it from your laptop at:
#   https://7860--code-toolbox--MEUSLI-asr-demo--lconcina.coder.speechtek.atlas.fbk.eu
# (generic form: ${VSCODE_PROXY_URI} with {{port}} replaced by 7860)
#
# One-time setup (isolated venv, so the workspace's digitalhub/pydantic stay untouched):
#   python3 -m venv ~/.venvs/meusli-ui
#   ~/.venvs/meusli-ui/bin/pip install gradio==4.44.1 huggingface_hub==0.25.2 fastapi==0.115.0 \
#       starlette==0.38.6 pydantic==2.9.2 jinja2==3.1.4 uvicorn==0.30.6 requests
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"

# Stable in-cluster alias of the "meusli-asr" serve run (survives service restarts)
export API_URL="${API_URL:-http://s-meusli-asr-inference-demo-meusli-asr-latest.speechtek-platform:8080/v1/transcribe}"
export TEST_AUDIO_DIR="${TEST_AUDIO_DIR:-$HERE/../../audio_samples}"
export GRADIO_PORT="${GRADIO_PORT:-7860}"
export GRADIO_ANALYTICS_ENABLED=False

# The workspace routes outbound traffic through a proxy: keep cluster-internal calls direct
export NO_PROXY="${NO_PROXY:+$NO_PROXY,}.speechtek-platform,.svc,.cluster.local,localhost,127.0.0.1"
export no_proxy="$NO_PROXY"

if [[ -n "${VSCODE_PROXY_URI:-}" ]]; then
    echo "Open from your laptop: ${VSCODE_PROXY_URI//\{\{port\}\}/$GRADIO_PORT}"
fi
echo "API_URL=$API_URL"
echo "TEST_AUDIO_DIR=$TEST_AUDIO_DIR"

exec "${UI_PYTHON:-$HOME/.venvs/meusli-ui/bin/python}" "$HERE/app.py"
