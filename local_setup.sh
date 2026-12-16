#!/usr/bin/env bash
# Build the CosyVoice Python environment on this machine (RTX 50xx / Blackwell and other
# recent NVIDIA GPUs). Safe to re-run: finished steps are skipped or are no-ops.
# Background for every workaround below: LOCAL_SETUP.md, "Rebuilding on another machine".
#
# Usage:  ./local_setup.sh
# Env:    VENV=.venv  TORCH_VERSION=2.11.0  TORCH_INDEX=<pytorch cu128 index>  MCP_VERSION=2.3.0  SKIP_SMOKE=1
set -euo pipefail
cd "$(dirname "$0")"

VENV=${VENV:-.venv}
PY=$VENV/bin/python
TORCH_VERSION=${TORCH_VERSION:-2.11.0}                                # verified on RTX 5060 Laptop
TORCH_INDEX=${TORCH_INDEX:-https://download.pytorch.org/whl/cu128}   # cu128+ has Blackwell (sm_120) kernels
MODEL_DIR=pretrained_models/Fun-CosyVoice3-0.5B
MCP_VERSION=${MCP_VERSION:-2.3.0}                                    # official MCP Python SDK (tts_mcp.py)
MCP_VENV=.venv-mcp                                                   # fixed: tts_mcp.py re-execs into it

command -v uv >/dev/null || { echo "uv not found - run inside the devbox shell (direnv) or install uv" >&2; exit 1; }
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT

step() { printf '\n==> %s\n' "$*"; }
pkg_version() { "$PY" -c "import importlib.metadata as m; print(m.version('$1'))"; }

# Inside the devbox/direnv shell, CC/CXX/ld are Nix's toolchain, which bakes /nix/store
# RUNPATHs into natively built extensions (pyworld). Prefer the system toolchain.
with_system_toolchain() {
    if [ -x /usr/bin/gcc ] && [ -x /usr/bin/g++ ]; then
        PATH="/usr/bin:$PATH" CC=/usr/bin/gcc CXX=/usr/bin/g++ "$@"
    else
        "$@"
    fi
}

step "1/8 Matcha-TTS submodule"
[ -d third_party/Matcha-TTS/matcha ] || git submodule update --init --recursive

step "2/8 Python 3.10 venv at $VENV (system Python is too new)"
[ -x "$PY" ] || uv venv --python 3.10 "$VENV"

step "3/8 PyTorch $TORCH_VERSION from $TORCH_INDEX (first, so step 4 cannot replace it)"
uv pip install --python "$PY" "torch==$TORCH_VERSION" "torchaudio==$TORCH_VERSION" --index-url "$TORCH_INDEX"

step "4/8 Remaining dependencies from requirements.txt"
# Skipped: deepspeed (training only), tensorrt (deployment only), onnxruntime-gpu (needs system
# cuDNN 9 - the CPU build is enough) and the torch pins (cu121 builds lack Blackwell kernels).
grep -viE 'deepspeed|tensorrt|onnxruntime-gpu|^--extra-index|^torch==|^torchaudio==' requirements.txt > "$TMP/reqs.txt"
# Keep exactly the torch from step 3 (fail loudly instead of silently downgrading it).
printf 'torch==%s\ntorchaudio==%s\n' "$(pkg_version torch)" "$(pkg_version torchaudio)" > "$TMP/constraints.txt"
# openai-whisper==20231117 declares triton<3, but every Blackwell-capable torch needs triton 3.x.
# CosyVoice only uses whisper's mel features and tokenizer (no triton kernels) -> override.
printf 'triton==%s\n' "$(pkg_version triton)" > "$TMP/overrides.txt"
# openai-whisper's setup.py imports pkg_resources, which setuptools>=82 no longer ships.
printf 'setuptools<82\n' > "$TMP/build-constraints.txt"
with_system_toolchain uv pip install --python "$PY" -r "$TMP/reqs.txt" onnxruntime==1.18.0 \
    --constraint "$TMP/constraints.txt" --override "$TMP/overrides.txt" \
    --build-constraint "$TMP/build-constraints.txt"

step "5/8 Matcha-TTS on the venv import path (permanent form of FAQ.md's PYTHONPATH tip)"
SITE=$("$PY" -c "import sysconfig; print(sysconfig.get_paths()['purelib'])")
echo "$PWD/third_party/Matcha-TTS" > "$SITE/matcha_tts_path.pth"

step "6/8 Model weights in $MODEL_DIR (~5.1GB download, skipped when present)"
if [ ! -f "$MODEL_DIR/llm.pt" ]; then
    "$PY" -c "from huggingface_hub import snapshot_download; \
snapshot_download('FunAudioLLM/Fun-CosyVoice3-0.5B-2512', local_dir='$MODEL_DIR')"
fi

# Separate venv: the MCP SDK needs newer pydantic/uvicorn than requirements.txt pins for the TTS stack.
step "7/8 MCP server venv at $MCP_VENV (mcp $MCP_VERSION)"
[ -x "$MCP_VENV/bin/python" ] || uv venv --python 3.10 "$MCP_VENV"
uv pip install --python "$MCP_VENV/bin/python" "mcp==$MCP_VERSION"

step "8/8 Verify"
"$PY" -c "import torch; print('torch', torch.__version__, '| GPU:', \
torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none - CPU only')"
"$MCP_VENV/bin/python" -c "import importlib.metadata as m, mcp.server; print('mcp', m.version('mcp'), '| MCP server deps OK')"
if [ "${SKIP_SMOKE:-0}" != 1 ]; then
    echo "smoke test: loading the model and synthesizing one sentence (no audio playback)..."
    MODEL_DIR=$MODEL_DIR "$PY" - <<'EOF' 2>"$TMP/smoke.log" || { tail -n 30 "$TMP/smoke.log" >&2; exit 1; }
import os, sys, time
sys.path.insert(0, os.getcwd())
import torch
from cosyvoice.cli.cosyvoice import AutoModel
m = AutoModel(model_dir=os.environ['MODEL_DIR'], fp16=torch.cuda.is_available())
t = time.time()
n = sum(b['tts_speech'].shape[1] for b in m.inference_zero_shot(
    'Setup check complete.', 'You are a helpful assistant.<|endofprompt|>希望你以后能够做的比我还好呦。',
    'asset/zero_shot_prompt.wav', stream=False))
assert n > m.sample_rate // 2, 'model produced no audio'
print(f'smoke test OK: {n / m.sample_rate:.1f}s of audio in {time.time() - t:.1f}s (first call includes CUDA warm-up)')
EOF
fi

printf '\nReady. Try: ./speak.py "Hello there"   (keep-warm server: ./tts_daemon.sh start)\n'
printf 'Agents: register %s as an MCP server (see LOCAL_SETUP.md)\n' "$PWD/tts_mcp.py"
