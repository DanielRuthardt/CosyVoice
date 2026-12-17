#!/usr/bin/env bash
# Build the CosyVoice Python environment on this machine, with the PyTorch build for its NVIDIA
# GPU (Maxwell to Blackwell) or, without one, the CPU build. Safe to re-run: finished steps are
# skipped or are no-ops, and a venv built for another GPU or Python version is switched to the
# matching one. Background for every workaround below: LOCAL_SETUP.md, "Rebuilding on another
# machine".
#
# Usage:  ./local_setup.sh [--dry-run]     --dry-run: only show the GPU and the PyTorch build to install
# Env:    VENV=.venv  PYTHON=3.12  TORCH_VERSION=2.11.0  TORCH_INDEX=<chosen by GPU>  MCP_VERSION=2.3.0  SKIP_SMOKE=1
set -euo pipefail
cd "$(dirname "$0")"

VENV=${VENV:-.venv}
PY=$VENV/bin/python
PYTHON=${PYTHON:-3.12}                       # Python 3.10 reached its end of life in October 2026
TORCH_VERSION=${TORCH_VERSION:-2.11.0}       # verified on an RTX 5060 Laptop (cu128); built as cu126, cu128 and cpu
PYTORCH_WHL=https://download.pytorch.org/whl
MODEL_DIR=pretrained_models/Fun-CosyVoice3-0.5B
MCP_VERSION=${MCP_VERSION:-2.3.0}            # official MCP Python SDK (tts_mcp.py)
MCP_VENV=.venv-mcp                           # fixed: tts_mcp.py re-execs into it

die() { echo "local_setup.sh: $*" >&2; exit 1; }
step() { printf '\n==> %s\n' "$*"; }
pkg_version() { "$PY" -c "import importlib.metadata as m; print(m.version('$1'))"; }

# PyTorch build for this machine, unless TORCH_INDEX is set. CUDA 12.6 builds are the last with
# kernels for Maxwell, Pascal and Volta (compute capability 5.0-7.0; NVIDIA's R580 driver branch is
# also their last), CUDA 12.8 builds the first with Blackwell (12.0); Turing to Hopper (7.5-9.0)
# are in both. Without an NVIDIA GPU: the CPU build.
choose_torch() {
    if [ -n "${TORCH_INDEX:-}" ]; then
        TORCH_WHY="TORCH_INDEX set"
        return
    fi
    if ! command -v nvidia-smi >/dev/null || ! nvidia-smi -L >/dev/null 2>&1; then
        TORCH_INDEX=$PYTORCH_WHL/cpu
        TORCH_WHY="no NVIDIA GPU found: CPU build (slow)"
        return
    fi
    local gpus min max driver
    # one "name, compute capability, driver" line per GPU (old drivers do not know compute_cap)
    if ! gpus=$(nvidia-smi --query-gpu=name,compute_cap,driver_version --format=csv,noheader 2>/dev/null) ||
            grep -qvE ', [0-9]+\.[0-9]+, [0-9]+' <<<"$gpus"; then
        die "the NVIDIA driver does not report the GPU's compute capability - too old? PyTorch's CUDA 12 builds need driver 525 or newer"
    fi
    sed 's/^/    GPU: /' <<<"$gpus"
    read -r min max driver < <(awk -F', ' '{split($2, c, "."); cc = c[1] * 10 + c[2]; split($3, d, ".")
        if (NR == 1 || cc < min) min = cc; if (cc > max) max = cc; if (NR == 1 || d[1] < drv) drv = d[1]}
        END {print min, max, drv}' <<<"$gpus")
    if [ "$min" -lt 50 ]; then
        die "compute capability below 5.0 (Kepler or older): no current PyTorch build has kernels for it;" \
            "TORCH_INDEX=$PYTORCH_WHL/cpu builds a CPU-only venv"
    fi
    [ "$driver" -ge 525 ] || die "NVIDIA driver $driver is too old: PyTorch's CUDA 12 builds need 525 or newer" \
        "(for Maxwell, Pascal and Volta GPUs, the 580 series is the last)"
    if [ "$min" -lt 75 ] && [ "$max" -ge 100 ]; then
        die "this machine has a GPU below compute capability 7.5 and a Blackwell one, and no PyTorch build" \
            "covers both: set TORCH_INDEX ($PYTORCH_WHL/cu126 or cu128) and CUDA_VISIBLE_DEVICES for the GPU to use"
    elif [ "$min" -lt 75 ]; then
        TORCH_INDEX=$PYTORCH_WHL/cu126
        TORCH_WHY="Maxwell/Pascal/Volta GPU: CUDA 12.6 build, the last with kernels for it"
    else
        TORCH_INDEX=$PYTORCH_WHL/cu128
        TORCH_WHY="Turing or newer GPU: CUDA 12.8 build, which covers Turing to Blackwell"
    fi
}

choose_torch
# pin the exact build (+cu126, +cu128, +cpu): a plain ==2.11.0 is satisfied by a build for another GPU
TORCH_TAG=${TORCH_INDEX%/}
TORCH_TAG=${TORCH_TAG##*/}
[[ $TORCH_TAG =~ ^(cu[0-9]+|cpu|rocm[0-9.]+|xpu)$ ]] && TORCH_PIN=$TORCH_VERSION+$TORCH_TAG || TORCH_PIN=$TORCH_VERSION
echo "PyTorch: torch==$TORCH_PIN from $TORCH_INDEX ($TORCH_WHY)"
PYTHON_MINOR=$(cut -d. -f1-2 <<<"$PYTHON")
[ "${1:-}" != --dry-run ] || exit 0

command -v uv >/dev/null || die "uv not found - run inside the devbox shell (direnv) or install uv"
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT

# Inside the devbox/direnv shell, CC/CXX/ld are Nix's toolchain, which bakes /nix/store
# RUNPATHs into natively built extensions (pyworld). Prefer the system toolchain.
with_system_toolchain() {
    if [ -x /usr/bin/gcc ] && [ -x /usr/bin/g++ ]; then
        PATH="/usr/bin:$PATH" CC=/usr/bin/gcc CXX=/usr/bin/g++ "$@"
    else
        "$@"
    fi
}

# make_venv DIR: a venv with Python $PYTHON there - re-created if it has another version
make_venv() {
    local have
    if [ -x "$1/bin/python" ]; then
        have=$("$1/bin/python" -c 'import sys; print("%d.%d" % sys.version_info[:2])')
        [ "$have" != "$PYTHON_MINOR" ] || return 0
        echo "$1 has Python $have: re-creating it with $PYTHON"
    fi
    uv venv --clear --python "$PYTHON" "$1"
}

step "1/8 Matcha-TTS submodule"
[ -d third_party/Matcha-TTS/matcha ] || git submodule update --init --recursive

step "2/8 Python $PYTHON venv at $VENV (system Python may be too new)"
make_venv "$VENV"

step "3/8 PyTorch $TORCH_PIN from $TORCH_INDEX (first, so step 4 cannot replace it)"
uv pip install --python "$PY" "torch==$TORCH_PIN" "torchaudio==$TORCH_PIN" --index-url "$TORCH_INDEX"

step "4/8 Remaining dependencies from requirements.txt"
# Skipped: deepspeed (training only), tensorrt (deployment only), onnxruntime-gpu (needs system
# cuDNN 9 - the CPU build is enough), the torch pins (cu121 builds lack Blackwell kernels) and the
# grpcio pins (only for the gRPC example server in runtime/; 1.57 does not build on Python 3.12 -
# tensorboard still pulls in a current grpcio).
grep -viE 'deepspeed|tensorrt|onnxruntime-gpu|^--extra-index|^torch==|^torchaudio==|^grpcio' requirements.txt > "$TMP/reqs.txt"
# Keep exactly the torch from step 3 (fail loudly instead of silently downgrading it).
printf 'torch==%s\ntorchaudio==%s\n' "$(pkg_version torch)" "$(pkg_version torchaudio)" > "$TMP/constraints.txt"
# openai-whisper==20231117 declares triton<3, but the CUDA builds of torch need triton 3.x.
# CosyVoice only uses whisper's mel features and tokenizer (no triton kernels) -> override: the
# CUDA builds keep their triton; for the CPU build (no triton) and the ROCm build (triton-rocm,
# same module name) whisper's is left out - an old triton 2 breaks importing transformers there
# ("No module named 'triton.backends'").
TORCH_TRITON=$("$PY" -c "import importlib.metadata as m, re
names = {re.split(r'[\s;<>=!~(]', r, maxsplit=1)[0].lower(): r.split(';')[0].strip() for r in m.requires('torch') or []}
print(names.get('triton', ''))")
if [ -n "$TORCH_TRITON" ]; then
    printf '%s\n' "$TORCH_TRITON" > "$TMP/overrides.txt"
else
    printf "triton; sys_platform == 'never'\n" > "$TMP/overrides.txt"
    if pkg_version triton >/dev/null 2>&1; then uv pip uninstall --python "$PY" triton; fi
fi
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
make_venv "$MCP_VENV"
uv pip install --python "$MCP_VENV/bin/python" "mcp==$MCP_VERSION"

step "8/8 Verify"
"$PY" - <<'EOF'
import sys
import torch
print('torch', torch.__version__)
if not torch.cuda.is_available():
    print('GPU: none - CPU only (slow)')
    sys.exit(0)
name, (major, minor) = torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0)
try:  # run a real kernel: torch lists a GPU even when the build has no code for it
    (torch.ones(8, device='cuda') * 2).sum().item()
except RuntimeError as e:
    sys.exit(f'{name} (compute capability {major}.{minor}) cannot run this torch build, which has kernels for '
             f'{" ".join(torch.cuda.get_arch_list())} only: {str(e).splitlines()[0]}\n'
             'Re-run with the TORCH_INDEX for this GPU (./local_setup.sh --dry-run shows the automatic choice).')
print(f'GPU: {name}, compute capability {major}.{minor} - CUDA kernels run')
EOF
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
print(f'smoke test OK: {n / m.sample_rate:.1f}s of audio in {time.time() - t:.1f}s'
      + (' (first call includes CUDA warm-up)' if torch.cuda.is_available() else ' on the CPU'))
EOF
fi

printf '\nReady. Try: ./speak.py "Hello there"   (keep-warm server: ./tts_daemon.sh start)\n'
printf 'Agents: register %s as an MCP server (see LOCAL_SETUP.md)\n' "$PWD/tts_mcp.py"
