# Local Setup Notes (Quadro P600, 4GB VRAM)

Setup completed 2026-12-13. Everything below is already done — this file just documents it.

## Environment

- Python 3.10 venv at `.venv/` (created with `uv`, system Python is 3.14 which is too new)
- PyTorch 2.3.1+cu121 — CUDA works on the Pascal P600 (sm_61)
- ONNX Runtime: **CPU build** (`onnxruntime==1.18.0`). The GPU build was skipped because it
  needs system cuDNN 9, which conflicts with torch's bundled cuDNN 8. Provider-selection
  patches in `cosyvoice/cli/frontend.py` and `cosyvoice/utils/onnx.py` make this safe.
- Skipped from `requirements.txt`: `deepspeed` (training only), `tensorrt-cu12*`
  (deployment only, and TRT 10 doesn't support Pascal anyway).

## Model

- `pretrained_models/Fun-CosyVoice3-0.5B/` (~5.1GB) downloaded from HuggingFace
  (`FunAudioLLM/Fun-CosyVoice3-0.5B-2512`).

## Running (4GB VRAM requires fp16)

Always pass `--fp16` (webui) or `fp16=True` (Python API). This enables AMP autocast
**and** stores flow/hift weights in half precision (patched in `cosyvoice/cli/model.py`),
bringing usage to ~2.8–3.4GB of 4GB. Without it you get CUDA OOM during synthesis.

Recommended allocator setting (reduces fragmentation):
`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`

### TTS daemon (keep-warm server) — recommended

The model takes ~1 minute to load per `speak.py` invocation. The daemon keeps it
loaded in memory and serves synthesis over HTTP on 127.0.0.1:50777; `speak.py`
detects it automatically and skips the load entirely:

```sh
./tts_daemon.sh start     # loads model once (~1 min), then stays ready
./tts_daemon.sh status    # health check
./tts_daemon.sh logs      # follow daemon log (.daemon/tts_daemon.log)
./tts_daemon.sh stop|restart
```

With the daemon running, every `speak.py` call goes straight to synthesis
(~30s for a sentence on the P600 instead of ~90s+). Only one model instance
should run at a time (daemon OR webui) — 4GB VRAM fits exactly one.

### Speech helper (`speak.py`) — recommended for everyday use

Simple CLI that synthesizes text and plays it back (uses `pw-play`/`aplay`):

```sh
./speak.py "Hello, how are you?"        # one-shot: generate + play
./speak.py                              # interactive REPL: type lines, hear them (:q quits)
echo "long text from a pipe" | ./speak.py -   # stdin mode
```

Useful flags: `--speed 1.2`, `--no-play`, `--out DIR`, and voice cloning via
`--prompt my_voice.wav --prompt-text "transcript of that audio"`.
Default voice is the bundled Chinese-female prompt (`asset/zero_shot_prompt.wav`);
CosyVoice3 clones any language with it (cross-lingual). Only one-shot runs that
synthesize locally write WAVs to `output/` — interactive and daemon runs play
audio without saving files.
Note: model load takes ~1 minute per invocation — in interactive mode you pay it once,
and the daemon above removes that cost entirely.

Device selection (`--device auto|cpu|cuda`, default `auto`):
`auto` uses the daemon when running, else GPU if available; `cpu`/`cuda` force a
local load on that device (bypassing the daemon). `--gpu N` picks the local CUDA
device index. The daemon's own device is fixed at its startup — to run it on a
specific GPU: `CUDA_VISIBLE_DEVICES=1 ./tts_daemon.sh start`.

Backend note: this stack is CUDA-only for GPU work (PyTorch's Vulkan backend was
unmaintained and never covered CosyVoice's ops; ONNX Runtime has no official
Vulkan EP). CPU always works as a fallback.

### Using a different model

The model is just a directory under `pretrained_models/` — downloaded once, reused
by every tool, several can coexist. Selection points:

| Tool | Flag / env var |
|---|---|
| `speak.py` | `--model DIR` |
| daemon | `TTS_MODEL=DIR ./tts_daemon.sh restart` (fixed at daemon startup) |
| webui | `--model_dir DIR` |

All official checkpoints are 0.5B or smaller, so any of them fits an 8GB+ card
without the fp16 weight compression used on the P600:

```sh
# one-time download (example: CosyVoice2-0.5B)
.venv/bin/python -c "from modelscope import snapshot_download; \
    snapshot_download('iic/CosyVoice2-0.5B', local_dir='pretrained_models/CosyVoice2-0.5B')"

./speak.py --model pretrained_models/CosyVoice2-0.5B "text"
```

Note: CV3 zero-shot needs the `You are a helpful assistant.<|endofprompt|>` prefix
in the prompt transcript (already in speak.py's default); older models take the
plain transcript via `--prompt-text`.

Moving to another machine: Ampere and newer NVIDIA cards work with current torch
builds; Blackwell (RTX 50xx) needs PyTorch cu128+ (rebuild the venv). The fp16
compression is optional elsewhere — keep it only if VRAM is tight.

### Web UI

```sh
./run_webui.sh                      # serves on http://localhost:50000
# or manually:
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True .venv/bin/python webui.py \
    --port 50000 --model_dir pretrained_models/Fun-CosyVoice3-0.5B --fp16
```

### Python API

```python
from cosyvoice.cli.cosyvoice import AutoModel
m = AutoModel(model_dir='pretrained_models/Fun-CosyVoice3-0.5B', fp16=True)
for i, b in enumerate(m.inference_zero_shot('你好，世界！', 'You are a helpful assistant.<|endofprompt|>希望你以后能够做的比我还好呦。', './asset/zero_shot_prompt.wav')):
    import torchaudio; torchaudio.save(f'out_{i}.wav', b['tts_speech'], m.sample_rate)
```

Verified: 10.6s of audio synthesized, RTF ~7.6 on first run (Pascal is slow; expect
improvement on subsequent runs), peak CUDA usage 2.77GB allocated / 3.4GB process-wide.

## Rebuilding on another machine (e.g. RTX 50xx / Blackwell)

The `.venv` is **not portable** — cu121 wheels have no sm_120 kernels, so torch
there would not even see the GPU. Everything else (repo patches, scripts, model
weights) carries over. On the new machine (needs NVIDIA driver >= 570 for Blackwell):

```sh
# 1. Copy the repo from the old machine (or git clone if you have a remote).
#    Exclude the venv and runtime dirs:
rsync -a --exclude .venv --exclude .daemon --exclude output \
    <old-machine>:~/Projects/CosyVoice/ ~/Projects/CosyVoice/

cd ~/Projects/CosyVoice
uv venv --python 3.10 .venv        # or: python3.10 -m venv .venv + pip below

# 2. Dependencies from requirements.txt, minus training/deploy/GPU-ONNX extras
#    AND the torch pins (installed separately in step 3 — otherwise they would
#    downgrade to 2.3.1+cu121):
grep -viE 'deepspeed|tensorrt|onnxruntime-gpu|^--extra-index|^torch==|^torchaudio==' \
    requirements.txt > /tmp/reqs.txt
uv pip install -r /tmp/reqs.txt onnxruntime==1.18.0

# 3. PyTorch with Blackwell support (cu128+; do this last so nothing downgrades it):
uv pip install --upgrade torch torchaudio \
    --index-url https://download.pytorch.org/whl/cu128
#    (if resolution complains about missing deps, add: --extra-index-url https://pypi.org/simple)

# 4. Model weights — already copied by the rsync above, or re-download (~5.1GB):
.venv/bin/python -c "from modelscope import snapshot_download; \
    snapshot_download('FunAudioLLM/Fun-CosyVoice3-0.5B-2512', \
                      local_dir='pretrained_models/Fun-CosyVoice3-0.5B')"

# 5. Verify + smoke test:
.venv/bin/python -c "import torch; print(torch.__version__, torch.cuda.get_device_name(0))"
./speak.py "Blackwell test"       # first run loads the model (~1 min)
```

Notes:
- torchaudio >= 2.9 routes `load()`/`save()` through TorchCodec (needs FFmpeg) and removed
  `info()`. The local workflow reads/writes audio with `soundfile` instead (patched:
  `load_wav` in `cosyvoice/utils/file_utils.py`, `speak.py`, `webui.py`). Upstream scripts
  that still call `torchaudio.save` (`example.py`, `runtime/python/*/client.py`) need the
  same change before they work with torch 2.11.
- `weights_only=True` is already used in every inference `torch.load` (PyTorch >= 2.6
  flipped that default). Training scripts (`cosyvoice/bin/`) still use the old style.
- On 8GB+ cards the fp16 weight compression is optional; `speak.py`/the daemon
  enable it automatically when CUDA is present, which is fine to keep (less VRAM,
  same quality in practice).
- Keep `onnxruntime` CPU-only here too — the GPU build needs system cuDNN 9 and
  conflicts with torch's bundled cuDNN; the provider-check patches handle this.
- Everything else (`tts_daemon.sh`, `run_webui.sh`, allocator settings) works unchanged.

## Known caveats

- **wetext text-normalization frontend**: its FST files download from ModelScope, which
  rate-limited/blocked this machine ("操作过于频繁" / auth errors). Synthesis still works —
  Fun-CosyVoice3 normalizes numbers/symbols natively in the LLM. The frontend retries on
  every startup; if you see `no frontend is avaliable` in logs, it will fix itself once
  ModelScope unblocks (or run from a network that isn't blocked).
- **VRAM contention**: any other GPU process (e.g. LM Studio / llama-server) must be
  stopped before loading CosyVoice — weights alone need ~2.6GB.
- If you ever OOM anyway: also cast the LLM to half (`self.llm.half()` after load in
  `cosyvoice/cli/model.py`) or offload flow/hift to CPU (slower).

## Git

Local compatibility patches are committed on `main` (commit `3a1c898`). Repo-local git
identity is set to a placeholder (`Daniel <daniel@localhost>`) — change with:
`git config user.name/user.email`.