#!/bin/sh
# Launch CosyVoice web UI tuned for the 4GB Quadro P600.
# Extra args are forwarded to webui.py (e.g. ./run_webui.sh --port 8080)
cd "$(dirname "$0")" || exit 1
exec env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    .venv/bin/python webui.py \
    --port 50000 \
    --model_dir pretrained_models/Fun-CosyVoice3-0.5B \
    --fp16 "$@"
