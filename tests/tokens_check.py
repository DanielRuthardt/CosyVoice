#!/usr/bin/env python3
"""Check that a change to the model code (a speed patch, say) leaves its output unchanged: the
speech tokens of fixed texts and seeds must stay identical. Run `save` before the change and
`compare` after it, on the same machine - the tokens depend on the GPU and the PyTorch build.

    .venv/bin/python tests/tokens_check.py save /tmp/tokens.json
    ... change the code ...
    .venv/bin/python tests/tokens_check.py compare /tmp/tokens.json
"""
import json
import os
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
os.chdir(REPO)

import torch  # noqa: E402

import tts_client  # noqa: E402
from cosyvoice.cli.cosyvoice import AutoModel  # noqa: E402
from cosyvoice.utils.common import set_all_random_seed  # noqa: E402

RUNS = [('british_male', 'Speaking of voices, this test sentence is long enough to show where the time '
                         'really goes. It has a second sentence as well, so the model produces several seconds of audio.'),
        ('austrian_male', 'Kurzer deutscher Satz, damit auch eine zweite Sprache geprüft wird.')]
SEEDS = (1, 2, 3)

if len(sys.argv) != 3 or sys.argv[1] not in ('save', 'compare'):
    sys.exit(__doc__)
mode, path = sys.argv[1:]
t0 = time.perf_counter()
model = AutoModel(model_dir='pretrained_models/Fun-CosyVoice3-0.5B', fp16=torch.cuda.is_available())
print(f'model loaded in {time.perf_counter() - t0:.1f}s', flush=True)

captured = []
llm_job = model.model.llm_job


def capturing_llm_job(*args, **kwargs):  # args: text, prompt_text, prompt_token, embedding, uuid[, stop]
    llm_job(*args, **kwargs)
    captured.append(list(model.model.tts_speech_token_dict[args[4]]))


model.model.llm_job = capturing_llm_job
tokens = {}
for voice, text in RUNS:
    prompt_wav, prompt_text = tts_client.voice(voice)
    for seed in SEEDS:
        set_all_random_seed(seed)
        captured.clear()
        for _ in model.inference_zero_shot(text, prompt_text, prompt_wav, stream=False):
            pass
        tokens[f'{voice}/{seed}'] = [t for segment in captured for t in segment]
total = sum(map(len, tokens.values()))

if mode == 'save':
    with open(path, 'w') as f:
        json.dump({'torch': torch.__version__, 'tokens': tokens}, f)
    print(f'saved {len(tokens)} seeded runs ({total} speech tokens) to {path}')
    sys.exit(0)
with open(path) as f:
    saved = json.load(f)
differing = [run for run in tokens if tokens[run] != saved['tokens'].get(run)]
for run in differing:
    old, new = saved['tokens'].get(run) or [], tokens[run]
    first = next((i for i, (a, b) in enumerate(zip(old, new)) if a != b), min(len(old), len(new)))
    print(f'{run}: differs from token {first} on ({len(old)} saved, {len(new)} now)')
print(f'{len(tokens) - len(differing)}/{len(tokens)} seeded runs produce identical speech tokens ({total} tokens)')
sys.exit(1 if differing else 0)
