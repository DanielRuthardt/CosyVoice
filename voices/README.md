# Voices

Reference clips for CosyVoice3 zero-shot voice cloning. A voice is a clip of clean speech
from one speaker, `<name>.flac` (or `.wav`), ideally 3–10 s, plus `<name>.txt` holding its
exact transcript; the model continues in that voice, accent included. CosyVoice3's
`You are a helpful assistant.<|endofprompt|>` prefix is added in code (`tts_client.voice()`).

The default is `british_male`. `TTS_VOICE=<name>` selects another voice from this directory,
for `speak.py` and for the daemon (whose default is fixed when it starts, like `TTS_MODEL`).
`speak.py --prompt FILE --prompt-text TEXT` uses any clip directly, e.g. the upstream
Chinese voice: `--prompt asset/zero_shot_prompt.wav --prompt-text
'You are a helpful assistant.<|endofprompt|>希望你以后能够做的比我还好呦。'`.

| Voice | Speaker | Source |
|---|---|---|
| `british_male` | male, 23, Southern England | VCTK 0.92 speaker p232, utterance 006 (mic2, silence-trimmed), gain −0.4 dB to a −17.5 dBFS speech level |

To add a voice: pick a quiet recording without music or reverb (the model copies background
noise too), cut 3–10 s of continuous speech, keep its level around −18 dBFS, and write the
transcript word for word.

## Attribution

`british_male` is derived from the CSTR VCTK Corpus, licensed under the Creative Commons
Attribution 4.0 International License (https://creativecommons.org/licenses/by/4.0/):
Yamagishi, Junichi; Veaux, Christophe; MacDonald, Kirsten (2019). CSTR VCTK Corpus: English
Multi-speaker Corpus for CSTR Voice Cloning Toolkit (version 0.92). University of Edinburgh,
The Centre for Speech Technology Research (CSTR). https://doi.org/10.7488/ds/2645
