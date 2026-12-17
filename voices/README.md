# Voices

Reference clips for CosyVoice3 zero-shot voice cloning. A voice is a clip of clean speech
from one speaker, `<name>.flac` (or `.wav`), ideally 3–10 s, plus `<name>.txt` holding its
exact transcript; the model continues in that voice, accent included. CosyVoice3's
`You are a helpful assistant.<|endofprompt|>` prefix is added in code (`tts_client.voice()`).
`<name>.json` describes the voice: `{"gender": "male"}` (`female`, or `neutral`; the
attribute SSML selects voices by). The MCP server names agents to fit it - "Hey, Otto here"
in a male voice, female names for female voices, gender-neutral ones for a mix
(`tts_speaker.py`). Without the file, a `_male` or `_female` name suffix counts; else the
gender is unknown, and the names are neutral.

Text without an explicit voice is spoken by language (`tts_client.voice_for_text()`, a
word-list heuristic): German text by `TTS_VOICE_DE` (default `austrian_male`; empty turns
that off), everything else by `TTS_VOICE` (default `british_male`). This applies to the MCP
tools and to `speak.py`; the daemon reads both variables when it starts, like `TTS_MODEL`.
`speak.py --prompt FILE --prompt-text TEXT` uses any clip directly, e.g. the upstream
Chinese voice: `--prompt asset/zero_shot_prompt.wav --prompt-text
'You are a helpful assistant.<|endofprompt|>希望你以后能够做的比我还好呦。'`.

| Voice | Speaker | Source |
|---|---|---|
| `british_male` | male, 23, Southern England | VCTK 0.92 speaker p232, utterance 006 (mic2, silence-trimmed), gain −0.4 dB to a −17.5 dBFS speech level; cut from first to last word (35 dB below the loudest 10 ms) with 20 ms fades and framed by 0.3 s of digital silence |
| `austrian_male` | male, adult, Austria (self-reported dialect "Österreich", no region given) | VoxForge German submission mjw-20110527-dyg, utterance de6-03 (48 kHz original, headset mic); transcript in standard spelling (VoxForge's is upper case); prepared like `british_male`, gain −1.4 dB |

Why the digital silence: the corpus file keeps ~0.65 s of room noise before the first word, and the model
copied that habit - short replies started with ~0.56 s of quiet on average, against ~0.23 s with the
framed clip (median of 5 runs each; the upstream Chinese prompt is framed the same way).

To add a voice: pick a quiet recording without music or reverb (the model copies background
noise too), cut 3–10 s of continuous speech, keep its level around −18 dBFS, frame it with
~0.3 s of digital silence, write the transcript word for word, and give the speaker's
gender in `<name>.json`.

## Attribution

`british_male` is derived from the CSTR VCTK Corpus, licensed under the Creative Commons
Attribution 4.0 International License (https://creativecommons.org/licenses/by/4.0/):
Yamagishi, Junichi; Veaux, Christophe; MacDonald, Kirsten (2019). CSTR VCTK Corpus: English
Multi-speaker Corpus for CSTR Voice Cloning Toolkit (version 0.92). University of Edinburgh,
The Centre for Speech Technology Research (CSTR). https://doi.org/10.7488/ds/2645

`austrian_male` is derived from a VoxForge (http://www.voxforge.org) German speech submission
by user "mjw", Copyright 2011 Free Software Foundation, licensed under the GNU General Public
License, version 3 or (at your option) any later version; the derived clip is under the same
license. Full text: `GPL-3.0.txt`.
