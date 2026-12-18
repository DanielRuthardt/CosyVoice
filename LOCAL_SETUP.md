# Local Setup Notes

This checkout adds a local text-to-speech setup to upstream Fun-CosyVoice3. It started on
2026-12-13 on a Quadro P600 (Pascal, 4GB) and has run on an RTX 5060 Laptop GPU
(Blackwell, 8GB) since 2026-12-14. `./local_setup.sh` builds the environment for the GPU
it finds: NVIDIA from Maxwell to Blackwell through CUDA, other GPUs (AMD, Intel) through
Vulkan, else the CPU (see [Rebuilding on another machine](#rebuilding-on-another-machine)).
The current state is tested on the RTX 5060 only, the Vulkan backend through NVIDIA's
Vulkan driver: it has not run on an AMD or Intel card yet.

What it adds:
- `local_setup.sh`: one-step, re-runnable environment build (venvs, model download, checks)
- `tts_daemon.py`, `tts_daemon.sh`: keep the model loaded; speech is streamed on GPUs fast
  enough for it
- `tts_vulkan.py`: the Vulkan backend, for GPUs without CUDA (see
  [Vulkan backend](#vulkan-backend-amd-intel-and-other-gpus-without-cuda))
- `speak.py`: speech from the command line; `tts_mcp.py`: MCP server, so agents can speak
  (a spoken summary of each turn, unless turned off; "Hey, Otto here, working on ..." when
  the speaker changes, see `tts_speaker.py`); `opencode-plugin/`: `/speech off|on|name`
  per OpenCode session
- `voices/`: a British English and an Austrian German voice, chosen by the text's language
- `tts_text.py`: rewrites the numbers the model misreads, per language
- patches to upstream code, each marked `# local patch:` (listed under [Git](#git))
- `tests/`: unit tests, an MCP end-to-end suite, a speech-token check

## Environment

- Python 3.12 venvs, created with `uv`: `.venv/` for the TTS stack, `.venv-mcp/` for the
  MCP server. The Vulkan backend's packages need 3.11 or newer, and 3.10 (used until
  2026-12-17) reached its end of life in October 2026; both give the same speech tokens.
- PyTorch 2.11.0 in the build for the GPU: `+cu126` (Maxwell, Pascal, Volta), `+cu128`
  (Turing to Blackwell) or `+cpu`, picked by `local_setup.sh`. The original P600 venv had
  2.3.1+cu121.
- ONNX Runtime: **CPU build** 1.32.0 (requirements.txt: 1.18.0) plus its WebGPU plugin
  (`onnxruntime-ep-webgpu` 0.6.0) for the Vulkan backend. With CUDA, it only analyses voice
  prompts. Its CUDA build needs a system cuDNN 9, which clashed with the cuDNN 8 bundled with
  the original torch. Provider-selection patches in `cosyvoice/cli/frontend.py` and
  `cosyvoice/utils/onnx.py` make this safe.
- Skipped from `requirements.txt`: `deepspeed` (training only), `tensorrt-cu12*`
  (deployment only, and TRT 10 doesn't support Pascal anyway), `grpcio` (only for the gRPC
  example server; 1.57 does not build on Python 3.12).

## Model

- `pretrained_models/Fun-CosyVoice3-0.5B/` (~5.1GB) downloaded from HuggingFace
  (`FunAudioLLM/Fun-CosyVoice3-0.5B-2512`).

## Running (4GB VRAM requires fp16)

Always pass `--fp16` (webui) or `fp16=True` (Python API). This enables AMP autocast
**and** stores flow/hift weights, plus the LLM's linear layers, in half precision (patched
in `cosyvoice/cli/model.py`), bringing usage to ~2.8–3.4GB of 4GB. Without it you get CUDA
OOM during synthesis.

LLM decoding is also patched for speed without changing its output (same speech tokens for
the same seed, checked): it runs only the decoder stack instead of also computing the unused
text-vocabulary head (`cosyvoice/llm/llm.py`), keeps the linear weights in fp16 so autocast
need not convert them, and samples without a GPU sync per candidate
(`cosyvoice/utils/common.py`). On the RTX 5060: 11.8 → 6.8 ms per generated speech token.

Recommended allocator setting (reduces fragmentation):
`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`

### TTS daemon (keep-warm server) — recommended

Without the daemon, every `speak.py` invocation loads the model (~1 minute on the P600,
~10 s on the RTX 5060). The daemon keeps it loaded in memory and serves synthesis over
HTTP on 127.0.0.1:50777; `speak.py` detects it automatically and skips the load entirely:

```sh
./tts_daemon.sh start     # loads the model once (P600 ~1 min, RTX 5060 ~15 s), then stays ready
./tts_daemon.sh status    # health check
./tts_daemon.sh logs      # follow daemon log (.daemon/tts_daemon.log)
./tts_daemon.sh stop|restart
```

With the daemon running, every `speak.py` call goes straight to synthesis
(~30s for a sentence on the P600 instead of ~90s+). Only one model instance
should run at a time (daemon OR webui) — 4GB VRAM fits exactly one.

`start` is safe to run concurrently (a lock lets only one caller launch the model) and
detaches the daemon into its own session, so it outlives the terminal or agent that
started it; `start --no-wait` returns right after launching. The MCP server below starts
it that way.

Voices (prompt audio + transcript) are analysed once and then cached, the default one at
startup; a short warm-up synthesis at startup takes the one-time CUDA warm-up (~2 s), so
even the first request is fast.

`TTS_BACKEND` picks where the model runs: `cuda` (also PyTorch's ROCm builds), `vulkan`
(see [Vulkan backend](#vulkan-backend-amd-intel-and-other-gpus-without-cuda)), `cpu`, or
`auto` (default): CUDA if PyTorch sees a GPU, else Vulkan if `local_setup.sh` set it up,
else the CPU. `/health` reports `backend` and `device`. A venv built elsewhere
(`VENV=... ./local_setup.sh`) runs the daemon and `speak.py` with `TTS_VENV=...`.

Besides `/tts` (a complete WAV), `/tts/stream` sends raw 16-bit PCM while it is generated:
`speak.py` and the MCP server pipe it straight into the player, so speech starts after
~0.6 s instead of after the whole text. That needs a device that generates faster than it
plays. The warm-up synthesis measures this (`rtf` in the log and in `/health`: synthesis
seconds per audio second), and the daemon offers streaming only up to 0.8. Measured: RTX
5060 0.24 with CUDA, 0.57–0.79 through Vulkan, this laptop's CPU 6.2; the P600 needed ~7.6
on a first run with the original code. Slower devices get the complete WAV: speech starts
later, but without gaps. `TTS_STREAM=on|off ./tts_daemon.sh restart` overrides the
measurement on a GPU; a CPU never streams.

A request stops early when it is cancelled (`POST /cancel` with the `request_id` it was sent
with; the MCP server does that when a call is interrupted) or when its client goes away (a
killed process, Ctrl-C): at once while the model still generates speech tokens, otherwise
after the audio of the current sentence. Without that, a slow device would finish a
cancelled text for nobody before the next request got its turn — on this laptop's CPU 1 to
2 minutes for the four sentences of the long test text. `/health` shows `busy` while it
synthesizes.

### Speech helper (`speak.py`) — recommended for everyday use

Simple CLI that synthesizes text and plays it back (raw PCM into `pw-play`, else `aplay`;
`TTS_PLAYER` overrides that: a command reading 16-bit mono PCM from stdin, with `{rate}`
replaced by the sample rate):

```sh
./speak.py "Hello, how are you?"        # one-shot: generate + play
./speak.py                              # interactive REPL: type lines, hear them (:q quits)
echo "long text from a pipe" | ./speak.py -   # stdin mode
```

Useful flags: `--speed 1.2`, `--no-play`, `--out DIR`, and voice cloning via
`--prompt my_voice.wav --prompt-text "You are a helpful assistant.<|endofprompt|>transcript"`.
Voices are chosen by language (`voices/README.md`): German text is spoken by
`voices/austrian_male` (a VoxForge volunteer, GPL-3.0+), everything else by
`voices/british_male` (a southern-English VCTK speaker, CC BY 4.0). Both were chosen by ear
on 2026-12-16 to replace the upstream Chinese-female prompt (`asset/zero_shot_prompt.wav`),
whose accent carried into English and German. `TTS_VOICE` / `TTS_VOICE_DE` select other
voices from `voices/` (for the daemon, and so for MCP agents: when it starts). Only one-shot runs that
synthesize locally write WAVs to `output/` — interactive and daemon runs play
audio without saving files. Through the daemon the audio is streamed into the player (on a
GPU fast enough for it, see above), so it starts after ~0.6 s.
Note: without the daemon, each invocation loads the model (P600 ~1 minute, RTX 5060
~10 s) — in interactive mode you pay it once, and the daemon above removes that cost
entirely.

Device selection (`--device auto|cpu|cuda|vulkan`, default `auto`):
`auto` uses the daemon when running, else the best local backend (CUDA, else Vulkan, else
the CPU); `cpu`/`cuda`/`vulkan` force a local load with that backend (bypassing the
daemon). `--gpu N` picks the local CUDA device index. The daemon's own device is fixed at
its startup — to run it on a specific GPU: `CUDA_VISIBLE_DEVICES=1 ./tts_daemon.sh start`
(Vulkan: `TTS_VULKAN_ADAPTER`, see below).

### Vulkan backend (AMD, Intel and other GPUs without CUDA)

Without CUDA, `tts_vulkan.py` runs the two networks that take 94% of the CPU's time (the
LLM's Qwen2 decoder stack 45%, the flow-matching estimator 49%), and the convolution stack of
the HiFT vocoder, on any GPU with a Vulkan driver: ONNX Runtime's WebGPU plugin
(`onnxruntime-ep-webgpu`) drives it through Dawn, Google's WebGPU implementation, on Vulkan —
Mesa's RADV for AMD cards. The LLM runs with int8 weights (built by onnxruntime-genai's model
builder) and keeps its KV cache on the GPU; the estimator runs in fp16, the vocoder in fp32
(in fp16 it overflows). Everything else stays in PyTorch on the CPU: the text frontend,
sampling, embeddings, the flow's encoder, the vocoder's f0 predictor and source signal.
Chosen over ROCm, whose support list (ROCm 7.2) leaves out the Radeon RX 6000 cards:
PyTorch's ROCm build has kernels for the RX 6800 (gfx1030), but the RX 6600 XT (gfx1032)
runs only with `HSA_OVERRIDE_GFX_VERSION=10.3.0`, with crashes reported, and the wheel is
6 GB. A ROCm build still works where ROCm does
(`TORCH_INDEX=https://download.pytorch.org/whl/rocm7.2`), as the `cuda` backend.

`./local_setup.sh` sets it up on machines without an NVIDIA GPU: PyTorch's CPU build, and,
if Vulkan finds a discrete GPU, the ONNX export (about 40 s, 1.1 GB in
`pretrained_models/Fun-CosyVoice3-0.5B/vulkan/`, made again when the model's files change)
and a check of the GPU's results. It needs the Vulkan loader and a driver (Debian/Ubuntu:
`sudo apt install libvulkan1 mesa-vulkan-drivers`). By hand:

```sh
./tts_vulkan.py devices   # Vulkan's devices and the one the backend uses
./tts_vulkan.py export    # the ONNX files, for pretrained_models/Fun-CosyVoice3-0.5B or a given model dir
./tts_vulkan.py check     # the GPU's results against PyTorch's on the CPU, and its speed; fails if they differ
```

The first discrete GPU is used, counted the way Dawn counts adapters (discrete GPUs, then
integrated ones, then CPU renderers like llvmpipe); `TTS_VULKAN_ADAPTER=N` picks adapter N
from the `devices` list. Integrated GPUs only on request: this laptop's (Intel Arrow Lake)
was slower than its CPU. ONNX Runtime's own device list is not used for the choice: it
calls only NVIDIA GPUs discrete.

Measured on the RTX 5060 Laptop GPU through Vulkan (2026-12-17; no AMD card was at hand):

| | Vulkan | CUDA (fp16) | CPU (Core Ultra 7 255HX) |
|---|---|---|---|
| LLM, per speech token | 5.9 ms (4.9 ms on the GPU) | 6.8 ms | 131 ms |
| synthesis RTF, warm daemon, 4–17 s of speech | 0.38–0.47 | 0.22–0.25 | 6.2–12.6 |
| streaming: first audio after | ~1.5 s (warm-up RTF 0.57–0.79) | ~0.6 s | off: the whole text |

Of 9.8 s of speech (RTF 0.43), the LLM took 1.4 s, the flow 2.0 s (1.9 s of it the
estimator on the GPU) and the HiFT vocoder 0.25 s (1.6–1.8 s on the CPU). Streamed, a long
sentence can outrun the GPU: 16.8 s of speech stalled for 0.2 s in total; shorter texts did
not stall. This GPU is near the streaming threshold of 0.8, so a daemon start may also
measure more and not stream. Against PyTorch, the estimator differs by 0.0055 (relative),
the vocoder by 0.00004, and the int8 LLM picks the same top speech token in 99% of the
steps of a real generation — the rest is rounding, but enough that a given seed gives
different speech than with CUDA. The MCP end-to-end suite passes on it (23/23, with
`--cold` 27/27). For tests on an NVIDIA machine: a CPU-build venv
(`VENV=.venv-vulkan TORCH_INDEX=https://download.pytorch.org/whl/cpu ./local_setup.sh`),
then `TTS_VENV=.venv-vulkan ./tts_daemon.sh restart`.

**A rare crash at exit.** In the tests of 2026-12-17, a script that loads the model with the
Vulkan backend, synthesizes and exits ended once with glibc's "double free or corruption",
after all of its work: in 1 of its 9 runs, and in none of the other test programs, nor when
the 7 Vulkan daemons of the tests stopped. The cause was not found; most likely Python's
final cleanup released ONNX Runtime's GPU sessions in a bad order. Since then,
`tts_vulkan.py` closes them itself at exit, before that cleanup, and 12 of 12 runs of the
script ended cleanly; as the crash was rare, that is no proof. It can only hit a process as
it ends: the daemon at a stop or restart (the message would end `.daemon/tts_daemon.log`),
`speak.py --device vulkan`, `./tts_vulkan.py check` or `export`, and the smoke test of
`./local_setup.sh`, which would then stop after "smoke test OK" - run it again. Speech itself
is not affected.

### MCP server for agents (`tts_mcp.py`)

Gives MCP clients (OpenCode, Claude Code, ...) text-to-speech through the daemon: tool
`speak` says text out loud (streamed on a fast GPU: playback starts after ~0.6 s) and returns once it
has been played, or at once with `wait=false`: the speech then plays in the background while
the agent goes on working. `synthesize_to_file` writes a WAV instead (default: `output/mcp_*.wav`). Every agent session runs its own
small copy of the server (stdio, no torch), and all copies share the one daemon:

- No daemon running? The first tool call starts it (`tts_daemon.sh start --no-wait`, so
  concurrent agents still load only one model) and reports progress while the model loads.
- The daemon stays loaded after the agent exits; later calls from any agent reuse it.
  `./tts_daemon.sh stop` frees the VRAM.
- Speech is queued, never overlapping: an agent's own speech in call order, several agents'
  in turns. Interrupting a call, or quitting the agent, stops its playback and the daemon's
  work on it. Background speech has no call left to interrupt: it plays to the end, unless
  the agent session ends. If it fails, the agent's next `speak` call says so.

**Spoken summaries.** The server's instructions, which MCP clients add to the agent's system
prompt, ask for a spoken summary at the end of each turn, with `wait=false`, in Simplified
Technical English (ASD-STE100, the controlled language of maintenance manuals): at most three
short sentences, active voice, one fact per sentence, the result first, then what the user
must do or decide; numbers as words; the language of the conversation. Listeners cannot
re-read, so short, unambiguous sentences work better than the written answer read aloud.
Progress notes only on request; subagents do not speak. `TTS_MCP_SUMMARIES=off` leaves this
out, and the agent speaks only when asked to. In OpenCode, `/speech off` turns it off for
one session (see below).

**Who is speaking.** With several agents at work, speech starts with the speaker's name and
project whenever the speaker changes: "Hey, Otto here, working on Cosy Voice." (for German
text: "Hallo, hier ist Otto, ich arbeite an Cosy Voice."). Also after 10 minutes of silence,
and after a change of name; never before every summary of the same agent. Details
(`tts_speaker.py`):

- The name belongs to the agent session: OpenCode sends the session ID with each tool call
  (MCP `_meta`), so the sessions in one directory, which share one MCP server, still get
  separate names. Clients that send no ID start one server per session; the name then
  belongs to that server process. Names are first names spelled alike in English and
  German, chosen to fit the voices' gender (`voices/<name>.json`, see `voices/README.md`):
  19 male ones (Otto, Emil, Hugo, ...) for the two male voices here, 10 female ones (Ida,
  Greta, ...) for female voices, 10 neutral ones (Alex, Kim, Robin, ...) for a mix. Of three
  takes per language, Whisper heard each name right in at least five. A name stays with its
  session - unless the voices change gender, then it gets a fitting one; another agent that
  spoke in the last 12 hours never gets the same one. In OpenCode, `/speech name Max` sets
  one (see below).
- The project is the Git checkout of the server's working directory, else the directory, as
  it is spoken: "office-pi" → "office pi", "CosyVoice" → "Cosy Voice"; none in the home
  directory ("Hey, Otto here.").
- The announcement and the speech are one utterance. If another agent speaks first, after
  the speech was already sent, the announcement is synthesized on its own in the playback
  turn, and the speech starts a moment later.
- `TTS_MCP_ANNOUNCE=always` announces every speech, `off` never. The shared state is in
  `.daemon/speakers.json` (names, last speaker) and `.daemon/speaker-names/` (chosen names).
- `tts_mcp.py --introduce SESSION_ID [--again] [--sample TEXT]` says the announcement alone,
  at once, in the working directory's project and the sample's language ("Hey, Otto here
  again, ..."), and prints the name first. The OpenCode plugin runs it when a session
  starts or is back after a break (see below); the agent's next speech then goes without
  the name.

Register it once per client, as a stdio server with the absolute path (run from the repo):

```sh
opencode mcp add tts --global -- "$PWD/tts_mcp.py"
claude mcp add --scope user tts -- "$PWD/tts_mcp.py"
```

It runs in its own venv, `.venv-mcp` (official MCP Python SDK, `mcp==2.3.0`, built by
`./local_setup.sh`): the SDK needs newer pydantic/uvicorn than requirements.txt pins for
the TTS stack. `tts_mcp.py` re-execs itself there and speaks both the classic MCP
handshake and the stateless 2026-07-28 revision. Settings are environment variables
(`--env K=V` for `opencode mcp add`, `-e K=V` for `claude mcp add`):

| Variable | Default | Meaning |
|---|---|---|
| `TTS_MCP_AUTOSTART` | `lazy` | `lazy`: start the daemon on first use; `eager`: as soon as an agent session starts; `off`: never |
| `TTS_MCP_START_TIMEOUT` | `300` | seconds a call waits for the model to load |
| `TTS_MCP_MAX_CHARS` | `2000` | longest accepted text |
| `TTS_MCP_SUMMARIES` | `on` | `on`: the instructions ask for spoken summaries (see above); `off`: they don't |
| `TTS_MCP_ANNOUNCE` | `change` | `change`: announce the speaker when it changes (see above); `always`; `off` |
| `TTS_PLAYER` | `pw-play`, else `aplay` | playback command reading raw 16-bit mono PCM from stdin, `{rate}` = sample rate (shared with `speak.py`) |

The first call after a reboot waits while the daemon loads the model (10–20 s); the MCP
server reports progress meanwhile.

### Speech per session in OpenCode (`/speech`)

Spoken summaries are on in every session. The OpenCode plugin in `opencode-plugin/` adds a
command to turn them off for one session, and to name its speaker:

```text
/speech off         no speech in this session
/speech on          speech again
/speech             toggle (in the TUI: type "/speech " with a space, or press Enter twice)
/speech name        which name this session speaks as
/speech name Max    speak as Max (letters; spaces, hyphens and apostrophes between them)
/speech name auto   the automatic name again
```

A toast confirms each one ("Spoken summaries are now off in this session.", "This session
now speaks as Max."). The next speech after a new name announces it. A chosen name is a
file, `.daemon/speaker-names/<session ID>`, which the MCP server reads (unused for 7 days,
it is removed).

**Introductions.** At your first prompt in a session, and at the first one after a break of
three hours, the session's speaker introduces itself at once, while the agent starts to
work: "Hey, Otto here, working on Cosy Voice." or "Hey, Otto here again, ..." (in the
prompt's language), with the toast "This session speaks as Otto." in that window - so you
know who is who before the first summary. Sessions from before the plugin count as back
after a break. Not in subagent sessions, nor where speech is off. The plugin runs
`tts_mcp.py --introduce` in the background (your prompt does not wait for it) and appends
each introduction, and any error, to `.daemon/introductions.log`. Plugin options:
`"introduce": false` turns this off, `"introduceAfter": 8` sets the break in hours.

Off is stored with the session, and new sessions start with speech on. It means:

- a session permission rule denies the `tts_*` tools: OpenCode hides them from the agent and
  drops the MCP server's instructions with the summary rule from its prompt; subagent
  sessions started later inherit the rule
- a session instruction entry tells the agent that speech is off, and that `/speech on`
  turns it on again

The plugin has a server part (`index.ts`: the command, which works in every OpenCode client)
and a TUI part (`tui.ts`: the toast; OpenCode has no API for a server plugin to show one, so
the command stamps the session's metadata and the TUI reacts to that). Global configuration
(`~/.config/opencode/opencode.json`), next to the `tts` MCP server:

```jsonc
{
  "plugins": ["/path/to/CosyVoice/opencode-plugin"],
  // with options: { "package": "/path/to/CosyVoice/opencode-plugin",
  //                 "options": { "server": "voice", "introduce": true, "introduceAfter": 3 } }
  "agents": {  // subagents never speak, even when their parent session does
    "general": { "permissions": [{ "action": "tts_*", "resource": "*", "effect": "deny" }] },
    "explore": { "permissions": [{ "action": "tts_*", "resource": "*", "effect": "deny" }] }
  }
}
```

OpenCode loads the plugin on save; `opencode plugin list` shows it as `cosyvoice.speech`.
Checked on 2026-12-17 with OpenCode 2.5.1: through the API, `/speech off`, `OFF` again,
toggling and `on` set and clear the rule and the entry, `name`, `name Anna-Lena`, `name
auto` show, store and remove the name, and wrong arguments (`loud`, `name R2D2`) are
refused; in the TUI, all four on/off messages appear; with speech off, the session's model
context (`/api/experimental/session/<id>/context/raw`) lacks the MCP server's instructions
and the `tts` tools, and contains the note instead; in a live session, `/speech name Ida`
made the next speech begin "Hey, Ida here, working on Cosy Voice.", and `name auto` brought
the automatic name back. Introductions, through the API in scratch sessions whose model
(LM Studio, not running) fails at once, so that nothing is generated: the first prompt
brought "Hey, Otto here, working on Cosy Voice." and the toast, a second prompt right after
nothing; with `"introduceAfter": 0`, it brought "Hey, Ida here again, working on Cosy Voice."
(the names did not follow the voices' gender yet). With them, this session's "Anna" became
"Oliver" at its next speech, which announced the new name.

### Numbers

Fun-CosyVoice3 reads digits itself, in context and in the text's language ("Der 3. Versuch"
→ "der dritte Versuch", "0,7" → "null Komma sieben", "€60" → "sixty euros"), so the frontend
leaves them to it (local patch; upstream spelled every digit run out in English, German text
included). `tts_text.py` handles what the model still got wrong. The daemon applies it to every
request, so MCP agents get it too, and `speak.py` applies it when synthesizing locally. German
text (detected as for the voice) gets the German rules, other text the English ones:

| Model alone | Example | Sent as (German / English) |
|---|---|---|
| 5+ digits garbled | 12345, 50777 | "zwölftausend dreihundertfünfundvierzig" / "12,345" |
| x/y read as two numbers | 24/24 | "24 von 24" / "24 of 24" |
| s, ms, min, h read as letters | 15 s, 250 ms | "15 Sekunden" / "15 seconds" |
| German decimal point read as thousands | 2.5 → "2005", 2.3 GB → "2003 GB" | "2,5" — not after Python, Version, …, nor in dates ("am 2.5.") |
| German clock times garbled | 14:30 Uhr, 9:05 Uhr | "14 Uhr 30", "9 Uhr 5" |
| German "1" before a noun | "eins Datei", "ein Warnung" | "eine Datei", "nach einer Sekunde" (gender guessed from the noun's ending) |

Checked with Whisper transcripts of three takes per sentence through the daemon (2026-12-16):
every number was right in 87 of 90 German and 38 of 42 English takes (41 of 42 in an earlier
run). The upstream frontend had read every German number in English and broken English ones
like "21st", "2.3.0" and "€60". Whisper cannot tell German from English number words, so the
language was checked by ear. Not covered: the accusative ("ein Test" where German needs
"einen Test"), product versions not preceded by a known word ("mcp 2.3" is read "zwei Komma
drei"), IDs with a leading zero or 16+ digits (from 5 digits on, the frontend spells them out
in English). With
`COSYVOICE_WETEXT=1`, wetext's English rules run on German text first. Tests:
`tests/test_tts_text.py` (see "Tests").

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
plain transcript via `--prompt-text`. The Vulkan backend handles Fun-CosyVoice3 models
only (Qwen2 LLM, DiT flow; `./tts_vulkan.py export DIR` once per model); there, other
models run on the CPU.

Moving to another machine: rebuild the venv with `./local_setup.sh`, which picks the
PyTorch build for that GPU (see "Rebuilding on another machine"). The fp16 compression
is optional on cards with more VRAM — keep it only if VRAM is tight.

### Web UI

```sh
./run_webui.sh                      # serves on http://localhost:50000
# or manually:
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True .venv/bin/python webui.py \
    --port 50000 --model_dir pretrained_models/Fun-CosyVoice3-0.5B --fp16
```

### Python API

```python
import soundfile
from cosyvoice.cli.cosyvoice import AutoModel
m = AutoModel(model_dir='pretrained_models/Fun-CosyVoice3-0.5B', fp16=True)
for i, b in enumerate(m.inference_zero_shot('你好，世界！', 'You are a helpful assistant.<|endofprompt|>希望你以后能够做的比我还好呦。', './asset/zero_shot_prompt.wav')):
    soundfile.write(f'out_{i}.wav', b['tts_speech'].numpy().T, m.sample_rate)  # 16-bit PCM WAV
```

Verified: 10.6s of audio synthesized, RTF ~7.6 on first run (Pascal is slow; expect
improvement on subsequent runs), peak CUDA usage 2.77GB allocated / 3.4GB process-wide.

## Rebuilding on another machine

The `.venv` is **not portable**: each PyTorch build has GPU code for a fixed range of GPU
generations, and no single build covers both the P600 and the RTX 5060. Everything else
(repo patches, scripts, model weights) carries over. `./local_setup.sh` picks the build
from the GPU's compute capability (`nvidia-smi`); `./local_setup.sh --dry-run` shows the
choice without installing anything, and `TORCH_INDEX=<url>` overrides it:

| GPU (compute capability) | PyTorch 2.11.0 build | NVIDIA driver |
|---|---|---|
| Maxwell, Pascal, Volta (5.0–7.0): GTX 9xx/10xx, Quadro P600, Titan V | `+cu126`, the last CUDA build with kernels for them | 525 to 580 (the 580 series is their last) |
| Turing to Hopper (7.5–9.0): RTX 20xx/30xx/40xx, T4, A100 | `+cu128` (`+cu126` works too) | 525 or newer |
| Blackwell (10.0, 12.0): RTX 50xx | `+cu128` | 570 or newer |
| Kepler and older (below 5.0) | none: the script stops | – |
| no NVIDIA GPU | `+cpu`, plus the [Vulkan backend](#vulkan-backend-amd-intel-and-other-gpus-without-cuda) if Vulkan finds a discrete GPU (AMD, Intel); else the CPU alone (slow) | – (Vulkan: Mesa or the vendor's driver) |

Checked on 2026-12-16 by installing the builds: `+cu126` has kernels for sm_50 to sm_90
(sm_60 covers the P600's 6.1), `+cu128` for sm_75 to sm_120. With a build that lacks
kernels for the GPU, torch still lists the GPU and fails only at the first operation
("no kernel image is available"), so the script's verify step runs one and stops with a
clear message. The CPU build passed the smoke test about 8× slower than real time (on
this laptop's CPU). On the new machine:

```sh
# 1. Copy the repo from the old machine (or git clone --recursive if you have a remote).
#    Exclude the venv and runtime dirs:
rsync -a --exclude .venv --exclude .venv-mcp --exclude .daemon --exclude output \
    <old-machine>:~/Projects/CosyVoice/ ~/Projects/CosyVoice/
cd ~/Projects/CosyVoice

# 2. Build the venv, fetch the model if missing (from HuggingFace), run a smoke test.
#    Idempotent; ~1-2 min with a warm uv cache. Needs `uv` on PATH — the devbox
#    shell provides it (devbox.json, auto-loaded by direnv via .envrc). Without an NVIDIA
#    GPU it also sets up the Vulkan backend (needs libvulkan1 and mesa-vulkan-drivers).
./local_setup.sh

# 3. Use it:
./speak.py "Setup test"
```

Verified 2026-12-14 on an RTX 5060 Laptop GPU (Blackwell sm_120, 8GB, driver 620):
torch 2.11.0+cu128, model load ~7–12s, first synthesis ~20s (one-time CUDA warm-up),
then RTF ~0.6–0.7, peak VRAM ~3.3GB.

After the speed work of 2026-12-16 (warm daemon, 10 s of English speech): first streamed
audio after ~0.6 s (before: 4.1 s, no streaming), a complete WAV in 2.2 s (RTF 0.22, before
0.39), daemon start ~15 s including the warm-up synthesis (before: 10–97 s, depending on
ModelScope), daemon VRAM ~2.3 GB.

Why `local_setup.sh` is more than `pip install -r requirements.txt` (each of these broke
the earlier manual recipe):
- **torch first, then pinned**: `openai-whisper==20231117` declares `triton<3`, so resolving
  requirements.txt pulls torch back to 2.3.1 (no Blackwell kernels). The script installs
  torch from the chosen index first, pinned to the exact build (`2.11.0+cu126`: a plain
  `==2.11.0` is satisfied by a build for another GPU, so a re-run would keep that one),
  constrains everything else to it and overrides whisper's triton cap — CosyVoice only
  uses whisper's mel features and tokenizer, never its triton kernels. `uv pip check`
  still reports that whisper/triton mismatch: expected. Builds without triton (CPU, ROCm)
  keep whisper's out: with its triton 2, importing transformers fails ("No module named
  'triton.backends'").
- **onnxruntime 1.32 and protobuf 4.25.9**: requirements.txt pins onnxruntime 1.18 and
  protobuf 4.25; the Vulkan backend's WebGPU plugin needs onnxruntime 1.24.4 or newer, and
  that needs protobuf 4.25.8 or newer. With either onnxruntime, the CUDA path gives the same
  speech tokens.
- **`setuptools<82` for sdist builds**: whisper's `setup.py` imports `pkg_resources`, which
  setuptools >= 82 removed (`No module named 'pkg_resources'`). There is no `pkg_resources`
  package to install; constraining the build environment is the fix.
- **system compiler for pyworld**: inside the devbox shell CC/CXX/ld are Nix's toolchain,
  which bakes `/nix/store` RUNPATHs into the extension; the script builds with /usr/bin/gcc.
- **Matcha-TTS import path**: `cosyvoice` imports `matcha.*` from the submodule; the script
  adds a `.pth` file to the venv (permanent form of FAQ.md's PYTHONPATH tip). Don't
  `pip install -e third_party/Matcha-TTS` with its deps — its pins (diffusers 0.25,
  gradio 3.x, ...) clash with CosyVoice's.

Notes:
- torchaudio >= 2.9 routes `load()`/`save()` through TorchCodec (needs FFmpeg) and removed
  `info()`. The local workflow reads/writes audio with `soundfile` instead (patched:
  `load_wav` in `cosyvoice/utils/file_utils.py`, `speak.py`, `webui.py`, the Python API
  example above, and the training data path: `cosyvoice/dataset/processor.py`,
  `tools/extract_*.py`, the LibriTTS recipe's `local/prepare_reject_sample.py`). Upstream
  scripts that still call `torchaudio.save` (`example.py`, `runtime/python/*/client.py`)
  need the same change before they work with torch 2.11.
- `weights_only=True` is already used in every inference `torch.load` (PyTorch >= 2.6
  flipped that default). Training scripts (`cosyvoice/bin/`) still use the old style.
- On 8GB+ cards the fp16 weight compression is optional; `speak.py`/the daemon
  enable it automatically when CUDA is present, which is fine to keep (less VRAM,
  same quality in practice).
- Keep `onnxruntime` CPU-only here too — the GPU build needs system cuDNN 9 and
  conflicts with torch's bundled cuDNN; the provider-check patches handle this.
- Everything else (`tts_daemon.sh`, `run_webui.sh`, allocator settings) works unchanged.

## Tests

```sh
.venv/bin/python -m unittest discover -v tests      # unit tests, ~2 s
.venv-mcp/bin/python tests/e2e_mcp.py               # MCP server end to end; needs the daemon running
.venv-mcp/bin/python tests/e2e_mcp.py --cold        # also the autostart: stops the daemon first
.venv/bin/python tests/tokens_check.py save|compare FILE   # around a change to the model code
./tts_vulkan.py check                               # Vulkan backend: the GPU's results against PyTorch's
```

- **Unit tests**: the number rules of `tts_text.py` (also that the patched frontend leaves
  prepared text intact), the daemon's streaming decision, the Vulkan backend's choice
  of GPU (Dawn's numbering, integrated GPUs only on request) and model checks, and
  `tts_speaker.py` (spoken project names, nicknames - unique, held, chosen, forgotten - and
  when to announce).
- **`e2e_mcp.py`** drives `tts_mcp.py` with the official MCP SDK client against the real
  daemon, with both handshakes. Audio goes to `tests/fake_player.py`, which stays silent
  and logs what it received. Checked: speech in both languages arrives complete; the
  instructions ask for spoken summaries, unless `TTS_MCP_SUMMARIES=off`; background
  speech (`wait=false` returns at once, plays in full and before the next speech, ends
  with its MCP session, a failure is reported by the next call); speaker announcements
  (with OpenCode session IDs: a new speaker, not the same one again, a chosen name, another
  session's name and language, after ten minutes, when another agent got in first, and
  `TTS_MCP_ANNOUNCE=always`); WAV
  files (format, never overwriting, path checks); argument checks; speed; two agents
  take turns; a cancelled call and a killed server stop their playback at once; a call
  cancelled during synthesis, and a client that goes away (`/tts`, `/tts/stream`), stop
  the daemon's work too. With `--cold`: `lazy`, `eager` and `off` autostart, with
  progress while the model loads — afterwards the daemon runs with default settings.
  Waits scale with the measured speed (`rtf`), so slow devices pass as well: 68 s on the
  RTX 5060 (38 checks); with the 23 checks before background speech and announcements,
  59 s through Vulkan and 5½ minutes on this laptop's CPU (RTF 6.5–8.6, so without
  streaming). Exit status 1 if a check failed. The announcement checks use their own
  session IDs and remove them from the shared speaker state afterwards.
- **`tokens_check.py`**: run `save` before and `compare` after a change to the model code
  (a speed patch, say), on the same machine: the speech tokens of fixed texts and seeds
  must stay identical. They depend on the GPU and the PyTorch build, so a saved file is
  only good for that machine.

## Known caveats

- **wetext text normalization is off** (patched in `cosyvoice/cli/frontend.py`; opt in with
  `COSYVOICE_WETEXT=1`). It downloads its FST files from ModelScope at every model load, and
  ModelScope refuses anonymous downloads from here ("Authentication token does not exist",
  partial downloads in `~/.cache/modelscope/hub/pengzhendong/wetext`): each attempt cost
  10–90 s of startup and then failed anyway. Its rules cover English and Chinese only, and
  any non-Chinese text would get the English ones. Fun-CosyVoice3 does not need it: it
  normalizes numbers/symbols in the LLM. The frontend leaves digits to the LLM as well
  (patched `spell_out_number`, which spelled every digit run out in English, German text
  included); only runs of 5+ digits, which the LLM garbles, are still spelled out in English —
  for the daemon and `speak.py`, `tts_text.py` has turned those into German words or grouped
  digits before (see "Numbers").
- **VRAM contention**: any other GPU process (e.g. LM Studio / llama-server) must be
  stopped before loading CosyVoice — weights alone need ~2.6GB.
- If you ever OOM anyway: cast the rest of the LLM to half as well (`self.llm.half()` after
  load in `cosyvoice/cli/model.py`; its linear layers already are) or offload flow/hift to
  CPU (slower).

## Git

Local patches to upstream code are committed on `main`: `3a1c898` (fp16 weight storage,
ONNX Runtime provider checks, webui `--fp16`), `b59c86f` and `f9f3ba0` (audio I/O via
soundfile for torchaudio >= 2.9), `2232513`, `1b3fdb4` and `92e1b9e` (faster LLM decoding,
streaming fixes, wetext opt-in), `be009ee` (digits left to the LLM, no sentence split inside
numbers). `git log --oneline origin/main..main` lists every local
commit, including helper scripts and docs. Repo-local git identity is
set to a placeholder (`Daniel <daniel@localhost>`) — change with:
`git config user.name/user.email`.
