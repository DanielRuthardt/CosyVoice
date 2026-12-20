# opencode-autospeak

An OpenCode plugin that speaks the assistant's replies aloud, sentence by sentence,
without the agent doing anything: it watches the server's `session.text.delta` event
stream, filters out everything that should not be spoken, and plays each sentence
through the CosyVoice daemon. Playback is either WAV-per-sentence (synthesis + playback
fully finished before the next starts) or low-latency PCM streaming, depending on your
`stream` setting.

## Usage

Register it in `~/.config/opencode/opencode.json`:

```jsonc
{
  "plugins": ["~/Projects/CosyVoice/opencode-autospeak"]
}
```

Then, per session:

| Command | Effect |
| --- | --- |
| `/speak` | toggle auto-speech (audible "Speech is on." when it turns on) |
| `/speak on` / `/speak off` | turn it on or off (off is silent - the absence of speech is the feedback) |
| `/speak mode` | report the current speech mode (verbatim or summarize) |
| `/speak verbatim` | speak replies word for word (default) |
| `/speak summarize` | buffer each reply and speak an LLM-condensed summary at turn end |

New sessions start silent. Toggle and mode state are stored per session in plugin
storage, so they survive hot reloads and server restarts; entries older than 30 days
are pruned. Subagent sessions are never spoken.

A `/speak` command reaches only one of the (possibly several) loaded plugin instances,
while text events reach all of them - so every toggle or mode change is additionally
published as a tiny JSON file in `/tmp/opencode/autospeak-state` that the other
instances watch and apply within milliseconds. Changes are merged by timestamp, so
out-of-order updates can never resurrect stale settings; plugin storage remains the
durable copy across reboots. Debug lines for these events appear in
`/tmp/opencode/autospeak-debug.log` (`state:` / turn-end events such as
`session.execution.succeeded for ses_...` / `summarize:`). Every line carries the process id
and a short per-load instance tag, since OpenCode can load this plugin several times inside one
process.

Because text events reach every instance but only one may speak (otherwise independent pumps
race and sentences come out of order), exactly one instance holds a single-speaker lease in
`/tmp/opencode/autospeak-leader`, refreshed every 2 s with a 5 s TTL; the others stay passive
standbys. If the leader dies or wedges, a standby takes over within a few seconds - sentences
streamed during that handover window are lost, which is rare and far better than scrambled
audio. `/speak` confirmations issued by a follower instance are dropped into
`/tmp/opencode/autospeak-inbox` for the leader to pick up on its next heartbeat.

## Configuration: `~/.config/opencode/autospeak.json`

OpenCode's config schema cannot pass options to a local-directory plugin, so all tuning
lives in this one file (override the location with `$AUTOSPEAK_CONFIG`). Edits apply
live - no restart needed. Every default below equals the plugin's historical behavior,
so an absent or empty file changes nothing until you opt in:

```jsonc
{
  "port": 50777,                 // TTS daemon port (ctx.options.port still wins if set)
  "stream": "auto",              // auto | on | off - see Stream mode below
  "filters": {
    "codeBlocks": "skip",        // skip | read - fenced code content
    "lists":      "skip",        // skip | read - read strips bullet/number markers and speaks contents
    "tables":     "skip",        // skip | read - read flattens rows into comma-separated cells
    "headings":   "read",        // read = strip # markers and speak the text
    "quotes":     "read",        // read = strip > markers and speak the text
    "links":      "text",        // text | url | skip - what a [link](url) contributes to speech
    "urls":       "skip",        // skip | read - bare URLs in prose
    "paths":      "skip",        // skip | read - path-like tokens (/foo/bar, ~/x) in prose
    "inlineCode": {
      "content":  "read",        // what the contents of `code spans` contribute to speech
      "pathLike": "read"         // path-like spans (leading / or ~/ plus two more slashes, or a
                                 // file extension) follow this; command tokens like `/speak on`
                                 // are always spoken verbatim regardless
    }
  },
  "rules": [                     // ordered custom rules; first match wins per line, evaluated
    { "pattern": "\\bTODO\\b", "action": "skip" }   // before the category defaults above
  ],
  "summarize": {
    "mode":      "verbatim",     // verbatim | summarize (config default; /speak overrides per session)
    "baseUrl":   "http://127.0.0.1:1234/v1",        // any OpenAI-compatible endpoint
    "model":     "",             // required when mode is summarize (e.g. your LM Studio model id)
    "prompt":    "...{text}...", // {text} is replaced with the buffered reply prose
    "maxTokens": 250,
    "reasoningEffort": "",       // sent as reasoning_effort when non-empty; "none" on LM Studio
                                 // stops reasoning models from burning the budget on thinking
                                 // tokens and returning an empty summary
    "onFailure": "speak-raw"     // speak-raw | silent - what to do when the LLM call fails
  }
}
```

Unknown keys and invalid values produce warnings in `/tmp/opencode/autospeak-debug.log`
and fall back to defaults; nothing crashes.

### Player overrides

WAV-per-sentence playback runs `pw-play`, falling back to `aplay`. `$TTS_PLAYER` overrides it with any command that reads **raw s16le mono PCM from stdin**; a `{rate}` in the value is replaced by the sample rate - the same contract `tts_client.py` uses, e.g. `"talkalong-play {rate}"`. `$TTS_STREAM_PLAYER` follows the same convention for streaming playback.

### Stream mode

`auto` follows whatever the daemon reports at `/health.streaming`; `on` forces streaming,
`off` forces WAV-per-sentence. Streaming POSTs each sentence to `/tts/stream` and pipes
the PCM into a player as it arrives (`pw-cat`, falling back to `aplay`; `$TTS_STREAM_PLAYER`
overrides), so audio starts after the first chunk instead of after full synthesis - roughly
two seconds earlier per sentence on this hardware. Any stream error falls back to WAV for
that sentence; three consecutive failures disable streaming for the instance until the next
plugin load. Note that summarize mode inherently waits for turn end, so streaming only
affects how the (short) summary is delivered.

### Summarize mode

Prose is buffered per assistant turn instead of spoken as it streams; at turn end the plugin
calls `{baseUrl}/chat/completions` with your prompt template and speaks the summary through
the normal pipeline (filters, sentence splitting and the duplicate-instance claim guard all
apply). The summary arrives only at turn end - right for "tell me what happened", wrong for
live narration. If no model is configured or the call fails, behavior follows `onFailure`
(`speak-raw` speaks the original text; `silent` drops the audio).

Turn end is detected via `session.execution.succeeded` / `.failed` / `.interrupted`. Note that
OpenCode v2 declares a `session.idle` event but never emits it (upstream issue #55358), so the
plugin also subscribes to it defensively - harmless if upstream ever starts emitting it again,
since the flush is idempotent per turn.

Reasoning models (Qwen3-style thinking models on LM Studio) spend their token budget on
internal reasoning before emitting content, which can leave the summary empty. Set
`reasoningEffort: "none"` to suppress that - verified working against LM Studio's
OpenAI-compatible API. The bundled default config points at `qwen4-35b-a3b@iq2_xxs` with
`"none"`; swap in any model id your endpoint serves (a small non-reasoning model works too).

## What gets spoken / skipped (defaults)

- Prose: verbatim, with markdown emphasis (`**`, `*`, `_`, `~~`), heading markers and
  blockquote markers stripped. The text inside inline code spans is spoken too, without
  the backticks (e.g. `npm test` becomes "npm test").
- Skipped entirely: fenced code blocks, file paths, bare URLs, tables, list items, images,
  HTML tags.
- Links are spoken as their link text; the URL is dropped.

All of it is configurable via the `filters` block and `rules` array above.

## How it works

- `config.ts` - loads and validates `autospeak.json`; never throws, warns on bad input.
- `speakable.ts` - pure filtering + sentence splitting: line classification (fence / list /
  table / heading / quote / prose) against the config plus custom rules, inline markdown
  stripping with deferral around unclosed code spans and links, sentence boundaries after
  `. ! ?` plus whitespace (with decimal and abbreviation guards), clause-level splitting of
  over-long sentences (~480 chars), paragraph-boundary and end-of-message flushes.
- `index.ts` - OpenCode wiring: subscribes to text delta/ended and execution-completion events, keeps one state
  machine per message part, gates on the per-session `/speak` toggle and mode override, and
  runs a playback queue. Only the instance holding the single-speaker lease
  (`/tmp/opencode/autospeak-leader`, heartbeat + TTL election) processes text events at all, so
  exactly one FIFO queue exists per turn and sentences are spoken in original order; followers
  stay passive standbys (see above). As a second line of defence against stale instances, each
  sentence is still claimed exactly once via atomic marker files in `/tmp/opencode/autospeak-claims`,
  then synthesized (`/tts`) or streamed (`/tts/stream`) and played. A single cross-instance lock
  file (`/tmp/opencode/autospeak-playback.lock`) is held from claim through synthesis + playback
  end, so two instances can never play different sentences over each other; dead or stuck lock
  owners are stolen automatically. The daemon is started automatically via
  `tts_daemon.sh` if it is not running - expect a wait of up to about a minute for the first
  sentence after a cold boot.

Debug trace: `/tmp/opencode/autospeak-debug.log` (best effort; delete it any time). It logs
config loading, leader acquire/demote events, enqueue/pump/synth/stream/play events with timings,
claim skips, inbox pickups, playback-lock acquires and steals, and all command activity - the
first place to look when speech misbehaves.

## Known limitations

- Headings, blockquotes and list items are emitted only when their line completes (a second
  or two behind prose sentences).
- A literal unmatched `[` in prose can defer speech for that message until it ends; the
  end-of-message flush still speaks everything.
- Custom rules are evaluated per completed line (and against partial lines while streaming);
  a rule matching only mid-line text may fire late or not at all, depending on timing.
- If the leader instance dies or wedges mid-reply, sentences streamed during the few seconds
  it takes a standby to take over are lost; the next reply speaks normally.
- If the `tts` MCP server is used directly at the same time, its playback is not serialized
  against this plugin's queue (rare in practice).
- Title-generation and compaction model calls are indistinguishable from normal text deltas;
  titles only occur for new sessions (where speech defaults to off), so this rarely matters.