/**
 * OpenCode plugin: auto-speak assistant replies, sentence by sentence, per session.
 *
 * When enabled for a session, every text delta of an assistant message is filtered
 * (see speakable.ts) and queued; sentences are synthesized one at a time through the
 * CosyVoice daemon's HTTP API and played to completion before the next starts, so the
 * audio stays in short natural chunks even on hardware that cannot stream.
 *
 * In a session:
 *   /speak                toggle auto-speech for this session (audible confirmation when it turns on)
 *   /speak on|off         turn it on or off
 *   /speak mode           report the current speech mode (verbatim or summarize)
 *   /speak verbatim       speak replies word for word (default)
 *   /speak summarize      buffer each reply and speak an LLM-condensed summary at turn end
 *
 * Toggle and mode state are stored per session in plugin storage, so they survive hot reloads
 * and server restarts; truly new sessions start silent. Subagent sessions are never spoken.
 * A /speak command reaches only ONE plugin instance while text events reach ALL of them, so
 * every toggle/mode change is also published as a tiny JSON file in /tmp/opencode/autospeak-state
 * that the other instances watch; they converge within milliseconds instead of waiting for a
 * restart (storage stays the durable copy across reboots).
 *
 * What gets filtered is configurable via ~/.config/opencode/autospeak.json (or $AUTOSPEAK_CONFIG):
 * per-category skip/read settings for code blocks, lists, tables, headings, quotes, links,
 * bare URLs and prose paths; a path-like heuristic for inline-code spans; an ordered rules
 * array of custom regexes; stream mode (auto|on|off) for low-latency PCM playback; and the
 * summarize-mode LLM endpoint. Defaults equal this plugin's historical behavior exactly.
 * See config.ts for the full schema.
 *
 * Duplicate-instance guard: OpenCode can load this plugin several times per file save,
 * leaving stale instances alive that would speak every sentence again - and, worse, their
 * independent pumps used to race on the playback lock and play sentences out of order.
 * Therefore only ONE instance (the lease holder in /tmp/opencode/autospeak-leader) processes
 * text events at all; followers stay passive so a single FIFO queue exists per turn and text
 * order is guaranteed. The claim marker files (/tmp/opencode/autospeak-claims, keyed by message
 * part + text hash) remain as a second line of defence against stale instances, and the
 * playback lock (/tmp/opencode/autospeak-playback.lock) serializes audio across everything;
 * dead or stuck owners are stolen automatically. /speak confirmations from a follower instance
 * are dropped into /tmp/opencode/autospeak-inbox for the leader to pick up within one heartbeat.
 * Debug trace: /tmp/opencode/autospeak-debug.log (best effort; delete it any time).
 */
import { spawn } from "node:child_process"
import { writeFileSync, readFileSync, renameSync, unlinkSync, appendFileSync, mkdirSync, readdirSync, statSync, watch } from "node:fs"
import { tmpdir } from "node:os"
import { join, dirname, basename } from "node:path"
import { fileURLToPath } from "node:url"
import { Plugin } from "@opencode/plugin"
import { feed, flush, newMsgState, type MsgState } from "./speakable"
import { loadConfig, type AutospeakConfig, type SummarizeMode } from "./config"

/** This checkout; tts_daemon.sh lives at its root. */
const REPO_DIR = fileURLToPath(new URL("../", import.meta.url))
const DAEMON_SH = join(REPO_DIR, "tts_daemon.sh")
/** Sentences beyond this are dropped (oldest first) so a dead daemon cannot grow the queue forever. */
const QUEUE_LIMIT = 500

const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms))

/** Short random tag for this plugin load. OpenCode can load the plugin several times inside ONE
 *  process, so pid alone cannot tell instances apart in the debug trace or in the playback lock. */
const INST = Math.random().toString(36).slice(2, 6)

/** Append one timestamped line to the debug trace; never throws, even if the disk is full. */
let DEBUG_FILE = ""
function dbg(msg: string): void {
  try {
    if (!DEBUG_FILE) {
      const dir = join(tmpdir(), "opencode")
      mkdirSync(dir, { recursive: true })
      DEBUG_FILE = join(dir, "autospeak-debug.log")
    }
    appendFileSync(DEBUG_FILE, `${new Date().toISOString()} pid=${process.pid} inst=${INST} ${msg}\n`)
  } catch { /* debug logging is optional */ }
}

/** Tiny non-cryptographic hash (djb2) for claim filenames; collisions are irrelevant here. */
function hash(s: string): string {
  let h = 5381
  for (let i = 0; i < s.length; i++) h = ((h * 33) ^ s.charCodeAt(i)) >>> 0
  return h.toString(36)
}

/**
 * Claim one sentence across all plugin instances: atomically create a marker file keyed by
 * message part + text hash. The first instance to claim wins; everyone else gets false and
 * must skip the sentence (stale duplicate instances would otherwise speak it again).
 */
const CLAIM_DIR = join(tmpdir(), "opencode", "autospeak-claims")
let claimCount = 0
function claimSentence(partKey: string, text: string): boolean {
  const file = join(CLAIM_DIR, `${partKey.replace(/\|/g, "_")}-${hash(text)}.claim`)
  try { mkdirSync(CLAIM_DIR, { recursive: true }) } catch { return false }
  try {
    writeFileSync(file, "", { flag: "wx" }) // atomic create; EEXIST means another instance owns this sentence
    if (++claimCount >= 200) { claimCount = 0; pruneClaims() }
    return true
  } catch (e) {
    if ((e as NodeJS.ErrnoException).code !== "EEXIST") dbg(`claim: unexpected error for ${file}: ${String(e)}`)
    return false
  }
}

/** Drop claim markers older than an hour so the directory cannot grow forever. */
function pruneClaims(): void {
  try {
    const cutoff = Date.now() - 3600_000
    for (const f of readdirSync(CLAIM_DIR)) {
      try { if (statSync(join(CLAIM_DIR, f)).mtimeMs < cutoff) unlinkSync(join(CLAIM_DIR, f)) } catch { /* raced with another instance */ }
    }
  } catch { /* directory gone or unreadable */ }
}

/**
 * Cross-instance playback serialization. The claim guard above dedupes identical sentences, but
 * duplicate instances (hot-reload leaks) can still race ahead of each other and play DIFFERENT
 * sentences at the same time - two WAVs overlapping on the audio device. A single lock file is
 * therefore held from claim through synthesis + playback end, so only one instance ever touches
 * the speaker at a time. The owner is identified by PID: a dead owner's lock is stolen
 * immediately; an alive-but-pathologically-stuck owner is stolen after LOCK_STALE_MS so a crash
 * can never deadlock speech forever.
 */
const LOCK_FILE = join(tmpdir(), "opencode", "autospeak-playback.lock")
/** Steal even from a live owner only beyond this age (legitimate holds are synthesis + playback, typically < 2 min). */
const LOCK_STALE_MS = 300_000

function isPidAlive(pid: number): boolean {
  try { process.kill(pid, 0); return true } catch (e) { return (e as NodeJS.ErrnoException).code === "EPERM" /* exists but not ours to signal */ }
}

/** Try to take the playback lock; waits for the current speaker and steals dead/stale locks. Resolves false only after a long timeout. */
async function acquirePlaybackLock(): Promise<boolean> {
  const deadline = Date.now() + 600_000 // up to 10 minutes: synthesis alone can take ~4 min on a struggling GPU
  while (Date.now() < deadline) {
    try {
      mkdirSync(dirname(LOCK_FILE), { recursive: true })
      // Line 2 is this load's INST tag: several plugin instances share one pid, so the token - not
      // just the pid - decides who may release the lock (a same-pid sibling must never unlink it).
      writeFileSync(LOCK_FILE, `${process.pid}\n${Date.now()}\n${INST}`, { flag: "wx" }) // atomic create; EEXIST = someone is speaking
      return true
    } catch (e) {
      if ((e as NodeJS.ErrnoException).code !== "EEXIST") throw e // unexpected fs error: let the pump log it
      let ownerPid = -1
      let ageMs = Infinity
      try {
        const lines = readFileSync(LOCK_FILE, "utf8").split("\n")
        ownerPid = parseInt(lines[0], 10) || -1
        ageMs = Date.now() - (parseInt(lines[1], 10) || 0)
      } catch { /* unreadable lock: treat as stale and try to steal */ }
      const alive = ownerPid > 0 && isPidAlive(ownerPid)
      if (!alive || ageMs > LOCK_STALE_MS) {
        dbg(`lock: stealing playback lock (owner pid=${ownerPid}, alive=${alive}, age=${ageMs === Infinity ? "?" : Math.round(ageMs / 1000)}s)`)
        try { unlinkSync(LOCK_FILE) } catch { /* another waiter stole it first; the loop retries */ }
      }
    }
    await sleep(500)
  }
  return false
}

/** Release the lock only if we still own it (never unlink a lock another instance has taken). */
function releasePlaybackLock(): void {
  try {
    const lines = readFileSync(LOCK_FILE, "utf8").split("\n")
    const ownerPid = parseInt(lines[0], 10) || -1
    if (ownerPid === process.pid && lines[2] === INST) unlinkSync(LOCK_FILE) // token check: same-pid siblings must not steal each other's release
  } catch { /* lock already gone */ }
}

/**
 * Single-speaker lease. OpenCode loads this plugin several times per process and every instance
 * receives every text event; independent pumps used to race on the playback lock and play
 * sentences in claim order instead of text order (verified: later sentences jumped ahead of
 * earlier ones). Only the instance holding this lease processes text events, so exactly one
 * FIFO queue exists per turn and sentence order is guaranteed. The lease is refreshed every
 * LEADER_HEARTBEAT_MS; a dead or wedged leader is replaced within LEADER_TTL_MS + one heartbeat
 * (sentences streamed in that window are lost - rare, and far better than scrambled audio).
 */
const LEADER_FILE = join(tmpdir(), "opencode", "autospeak-leader")
const LEADER_TTL_MS = 5_000
const LEADER_HEARTBEAT_MS = 2_000

function readLeader(): { inst: string; ts: number } | null {
  try {
    const lines = readFileSync(LEADER_FILE, "utf8").split("\n")
    return { inst: lines[0] ?? "", ts: parseInt(lines[1], 10) || 0 }
  } catch { return null } // absent or unreadable: treat as no lease
}

/** Try to become leader. Atomic O_EXCL create; a stale lease (dead writer or past TTL) is
 *  unlinked and retried once. After creating, the file is re-read so that if another instance
 *  overwrote it in the meantime we stand down - at most one instance can believe it leads. */
function tryAcquireLeadership(): boolean {
  const now = Date.now()
  for (let attempt = 0; attempt < 2; attempt++) {
    try {
      mkdirSync(dirname(LEADER_FILE), { recursive: true })
      writeFileSync(LEADER_FILE, `${INST}\n${now}\n`, { flag: "wx" }) // atomic create; EEXIST = someone else holds it
      const cur = readLeader()
      if (cur && cur.inst === INST) return true // we own the lease and nobody overwrote us yet
    } catch (e) {
      const code = (e as NodeJS.ErrnoException).code
      if (code !== "EEXIST") break // unexpected error: give up this round, retry on next heartbeat
      const cur = readLeader()
      if (!cur || !cur.inst || now - cur.ts >= LEADER_TTL_MS) { try { unlinkSync(LEADER_FILE) } catch { /* raced */ }; continue } // stale or empty: steal and retry
    }
  }
  return false
}

/** Refresh our lease (only meaningful while we believe we lead). Never throws. */
function refreshLeadership(): void {
  try { writeFileSync(LEADER_FILE, `${INST}\n${Date.now()}\n`) } catch { /* ignore */ }
}

/** Drop the lease if we still own it; used on dispose and when our event stream ends, so a
 *  standby can take over immediately instead of waiting out the TTL. Never throws. */
function relinquishLeadership(): void {
  try {
    const cur = readLeader()
    if (cur && cur.inst === INST) unlinkSync(LEADER_FILE) // token check: never delete another instance's lease
  } catch { /* already gone */ }
}

/**
 * Announcement inbox. A /speak command reaches only ONE plugin instance, which may be a
 * follower that never pumps its own queue; its confirmation ("Speech is on.", mode changes)
 * would otherwise be lost. Followers therefore drop announcements here as tiny JSON files and
 * the leader picks them up on each heartbeat tick. Entries older than INBOX_TTL_MS are ignored
 * (and cleaned), so a stale file cannot resurrect an announcement after a restart.
 */
const INBOX_DIR = join(tmpdir(), "opencode", "autospeak-inbox")
const INBOX_TTL_MS = 60_000

/** Drop one announcement into the inbox; returns false only on filesystem trouble. */
function postAnnouncement(key: string, text: string): boolean {
  try {
    mkdirSync(INBOX_DIR, { recursive: true })
    writeFileSync(join(INBOX_DIR, `${key.replace(/\|/g, "_")}.inbox`), JSON.stringify({ text, at: Date.now() }))
    return true
  } catch (e) { dbg(`inbox: post failed for ${key}: ${String(e)}`); return false }
}

/** Leader side: pick up every fresh inbox announcement into our queue; delete what we took. */
function drainInbox(enqueueFn: (texts: string[], partKey: string) => void): void {
  let names: string[] = []
  try { names = readdirSync(INBOX_DIR) } catch { return } // directory does not exist yet
  for (const name of names) {
    if (!name.endsWith(".inbox")) continue
    const file = join(INBOX_DIR, name)
    let entry: { text?: unknown; at?: unknown } | undefined
    try { entry = JSON.parse(readFileSync(file, "utf8")) as { text?: unknown; at?: unknown } } catch { try { unlinkSync(file) } catch {} ; continue } // corrupt: drop it
    const at = typeof entry?.at === "number" ? entry.at : 0
    if (typeof entry?.text !== "string" || !entry.text.trim()) { try { unlinkSync(file) } catch {} ; continue }
    if (Date.now() - at > INBOX_TTL_MS) { try { unlinkSync(file) } catch {} ; continue } // stale: never speak it
    try { unlinkSync(file) } catch { /* raced with another drain */ }
    dbg(`inbox: picked up announcement "${entry.text.slice(0, 40)}"`)
    enqueueFn([entry.text], name.slice(0, -".inbox".length)) // partKey = the claim key stored in the file name
  }
}

/**
 * Live cross-instance state. OpenCode delivers a /speak command to ONE plugin instance but
 * text events to ALL of them, so per-instance in-memory maps diverge the moment a toggle or
 * mode change lands: other instances keep discarding deltas or speaking with stale settings
 * until the next restart. Every command therefore also publishes its change as a tiny JSON
 * file (one file per session+kind, written atomically via rename) that all instances watch -
 * convergence takes milliseconds instead of a reload. Plugin storage remains the durable
 * copy across machine reboots; these files only bridge live instances.
 */
const STATE_DIR = join(tmpdir(), "opencode", "autospeak-state")

function publishState(kind: "enabled" | "mode", sid: string, value: Record<string, unknown>): void {
  try {
    mkdirSync(STATE_DIR, { recursive: true })
    const tmp = join(STATE_DIR, `.${kind}.${sid}.${process.pid}.tmp`)
    writeFileSync(tmp, JSON.stringify(value))
    renameSync(tmp, join(STATE_DIR, `${kind}.${sid}.json`)) // atomic on the same filesystem
  } catch (e) { dbg(`state: publish failed for ${kind}/${sid.slice(0, 16)}: ${String(e)}`) }
}

/** Parse a state file name; returns null for anything that is not ours. */
function parseStateFileName(name: string): { kind: "enabled" | "mode"; sid: string } | null {
  const m = /^(enabled|mode)\.(.+)\.json$/.exec(name)
  return m ? { kind: m[1] as "enabled" | "mode", sid: m[2]! } : null
}

/** Module-scope counter; only meaningful if OpenCode shares this module across reloads. */
let setups = 0

export default Plugin.define({
  id: "cosyvoice.autospeak",
  async setup(ctx) {
    const portFromOptions = typeof ctx.options.port === "number" ? ctx.options.port : undefined
    const loaded = loadConfig()
    /** Live config; the file watcher below reassigns it, and closures read through this binding. */
    let live: AutospeakConfig = loaded.config
    for (const w of loaded.warnings) dbg(`config warning: ${w}`)
    /** sessionID -> speak? (absent means off). */
    const enabled = new Map<string, boolean>()
    /** sessionID -> speech mode override (absent means the config default). */
    const modeOverrides = new Map<string, SummarizeMode>()
    /** "enabled:<sid>" / "mode:<sid>" -> timestamp of the change we last know about; used to
     *  merge storage and live state files by recency so a failed write in one layer cannot
     *  resurrect an older value over a newer one. */
    const knownAt = new Map<string, number>()
    /** "session|message|ordinal" -> streaming state of one message part. */
    const states = new Map<string, MsgState>()
    /** sessionID -> is this a subagent session? (cached; subagents stay silent) */
    const childSessions = new Map<string, Promise<boolean>>()
    /** sessionID -> prose buffered for summarize mode until the turn ends. */
    const turnBuffers = new Map<string, { parts: Set<string>; texts: string[] }>()

    dbg(`setup: instance #${++setups} on port ${portFromOptions ?? live.port}, pid=${process.pid}`)
    dbg(`setup: config from ${loaded.path ?? "defaults (no file found)"}, stream=${live.stream}, summarize.mode=${live.summarize.mode}, rules=${live.rules.length}`)

    /** Restore per-session toggle state so hot reloads and restarts don't silently turn speech off. */
    const STORE_PREFIX = "autospeak.enabled/"
    try {
      const page = await ctx.storage.scan({ prefix: STORE_PREFIX })
      for (const { key, value } of page.entries) {
        const sid = key.slice(STORE_PREFIX.length)
        const v = value as { on?: unknown; at?: unknown } | undefined
        const fresh = v && typeof v === "object" && typeof v.on === "boolean" && typeof v.at === "number" && Date.now() - v.at <= 30 * 24 * 3600_000
        if (fresh) { enabled.set(sid, v.on as boolean); knownAt.set(`enabled:${sid}`, v.at as number) }
        else void ctx.storage.remove(key) // unknown shape or stale (>30 days): drop it
      }
    } catch { /* storage unavailable: everything stays off */ }
    dbg(`setup: restored toggle state for ${enabled.size} session(s): ${[...enabled.entries()].map(([s, on]) => `${s.slice(0, 16)}=${on}`).join(", ") || "(none)"}`)

    /** Restore per-session speech-mode overrides (same 30-day TTL as the toggles). */
    const MODE_PREFIX = "autospeak.mode/"
    try {
      const page = await ctx.storage.scan({ prefix: MODE_PREFIX })
      for (const { key, value } of page.entries) {
        const sid = key.slice(MODE_PREFIX.length)
        const v = value as { mode?: unknown; at?: unknown } | undefined
        const fresh = v && typeof v === "object" && (v.mode === "verbatim" || v.mode === "summarize") && typeof v.at === "number" && Date.now() - v.at <= 30 * 24 * 3600_000
        if (fresh) { modeOverrides.set(sid, v.mode as SummarizeMode); knownAt.set(`mode:${sid}`, v.at as number) }
        else void ctx.storage.remove(key)
      }
    } catch { /* storage unavailable: config defaults apply */ }
    if (modeOverrides.size > 0) dbg(`setup: restored speech-mode overrides for ${modeOverrides.size} session(s): ${[...modeOverrides.entries()].map(([s, m]) => `${s.slice(0, 16)}=${m}`).join(", ")}`)

    /**
     * Apply one published state file (from another instance) to our maps. Newest change wins:
     * a value is only applied when its timestamp beats what we already know from storage or an
     * earlier publish, so out-of-order watcher events can never resurrect stale settings.
     */
    function applyStateFile(kind: "enabled" | "mode", sid: string, raw: string): void {
      let v: Record<string, unknown> | undefined
      try { v = JSON.parse(raw) as Record<string, unknown> } catch { return } // corrupt or half-written
      if (!v || typeof v !== "object" || typeof v.at !== "number") return
      const at = v.at as number
      if (Date.now() - at > 30 * 24 * 3600_000) {
        try { unlinkSync(join(STATE_DIR, `${kind}.${sid}.json`)) } catch { /* already gone */ } // stale: clean up
        return
      }
      const knownKey = `${kind}:${sid}`
      if ((knownAt.get(knownKey) ?? 0) >= at) return // we already know something at least this fresh
      if (kind === "enabled") {
        if (typeof v.on !== "boolean") return
        enabled.set(sid, v.on as boolean)
        knownAt.set(knownKey, at)
        dbg(`state: ${sid.slice(0, 16)} enabled=${v.on} applied from live state file`)
      } else {
        if (v.mode !== "verbatim" && v.mode !== "summarize") return
        modeOverrides.set(sid, v.mode as SummarizeMode)
        knownAt.set(knownKey, at)
        dbg(`state: ${sid.slice(0, 16)} mode=${v.mode} applied from live state file`)
      }
    }

    /** Read every published state file once (picks up changes made while this instance was starting). */
    function scanStateFiles(): void {
      let names: string[] = []
      try { names = readdirSync(STATE_DIR) } catch { return } // directory does not exist yet
      for (const name of names) {
        const parsed = parseStateFileName(name)
        if (!parsed) continue
        try { applyStateFile(parsed.kind, parsed.sid, readFileSync(join(STATE_DIR, name), "utf8")) }
        catch { /* unreadable: ignore */ }
      }
    }

    scanStateFiles()

    // ---------- single-speaker leadership ----------

    /** True while we hold the lease; only the leader processes text events and pumps audio. */
    let isLeader = false

    /** One heartbeat tick: keep our lease alive, or take over / stand down if it changed hands.
     *  Also drains the announcement inbox when leading (see postAnnouncement). */
    function maintainLeadership(): void {
      const now = Date.now()
      const cur = readLeader()
      if (cur && cur.inst === INST && now - cur.ts < LEADER_TTL_MS) { refreshLeadership(); drainInbox(enqueue); return } // we lead and the lease is alive: keep it, pick up announcements
      const wasLeader = isLeader
      isLeader = tryAcquireLeadership()
      if (isLeader !== wasLeader) dbg(isLeader ? "leader: acquired lease" : "leader: demoted to follower")
    }

    maintainLeadership() // decide our role immediately; the interval below keeps it current
    const leaderTimer = setInterval(maintainLeadership, LEADER_HEARTBEAT_MS)

    /** Announce a command confirmation: through our own queue when leading, via the inbox for
     *  the leader otherwise (a /speak command reaches only one instance, which may be a follower). */
    function announce(texts: string[], partKey: string): void {
      if (isLeader) enqueue(texts, partKey)
      else postAnnouncement(partKey, texts.join(" "))
    }

    /** Watchers to close when this instance shuts down (config file + live-state directory). */
    const closeWatchers: Array<() => void> = []

    /** Watch the state directory so other instances' toggles/mode changes land here in milliseconds. */
    try {
      mkdirSync(STATE_DIR, { recursive: true })
      const stateWatcher = watch(STATE_DIR, (_event, filename) => {
        if (!filename) return
        const parsed = parseStateFileName(filename) // .tmp files and anything else are ignored
        if (!parsed) return
        try { applyStateFile(parsed.kind, parsed.sid, readFileSync(join(STATE_DIR, filename), "utf8")) }
        catch { /* file vanished between event and read */ }
      })
      stateWatcher.on("error", () => { /* directory gone: next setup retries */ })
      closeWatchers.push(() => stateWatcher.close())
    } catch (e) {
      dbg(`state watch unavailable: ${e instanceof Error ? e.message : String(e)}; instances converge only on restart`)
    }

    /** Watch the config file's directory so edits apply without a restart; harmless with duplicate instances. */
    if (loaded.path) {
      try {
        mkdirSync(dirname(loaded.path), { recursive: true }) // watch can attach even before the file exists
        let timer: ReturnType<typeof setTimeout> | null = null
        const watcher = watch(dirname(loaded.path), (_event, filename) => {
          if (filename && basename(filename) !== basename(loaded.path!)) return
          if (timer) clearTimeout(timer)
          timer = setTimeout(() => {
            try {
              const reloaded = loadConfig()
              for (const w of reloaded.warnings) dbg(`config warning: ${w}`)
              live = reloaded.config
              dbg(`setup: config reloaded from ${reloaded.path ?? "defaults"}; stream=${live.stream}, summarize.mode=${live.summarize.mode}, rules=${live.rules.length}`)
            } catch (e) {
              dbg(`config reload failed: ${e instanceof Error ? e.message : String(e)}`)
            }
          }, 400) // debounce bursts of editor saves
        })
        watcher.on("error", () => { /* directory vanished or unreadable: next setup retries */ })
        closeWatchers.push(() => watcher.close())
      } catch (e) {
        dbg(`config watch unavailable: ${e instanceof Error ? e.message : String(e)}; edits need a plugin reload`)
      }
    }

    /** Stream-mode state: what the daemon offers, and whether auto mode has given up on it. */
    let daemonStreams = false
    let streamDisabled = false
    let streamFails = 0
    function streamingWanted(): boolean {
      if (live.stream === "on") return true
      if (live.stream === "off") return false
      return daemonStreams && !streamDisabled
    }

    /** Effective speech mode for a session: per-session override, else the config default. */
    function effectiveMode(sessionID: string): SummarizeMode {
      return modeOverrides.get(sessionID) ?? live.summarize.mode
    }

    // ---------- playback queue: one sentence at a time, across all sessions ----------

    const queue: Array<{ key: string; text: string }> = []
    let pumping = false

    /** Daemon port: ctx.options wins (if ever set), else the config file's value. */
    function daemonPort(): number {
      return portFromOptions ?? live.port
    }

    async function fetchHealth(): Promise<Record<string, unknown> | null> {
      try {
        const r = await fetch(`http://127.0.0.1:${daemonPort()}/health`, { signal: AbortSignal.timeout(3_000) })
        if (!r.ok) return null
        return (await r.json()) as Record<string, unknown>
      } catch {
        return null
      }
    }

    /** Make sure the daemon is up; it cold-starts in about a minute on this hardware. */
    async function ensureDaemon(): Promise<void> {
      for (let attempt = 0; attempt < 2; attempt++) {
        const h = await fetchHealth()
        if (h) {
          // Remember whether the daemon offers /tts/stream, so stream mode "auto" can follow it.
          if (typeof h.streaming === "boolean") daemonStreams = h.streaming
          return
        }
        try {
          // tts_daemon.sh has its own lock, so concurrent starters are safe.
          spawn(DAEMON_SH, ["start", "--no-wait"], { detached: true, stdio: "ignore" }).unref()
        } catch {
          /* fall through to polling */
        }
        for (let i = 0; i < 150; i++) {
          await sleep(2_000)
          const h2 = await fetchHealth()
          if (h2) {
            if (typeof h2.streaming === "boolean") daemonStreams = h2.streaming
            return
          }
        }
      }
      throw new Error(`TTS daemon on port ${daemonPort()} did not become healthy within 600 s`)
    }

    async function synthesize(text: string): Promise<Buffer> {
      for (let attempt = 0; ; attempt++) {
        try {
          const resp = await fetch(`http://127.0.0.1:${daemonPort()}/tts`, {
            method: "POST",
            headers: { "content-type": "application/json" },
            body: JSON.stringify({ text }),
            signal: AbortSignal.timeout(240_000),
          })
          if (!resp.ok) throw new Error(`/tts responded ${resp.status}`)
          return Buffer.from(await resp.arrayBuffer())
        } catch (e) {
          if (attempt >= 1) throw e
          await ensureDaemon() // one retry after (re)starting the daemon
        }
      }
    }

    /** One attempt at playing a /tts/stream body through a stdin-capable player. */
    async function streamPlayOnce(cmd: string[], body: ReadableStream<Uint8Array>, text: string): Promise<void> {
      dbg(`stream-play: ${cmd.join(" ")} for "${text.slice(0, 40)}"`)
      let child: ReturnType<typeof spawn> | null = null
      try {
        child = spawn(cmd[0], cmd.slice(1), { stdio: ["pipe", "ignore", "ignore"] })
      } catch (e) {
        throw Object.assign(new Error(`spawn ${cmd[0]} failed: ${e instanceof Error ? e.message : String(e)}`), { retryable: true })
      }
      if (!child || !child.stdin) throw new Error("player stdin unavailable")
      const stdin = child.stdin
      let written = 0
      await new Promise<void>((resolve, reject) => {
        let settled = false
        const finish = (err?: unknown): void => {
          if (settled) return
          settled = true
          try { stdin.destroy() } catch { /* already gone */ }
          if (err) reject(err)
          else resolve()
        }
        child.on("error", (e: NodeJS.ErrnoException) => {
          dbg(`stream-play: ${cmd[0]} error event: code=${String(e.code)} msg=${e.message}`)
          finish(Object.assign(new Error(`${cmd[0]} error: ${e.message}`), { retryable: written === 0 && e.code === "ENOENT" }))
        })
        child.on("close", (code, signal) => {
          if (settled) return
          if (code === 0) {
            dbg(`stream-play: ${cmd[0]} finished cleanly (${written} bytes)`)
            finish()
          } else {
            dbg(`stream-play: ${cmd[0]} exited code=${String(code)} signal=${String(signal)} after ${written} bytes`)
            // Retry the next player only when nothing was heard yet; replaying mid-sentence would garble.
            finish(Object.assign(new Error(`${cmd[0]} failed with code ${String(code)}${signal ? `/${signal}` : ""}`), { retryable: written === 0 }))
          }
        })
        void (async () => {
          try {
            for await (const chunk of body as AsyncIterable<Uint8Array>) {
              if (!stdin.write(chunk)) await new Promise<void>((r) => stdin.once("drain", r))
              written += chunk.length
            }
            stdin.end() // player sees EOF and exits once playback drains
          } catch (e) {
            dbg(`stream-play: body read failed: ${e instanceof Error ? e.message : String(e)}`)
            finish(Object.assign(new Error("stream body read failed"), { retryable: written === 0 }))
          }
        })()
      })
    }

    /** Stream one sentence: POST /tts/stream and pipe the PCM into a player as it arrives. */
    async function playStream(text: string): Promise<void> {
      const resp = await fetch(`http://127.0.0.1:${daemonPort()}/tts/stream`, {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify({ text }),
        signal: AbortSignal.timeout(240_000),
      })
      if (!resp.ok) throw new Error(`/tts/stream responded ${resp.status}`)
      const rate = Number(resp.headers.get("x-sample-rate") ?? "24000") || 24000
      const body = resp.body as ReadableStream<Uint8Array> | null
      if (!body) throw new Error("/tts/stream returned no body")

      const custom = process.env.TTS_STREAM_PLAYER?.trim()
      const candidates: string[][] = custom
        ? [custom.split(/\s+/).map((a) => a.replace("{rate}", String(rate)))] // {rate} contract, like TTS_PLAYER below
        : [["pw-cat", "-a", "--playback", "--rate", String(rate), "--channels", "1", "--format", "s16", "-"],
           ["aplay", "-q", "-f", "S16_LE", "-r", String(rate), "-c", "1", "-"]]
      let lastErr: unknown = new Error("no stream player available")
      for (let i = 0; i < candidates.length; i++) {
        try {
          await streamPlayOnce(candidates[i], body, text)
          return
        } catch (e) {
          lastErr = e
          if (!(e as { retryable?: boolean }).retryable || i === candidates.length - 1) throw e
          dbg(`stream-play: ${candidates[i][0]} unusable before any audio; trying next player`)
        }
      }
      throw lastErr
    }

    /** Raw PCM of a RIFF/WAVE file's data chunk plus its sample rate; null when unparseable. */
    function wavPcm(file: string): { pcm: Buffer; rate: number } | null {
      let buf: Buffer
      try {
        buf = readFileSync(file)
      } catch {
        return null
      }
      if (buf.length < 12 || buf.toString("ascii", 0, 4) !== "RIFF" || buf.toString("ascii", 8, 12) !== "WAVE") return null
      let pos = 12
      let rate = 0
      while (pos + 8 <= buf.length) {
        const id = buf.toString("ascii", pos, pos + 4)
        const size = buf.readUInt32LE(pos + 4)
        if (id === "fmt " && size >= 16) rate = buf.readUInt32LE(pos + 12) // sample rate: fmt payload is format(2)+channels(2)+rate(4), so offset 4 into the payload
        if (id === "data") return rate > 0 ? { pcm: buf.subarray(pos + 8, Math.min(pos + 8 + size, buf.length)), rate } : null
        pos += 8 + size + (size % 2) // chunks are word-aligned; skip the padding byte of odd sizes
      }
      return null
    }

    /** Feed a WAV's PCM into $TTS_PLAYER on stdin ({rate} substituted); resolves when it exits 0. */
    function playCustomStdin(custom: string, file: string): Promise<void> {
      return new Promise((resolve, reject) => {
        const wav = wavPcm(file)
        if (!wav) return reject(new Error(`cannot parse ${file} as RIFF/WAVE for the stdin player`))
        // Same contract as tts_client.raw_player_command: raw s16le mono PCM at RATE Hz on stdin.
        const cmd = custom.split(/\s+/).map((a) => a.replace("{rate}", String(wav.rate)))
        dbg(`play: ${cmd.join(" ")} <- raw PCM of ${file} (rate=${wav.rate})`)
        let child: ReturnType<typeof spawn> | null = null
        try {
          child = spawn(cmd[0], cmd.slice(1), { stdio: ["pipe", "ignore", "ignore"] })
        } catch (e) {
          return reject(new Error(`spawn ${cmd[0]} failed: ${e instanceof Error ? e.message : String(e)}`))
        }
        if (!child || !child.stdin) return reject(new Error("player stdin unavailable"))
        const stdin = child.stdin
        let settled = false
        const finish = (err?: unknown): void => {
          if (settled) return
          settled = true
          try { stdin.destroy() } catch { /* already gone */ }
          if (err) reject(err)
          else resolve()
        }
        child.on("error", (e: NodeJS.ErrnoException) => {
          dbg(`play: ${cmd[0]} error event: code=${String(e.code)} msg=${e.message}`)
          finish(new Error(`${cmd[0]} error: ${e.message}`))
        })
        child.on("close", (code, signal) => {
          if (settled) return
          if (code === 0) {
            dbg(`play: ${cmd[0]} finished cleanly`)
            finish()
          } else {
            dbg(`play: ${cmd[0]} exited code=${String(code)} signal=${String(signal)}`)
            finish(new Error(`${cmd[0]} failed with code ${String(code)}${signal ? `/${signal}` : ""}`))
          }
        })
        void (async () => {
          try {
            for (let off = 0; off < wav.pcm.length; off += 65536) {
              const part = wav.pcm.subarray(off, Math.min(off + 65536, wav.pcm.length))
              if (!stdin.write(part)) await new Promise<void>((r) => stdin.once("drain", r))
            }
            stdin.end() // player sees EOF and exits once playback drains
          } catch (e) {
            dbg(`play: writing PCM failed: ${e instanceof Error ? e.message : String(e)}`)
            finish(new Error("writing PCM to the player failed"))
          }
        })()
      })
    }

    /** Play a WAV file. With $TTS_PLAYER set, it reads raw s16le mono PCM from stdin and gets
     *  {rate} substituted - the same contract tts_client.raw_player_command uses (e.g. "talkalong-play {rate}").
     *  Without it: pw-play, falling back to aplay, each given the file as an argument. */
    function playWav(file: string): Promise<void> {
      const custom = process.env.TTS_PLAYER?.trim()
      if (custom) return playCustomStdin(custom, file)
      return new Promise((resolve, reject) => {
        const candidates: string[][] = [["pw-play"], ["aplay"]]
        let attempt = 0
        const tryNext = (): void => {
          if (attempt >= candidates.length) return reject(new Error("no audio player worked (tried pw-play, aplay; set TTS_PLAYER to override)"))
          const cmd = candidates[attempt++]
          dbg(`play: ${cmd.join(" ")} -> ${file}`)
          let child: ReturnType<typeof spawn> | null = null
          try {
            child = spawn(cmd[0], [...cmd.slice(1), file], { stdio: "ignore" })
          } catch (e) {
            dbg(`play: spawn threw for ${cmd[0]}: ${e instanceof Error ? e.message : String(e)}`)
            return tryNext() // cannot spawn at all: next candidate
          }
          if (!child) return
          let settled = false
          child.on("error", (err: NodeJS.ErrnoException) => {
            dbg(`play: ${cmd[0]} error event: code=${String(err.code)} msg=${err.message}`)
            if (settled) return
            if (err.code === "ENOENT") tryNext() // binary missing: next candidate
            else { settled = true; reject(err) }
          })
          child.on("close", (code, signal) => {
            if (settled) return
            if (code === 0) {
              settled = true
              dbg(`play: ${cmd[0]} finished cleanly`)
              resolve()
            } else {
              dbg(`play: ${cmd[0]} exited code=${String(code)} signal=${String(signal)}`)
              if (attempt < candidates.length) tryNext() // runtime failure: next candidate
              else { settled = true; reject(new Error(`${cmd[0]} failed with code ${String(code)}${signal ? `/${signal}` : ""}`)) }
            }
          })
        }
        tryNext()
      })
    }

    async function speakOne(partKey: string, text: string): Promise<void> {
      if (!claimSentence(partKey, text)) {
        dbg(`speak: duplicate claim skipped for "${text.slice(0, 40)}"`)
        return // a stale instance already owns this sentence; do not synthesize or play it again
      }
      const locked = await acquirePlaybackLock()
      if (!locked) {
        dbg(`speak: playback lock busy for over 10 min; skipping "${text.slice(0, 40)}"`)
        return // the current speaker is wedged; better to drop one sentence than block every queue forever
      }
      try {
        await ensureDaemon()
        if (streamingWanted()) {
          const t0 = Date.now()
          try {
            await playStream(text)
            streamFails = 0
            dbg(`speak: streamed "${text.slice(0, 60)}" in ${Date.now() - t0} ms`)
            return
          } catch (e) {
            streamFails++
            const msg = e instanceof Error ? e.message : String(e)
            dbg(`speak: STREAM FAILED for "${text.slice(0, 40)}": ${msg}; falling back to WAV (${streamFails} consecutive)`)
            if (live.stream === "auto" && streamFails >= 3 && !streamDisabled) {
              streamDisabled = true
              dbg("speak: streaming disabled for this instance after 3 consecutive failures")
            }
          }
        }
        const buf = await synthesize(text)
        const file = join(tmpdir(), `autospeak-${Date.now()}-${Math.random().toString(36).slice(2, 8)}.wav`)
        writeFileSync(file, buf)
        dbg(`speak: synthesized ${buf.length} bytes for "${text.slice(0, 60)}"`)
        try {
          await playWav(file)
          dbg("speak: playback finished")
        } finally {
          unlinkSync(file) // best effort; a stale temp file is harmless
        }
      } finally {
        releasePlaybackLock() // held through synthesis + playback end, so no other instance can start audio meanwhile
      }
    }

    function enqueue(texts: string[], partKey: string): void {
      let added = 0
      for (const t of texts) {
        if (!t.trim()) continue
        if (queue.length >= QUEUE_LIMIT) {
          console.warn(`cosyvoice.autospeak: queue full (${QUEUE_LIMIT}), dropping the oldest sentence`)
          dbg("enqueue: queue FULL, dropped oldest")
          queue.shift()
        }
        queue.push({ key: partKey, text: t })
        added++
      }
      if (added > 0) dbg(`enqueue: +${added} sentence(s), queue=${queue.length}, first="${texts.find((t) => t.trim())?.slice(0, 40) ?? ""}"`)
      void pump()
    }

    async function pump(): Promise<void> {
      if (pumping) return
      pumping = true
      try {
        while (queue.length > 0) {
          const item = queue.shift()!
          dbg(`pump: dequeued "${item.text.slice(0, 40)}", ${queue.length} left`)
          try {
            await speakOne(item.key, item.text)
          } catch (e) {
            console.error(`cosyvoice.autospeak: cannot speak a sentence: ${e instanceof Error ? e.message : String(e)}`)
            dbg(`pump: FAILED "${item.text.slice(0, 40)}": ${e instanceof Error ? e.message : String(e)}`)
          }
        }
      } finally {
        pumping = false
      }
    }

    // ---------- warm the daemon while the user reads nothing yet ----------
    void ensureDaemon().catch((e) => console.error(`cosyvoice.autospeak: daemon pre-warm failed: ${e instanceof Error ? e.message : String(e)}`))

    // ---------- event handling ----------

    async function isChildSession(sessionID: string): Promise<boolean> {
      let p = childSessions.get(sessionID)
      if (!p) {
        p = ctx.session
          .get({ sessionID })
          .then((s) => Boolean(s?.parentID))
          .catch(() => false) // unknown session: assume main, speech is harmless either way
        childSessions.set(sessionID, p)
      }
      return p
    }

    /** Buffer sentences for a session's pending turn (summarize mode only). */
    function bufferTurn(sessionID: string, partKey: string, sentences: string[]): void {
      let buf = turnBuffers.get(sessionID)
      if (!buf) {
        buf = { parts: new Set(), texts: [] }
        turnBuffers.set(sessionID, buf)
      }
      const messageID = partKey.split("|")[1] ?? partKey // dedupe ordinals of the same message
      buf.parts.add(messageID)
      for (const t of sentences) if (t.trim()) buf.texts.push(t)
      dbg(`summarize: buffered ${sentences.length} sentence(s) for ${sessionID.slice(0, 16)}; turn now holds ${buf.texts.length}`)
    }

    /** Speak buffered prose as an LLM-condensed summary; fall back per summarize.onFailure. */
    async function summarizeAndSpeak(sessionID: string, texts: string[], parts: Set<string>): Promise<void> {
      const joined = texts.join(" ")
      const s = live.summarize
      if (!s.model) {
        dbg(`summarize: no model configured; speaking raw text instead`)
        enqueue(texts, `${sessionID}|sum-raw|${[...parts].sort().join(",")}`)
        return
      }
      const prompt = s.prompt.includes("{text}") ? s.prompt.replace("{text}", joined) : `${s.prompt}\n\n${joined}`
      try {
        const resp = await fetch(`${s.baseUrl.replace(/\/+$/, "")}/chat/completions`, {
          method: "POST",
          headers: { "content-type": "application/json" },
          // reasoningEffort ("none" on LM Studio) keeps reasoning models from spending the whole
          // budget on thinking tokens and returning an empty summary.
          body: JSON.stringify({ model: s.model, messages: [{ role: "user", content: prompt }], max_tokens: s.maxTokens, ...(s.reasoningEffort ? { reasoning_effort: s.reasoningEffort } : {}) }),
          signal: AbortSignal.timeout(120_000),
        })
        if (!resp.ok) throw new Error(`/chat/completions responded ${resp.status}`)
        const data = (await resp.json()) as { choices?: Array<{ message?: { content?: string } }> }
        const summary = (data.choices?.[0]?.message?.content ?? "").trim()
        if (!summary) throw new Error("empty summary from LLM")
        dbg(`summarize: ${joined.length} chars -> ${summary.length} chars via "${s.model}"`)
        // The summary goes through the normal pipeline: filters, sentence splitting and claim guard apply.
        const st = newMsgState(live)
        const key = `${sessionID}|sum|${[...parts].sort().join(",")}`
        enqueue(feed(st, summary), key)
        enqueue(flush(st), key)
      } catch (e) {
        const msg = e instanceof Error ? e.message : String(e)
        dbg(`summarize: FAILED (${msg}); onFailure=${s.onFailure}`)
        if (s.onFailure === "silent") return // drop the turn's audio entirely
        enqueue(texts, `${sessionID}|sum-raw|${[...parts].sort().join(",")}`) // speak the original text instead
      }
    }

    async function handleDelta(sessionID: string, messageID: string, ordinal: number, delta: string): Promise<void> {
      if (!isLeader) return // followers stay passive: one FIFO queue exists per turn, in text order
      if (!enabled.get(sessionID)) return // off: zero overhead, nothing is accumulated
      if (await isChildSession(sessionID)) {
        enabled.delete(sessionID)
        turnBuffers.delete(sessionID)
        return
      }
      const key = `${sessionID}|${messageID}|${ordinal}`
      let st = states.get(key)
      if (!st) {
        st = newMsgState(live)
        states.set(key, st)
      }
      const sentences = feed(st, delta)
      if (sentences.length === 0) return
      if (effectiveMode(sessionID) === "summarize") bufferTurn(sessionID, key, sentences)
      else enqueue(sentences, key)
    }

    async function handleEnded(sessionID: string, messageID: string, ordinal: number): Promise<void> {
      if (!isLeader) return // followers never accumulated this part's state; nothing to flush
      const key = `${sessionID}|${messageID}|${ordinal}`
      const st = states.get(key)
      if (!st) return
      states.delete(key)
      if (!enabled.get(sessionID)) return
      const sentences = flush(st) // trailing fragment without punctuation
      if (sentences.length === 0) return
      if (effectiveMode(sessionID) === "summarize") bufferTurn(sessionID, key, sentences)
      else enqueue(sentences, key)
    }

    async function handleIdle(sessionID: string): Promise<void> {
      if (!isLeader) return // followers hold no state or buffers for this session; the leader flushes
      for (const [key, st] of [...states]) {
        if (!key.startsWith(`${sessionID}|`)) continue
        states.delete(key)
        const sentences = flush(st) // safety net; normally text.ended already flushed
        if (!enabled.get(sessionID)) continue
        if (effectiveMode(sessionID) === "summarize") bufferTurn(sessionID, key, sentences)
        else enqueue(sentences, key)
      }
      // Turn over: summarize this session's buffered prose, at most once per duplicate instance.
      const buf = turnBuffers.get(sessionID)
      if (!buf || buf.texts.length === 0) return
      turnBuffers.delete(sessionID)
      if (effectiveMode(sessionID) !== "summarize") {
        dbg(`summarize: buffer discarded for ${sessionID.slice(0, 16)} (mode is no longer summarize)`)
        return // mode was switched mid-turn; the buffered prose is dropped rather than spoken raw
      }
      if (!enabled.get(sessionID)) {
        dbg(`summarize: dropped buffer for ${sessionID.slice(0, 16)} (speech off)`)
        return
      }
      // Deterministic claim key (same events -> same parts + texts), so duplicate plugin instances
      // cannot both summarize and speak the same turn.
      const partKey = `${sessionID}|turn|${[...buf.parts].sort().join(",")}`
      if (!claimSentence(partKey, buf.texts.join(" "))) {
        dbg(`summarize: duplicate turn claim skipped for ${sessionID.slice(0, 16)}`)
        return
      }
      void summarizeAndSpeak(sessionID, buf.texts, buf.parts)
    }

    const controller = new AbortController()
    void (async () => {
      try {
        // Turn-end triggers: OpenCode v2 declares session.idle but never emits it (#55358); completion
        // actually arrives as session.execution.{succeeded,failed,interrupted}. Subscribe to both — if
        // upstream ever starts emitting idle again, the double flush is harmless (handleIdle deletes its
        // buffer synchronously and the claim guard dedupes across duplicate instances).
        for await (const event of ctx.event.subscribe({ types: ["session.text.delta", "session.text.ended", "session.idle", "session.execution.succeeded", "session.execution.failed", "session.execution.interrupted"], signal: controller.signal })) {
          try {
            if (event.type === "session.text.delta") {
              const d = event.data as { sessionID?: string; assistantMessageID?: string; ordinal?: number; delta?: string } | undefined
              if (d?.sessionID && d.assistantMessageID) await handleDelta(d.sessionID, d.assistantMessageID, d.ordinal ?? 0, d.delta ?? "")
            } else if (event.type === "session.text.ended") {
              const d = event.data as { sessionID?: string; assistantMessageID?: string; ordinal?: number } | undefined
              if (d?.sessionID && d.assistantMessageID) await handleEnded(d.sessionID, d.assistantMessageID, d.ordinal ?? 0)
            } else if (event.type === "session.idle" || event.type === "session.execution.succeeded" || event.type === "session.execution.failed" || event.type === "session.execution.interrupted") {
              const d = event.data as { sessionID?: string } | undefined
              dbg(`${event.type}${d?.sessionID ? ` for ${d.sessionID.slice(0, 16)}` : " received WITHOUT sessionID in data"}`)
              if (d?.sessionID) await handleIdle(d.sessionID)
            }
          } catch (e) {
            console.error(`cosyvoice.autospeak: handling ${event.type} failed: ${e instanceof Error ? e.message : String(e)}`)
            dbg(`handling ${event.type} failed: ${e instanceof Error ? e.message : String(e)}`)
          }
        }
      } catch (e) {
        console.error(`cosyvoice.autospeak: event stream ended: ${e instanceof Error ? e.message : String(e)}`)
        dbg(`event stream ended: ${e instanceof Error ? e.message : String(e)}`)
        relinquishLeadership() // we can no longer process events; let a standby take over at once
      }
    })()

    // ---------- /speak command ----------

    await ctx.command.transform((editor) => {
      editor.add({
        name: "speak",
        description: "Auto-speak assistant replies in this session: on, off, toggle, or mode [verbatim|summarize]",
        async execute({ sessionID, prompt }) {
          // Accept "/speak on", "speak on" and bare "on" alike; the framework's exact text shape varies.
          let words = prompt.text.trim().replace(/^\//, "").split(/\s+/).filter(Boolean)
          if (words[0] === "speak") words = words.slice(1)
          const arg = (words[0] ?? "").toLowerCase()
          dbg(`command: raw="${prompt.text}" -> arg="${arg}", session=${sessionID}`)

          // Command confirmations are bucketed into 5 s windows: duplicate plugin instances land in
          // the same window and dedupe, while a deliberate repeat later is audible again (claim files
          // otherwise suppress identical text for an hour).
          const bucket = Math.floor(Date.now() / 5_000)

          if (arg === "mode" || arg === "summarize" || arg === "verbatim") {
            if (arg === "mode") {
              const cur = effectiveMode(sessionID)
              dbg(`command: mode query -> ${cur} (config default ${live.summarize.mode}, override ${modeOverrides.get(sessionID) ?? "none"})`)
              if (enabled.get(sessionID)) announce([`Current speech mode is ${cur}.`], `${sessionID}|cmd|mode-${cur}-${bucket}`)
              return
            }
            const next: SummarizeMode = arg === "summarize" ? "summarize" : "verbatim"
            const at = Date.now() // one timestamp for storage + live state so recency merges stay consistent
            modeOverrides.set(sessionID, next)
            knownAt.set(`mode:${sessionID}`, at)
            void ctx.storage.set(`${MODE_PREFIX}${sessionID}`, { mode: next, at }).catch(() => {})
            publishState("mode", sessionID, { mode: next, at }) // tell every other instance right away
            dbg(`command: session=${sessionID} speech mode -> ${next}`)
            announce([`Speech mode is now ${next}.`], `${sessionID}|cmd|mode-${next}-${bucket}`)
            return
          }

          if (arg !== "" && arg !== "on" && arg !== "off")
            throw new Error(`/speak takes on, off, toggle, mode, verbatim or summarize - not "${prompt.text.trim()}"`)
          const wasOn = enabled.get(sessionID) ?? false
          const next = arg === "" ? !wasOn : arg === "on"
          const at = Date.now() // one timestamp for storage + live state so recency merges stay consistent
          enabled.set(sessionID, next)
          knownAt.set(`enabled:${sessionID}`, at)
          void ctx.storage.set(`${STORE_PREFIX}${sessionID}`, { on: next, at }).catch(() => {})
          publishState("enabled", sessionID, { on: next, at }) // tell every other instance right away
          dbg(`command: session=${sessionID} wasOn=${wasOn} -> next=${next}`)
          if (next) announce(["Speech is on."], `${sessionID}|cmd|0-${bucket}`)
        },
      })
    })

    return () => {
      for (const close of closeWatchers) {
        try { close() } catch { /* already closed */ }
      }
      clearInterval(leaderTimer) // stop heartbeat; the lease dies with us and a standby takes over
      relinquishLeadership()     // hand leadership over immediately instead of waiting out the TTL
      controller.abort()
    }
  },
})