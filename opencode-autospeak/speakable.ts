/**
 * Pure text filtering and sentence splitting for the cosyvoice.autospeak plugin.
 * No OpenCode imports here, so this module stays testable on its own.
 *
 * Text arrives as streaming deltas; complete lines are classified (fence / list /
 * table / heading / quote / prose) against a FiltersConfig plus an ordered rules array
 * (first match wins, evaluated before the category defaults). Sentences are emitted as
 * soon as their punctuation lands - even inside a line that has not ended yet - so
 * speech follows the text closely. Inline code span contents bypass every other filter;
 * path-like spans can optionally be dropped via filters.inlineCode.pathLike.
 */
import type { AutospeakConfig, FiltersConfig } from "./config"
import { isPathLikeSpan } from "./config"

/** Sentences longer than this are split at clause boundaries (or hard-cut). */
export const MAX_CHUNK = 480

export interface MsgState {
  /** Incomplete trailing line of the current message part. */
  cur: string
  /** Classification of `cur`: unknown until its first chars rule out block markers, then prose/skip/tail. */
  kind: "unknown" | "prose" | "skip" | "tail"
  /** Chars at the start of `cur` already emitted as sentences (prose streaming only). */
  emittedUpTo: number
  /** Speakable text from completed lines, not yet emitted. */
  pending: string
  /** Set when a blank line ended a paragraph; the next drain emits the remainder too. */
  paraEnd: boolean
  /** Inside a fenced code block? */
  inFence: boolean
  /** Previous complete line was a list item (for indented continuations). */
  inListItem: boolean
  /** Filter configuration this state was created with; fixed for the message part's lifetime. */
  cfg: AutospeakConfig
}

export function newMsgState(cfg: AutospeakConfig): MsgState {
  return { cur: "", kind: "unknown", emittedUpTo: 0, pending: "", paraEnd: false, inFence: false, inListItem: false, cfg }
}

const FENCE_RE = /^ {0,3}(?:```|~~~)/
const LIST_RE = /^\s*(?:[-*+]\s|\d+[.)]\s)/
const TABLE_RE = /^\s*\|/
const HR_RE = /^\s*(?:-{3,}|\*{3,}|_{3,})\s*$/
const HEADING_RE = /^ {0,3}(#{1,6})\s+(.*)$/
const QUOTE_RE = /^ {0,3}>[ ]?(.*)$/
const ABBREV_RE = /(?:Mr|Mrs|Ms|Dr|Prof|Jr|Sr|etc|vs|e\.g|i\.e)\.$/i

/** Compiled custom rules, cached by pattern string. */
const ruleRes = new Map<string, RegExp>()
function getRule(pattern: string): RegExp | undefined {
  let re = ruleRes.get(pattern)
  if (!re) {
    try { re = new RegExp(pattern); ruleRes.set(pattern, re) } catch { return undefined } // validated at config load; defensive
  }
  return re
}

/** First matching custom rule's action for a line, or undefined when no rule matches. */
function ruleAction(cfg: AutospeakConfig, line: string): "skip" | "read" | undefined {
  for (const r of cfg.rules) {
    const re = getRule(r.pattern)
    if (!re) continue
    re.lastIndex = 0 // patterns with /g must not carry state between lines
    if (re.test(line)) return r.action
  }
  return undefined
}

/** Flatten a table row into comma-separated cell text for tables: "read". */
function flattenTableRow(line: string): string {
  const cells = line.split("|").map((c) => c.trim()).filter((c) => c !== "" && !/^:?-+:?$/.test(c))
  return cells.join(", ")
}

/** Remove markdown that should not be spoken from a line of prose, per the filter config. */
export function filterInline(line: string, cfg: FiltersConfig): string {
  const spans: string[] = [] // kept inline-code contents (placeholder until the end)
  const urls: string[] = [] // kept bare URLs when urls: "read"
  let t = line.replace(/`([^`]*)`/g, (_, content) => {
    if (cfg.inlineCode.content === "skip") return ""
    if (isPathLikeSpan(content) && cfg.inlineCode.pathLike === "skip") return "" // path-like span: dropped per config
    spans.push(content)
    return `\u0000${spans.length - 1}\u0000` // placeholder until the end
  })
  t = t.replace(/!\[[^\]]*\]\([^)]*\)/g, "") // images are never spoken
  if (cfg.links === "skip") t = t.replace(/\[([^\]]*)\]\(([^)]*)\)/g, "")
  else if (cfg.links === "url") t = t.replace(/\[([^\]]*)\]\(([^)]*)\)/g, "$2") // speak the href instead of the text
  else t = t.replace(/\[([^\]]*)\]\([^)]*\)/g, "$1") // links -> their text (default)
  if (cfg.urls === "skip") t = t.replace(/https?:\/\/\S+/g, "")
  else t = t.replace(/https?:\/\/\S+/g, (_, u: string) => { urls.push(u); return `\u0001${urls.length - 1}\u0001` }) // protect kept URLs from the path filter below
  if (cfg.paths === "skip") t = t.replace(/(?<![A-Za-z0-9_])~?\/[^\s]*/g, "") // path-like tokens in prose (not and/or or ratios)
  t = t.replace(/\*\*(.+?)\*\*/g, "$1") // bold
  t = t.replace(/__(.+?)__/g, "$1")
  t = t.replace(/(?<![\w*])\*(?!\s)(.+?)(?<!\s)\*(?![\w])/g, "$1") // italic
  t = t.replace(/(?<![\w_])_(.+?)_(?![\w])/g, "$1")
  t = t.replace(/~~(.+?)~~/g, "$1") // strikethrough
  t = t.replace(/<\/?[a-zA-Z][^>]*>/g, "") // stray HTML tags
  t = t.replace(/\u0000(\d+)\u0000/g, (_, i) => spans[Number(i)] ?? "") // restore code contents verbatim
  t = t.replace(/\u0001(\d+)\u0001/g, (_, i) => urls[Number(i)] ?? "") // restore kept URLs
  return t.replace(/`/g, "").replace(/\s+/g, " ").trim() // stray backticks (unclosed span at end), whitespace
}

/** First sentence boundary at or after `start`: end includes the punctuation, next is where the rest begins. */
function findBoundary(t: string, start: number): { end: number; next: number } | undefined {
  for (let i = Math.max(start, 0); i < t.length; i++) {
    const c = t[i]
    if (c !== "." && c !== "!" && c !== "?") continue
    // A boundary requires whitespace (or end of string) after the punctuation. The old code
    // skipped spaces first and then tested for a space, which could never succeed - it silently
    // killed every mid-line emission, so sentences only escaped on chunk-boundary luck or flushes.
    if (i + 1 < t.length && !/\s/.test(t[i + 1])) continue // decimal like 3.5, glued punctuation
    let j = i + 1
    while (j < t.length && t[j] === " ") j++
    if (c === "." && ABBREV_RE.test(t.slice(0, i + 1))) continue // Mr. / e.g. / etc.
    return { end: i + 1, next: j }
  }
  return undefined
}

/** True if `t` ends inside an unclosed inline code span or link text - emit nothing yet. */
function insideUnclosedInline(t: string): boolean {
  if ((t.match(/`/g) ?? []).length % 2 === 1) return true // inside an open code span
  const stripped = t.replace(/\[[^\]]*\]\([^)]*\)/g, "") // complete links removed first
  let depth = 0
  for (const ch of stripped) {
    if (ch === "[") depth++
    else if (ch === "]") depth--
  }
  return depth > 0
}

/** Split an over-long sentence at clause boundaries, or hard-cut it. Always terminates. */
function splitLong(sentence: string): string[] {
  const out: string[] = []
  let rest = sentence.trim()
  while (rest.length > MAX_CHUNK) {
    const head = rest.slice(0, MAX_CHUNK)
    let cut = Math.max(head.lastIndexOf(";"), head.lastIndexOf(":"), head.lastIndexOf(","))
    if (cut <= 40) cut = head.lastIndexOf(" ")
    if (cut <= 40) cut = MAX_CHUNK - 1
    out.push(rest.slice(0, cut).trim())
    rest = rest.slice(cut + 1).trim()
  }
  if (rest) out.push(rest)
  return out
}

function pushPending(st: MsgState, text: string): void {
  st.pending = st.pending ? `${st.pending} ${text}` : text
}

/** Emit complete sentences from `pending`; with force, also emit the remainder. */
function drain(st: MsgState, force: boolean): string[] {
  const out: string[] = []
  for (;;) {
    const b = findBoundary(st.pending, 0)
    if (!b) break
    const sentence = st.pending.slice(0, b.end).trim()
    st.pending = st.pending.slice(b.next)
    if (sentence) out.push(...splitLong(sentence))
  }
  if (force && st.pending.trim()) {
    const s = st.pending.trim()
    st.pending = ""
    out.push(...splitLong(s))
  }
  return out
}

/** Classify and store one complete line. */
function finishLine(st: MsgState, line: string): void {
  // A prose line whose sentences were already streamed via streamTail: keep only the remainder.
  if (st.kind === "prose" && st.emittedUpTo > 0) {
    const rest = filterInline(line.slice(st.emittedUpTo), st.cfg.filters).trim()
    st.kind = "unknown"
    st.emittedUpTo = 0
    if (rest) pushPending(st, rest)
    return
  }
  st.inListItem = false
  const f = st.cfg.filters
  if (FENCE_RE.test(line)) {
    st.inFence = !st.inFence
    return // fence markers themselves are never spoken
  }
  if (st.inFence) {
    if (f.codeBlocks === "read") {
      const t = filterInline(line, f).trim()
      if (t) pushPending(st, t)
    }
    return // code-block content: dropped unless filters.codeBlocks is "read"
  }
  const trimmed = line.trim()
  if (trimmed === "") {
    st.paraEnd = true
    return
  }
  // Custom rules first: they can override any category below.
  const ra = ruleAction(st.cfg, line)
  if (ra === "skip") return
  if (LIST_RE.test(line)) {
    st.inListItem = true
    if (f.lists === "read" || ra === "read") pushPending(st, filterInline(trimmed.replace(LIST_RE, ""), f)) // markers stripped, contents spoken
    return
  }
  if (st.inListItem && /^\s{2,}/.test(line)) {
    if (f.lists === "read" || ra === "read") pushPending(st, filterInline(trimmed, f)) // indented continuation of a read list item
    return
  }
  if (TABLE_RE.test(line)) {
    if (f.tables === "read" || ra === "read") {
      const flat = flattenTableRow(line)
      if (flat) pushPending(st, flat)
    }
    return
  }
  if (HR_RE.test(trimmed)) return
  const h = HEADING_RE.exec(line)
  if (h) {
    if (f.headings === "read" || ra === "read") pushPending(st, filterInline(h[2], f)) // markers stripped
    return
  }
  const q = QUOTE_RE.exec(line)
  if (q && q[1].trim()) {
    if (f.quotes === "read" || ra === "read") pushPending(st, filterInline(q[1], f))
    return
  }
  const prose = filterInline(trimmed, f)
  if (prose) pushPending(st, prose)
}

/** Feed one delta of a message part; returns the sentences that became speakable. */
export function feed(st: MsgState, delta: string): string[] {
  st.cur += delta
  const out: string[] = []
  let nl = st.cur.indexOf("\n")
  while (nl !== -1) {
    finishLine(st, st.cur.slice(0, nl))
    st.cur = st.cur.slice(nl + 1)
    st.kind = "unknown" // classification belongs to the line that just completed
    st.emittedUpTo = 0
    out.push(...drain(st, st.paraEnd))
    st.paraEnd = false
    nl = st.cur.indexOf("\n")
  }
  out.push(...streamTail(st))
  return out
}

/** Stream sentences from the incomplete trailing line (prose lines only). */
function streamTail(st: MsgState): string[] {
  const out: string[] = []
  const f = st.cfg.filters
  if (st.inFence && f.codeBlocks === "skip") return out // never speak code-block content, even mid-line
  if (st.kind === "skip" || st.kind === "tail") return out
  if (st.kind === "unknown") {
    if (FENCE_RE.test(st.cur)) {
      st.kind = "skip" // fence marker line: tracked for state, never spoken
      return out
    }
    const ra = ruleAction(st.cfg, st.cur)
    if (ra === "skip") {
      st.kind = "skip"
      return out
    }
    if (LIST_RE.test(st.cur)) {
      st.inListItem = true
      st.kind = f.lists === "read" || ra === "read" ? "tail" : "skip" // read lists emit on line completion (markers stripped there)
      return out
    }
    if (TABLE_RE.test(st.cur)) {
      st.kind = f.tables === "read" || ra === "read" ? "tail" : "skip"
      return out
    }
    if (HR_RE.test(st.cur.trim())) {
      st.kind = "skip"
      return out
    }
    const isHeading = /^ {0,3}#{1,6}\s/.test(st.cur)
    const isQuote = /^ {0,3}>/.test(st.cur)
    if (isHeading || isQuote) {
      // headings and quotes are short; emit them when the line completes - unless configured to skip
      st.kind = (isHeading ? f.headings === "read" : f.quotes === "read") || ra === "read" ? "tail" : "skip"
      return out
    }
    if (st.cur.length >= 5) st.kind = "prose"
    else return out
  }
  for (;;) {
    const b = findBoundary(st.cur, st.emittedUpTo)
    if (!b) break
    // Only the not-yet-spoken part: slicing from 0 re-emitted every earlier sentence of the
    // line glued onto this one (buffer buildup), because emittedUpTo marks consumed chars.
    const prefix = st.cur.slice(st.emittedUpTo, b.end)
    if (insideUnclosedInline(prefix)) break // inside `...` or [ ... - wait for it to close
    const sentence = filterInline(prefix, f).trim()
    if (sentence) out.push(...splitLong(sentence))
    st.emittedUpTo = b.next
  }
  return out
}

/** End of a message part: process the trailing partial line, then emit everything left. */
export function flush(st: MsgState): string[] {
  const out: string[] = []
  if (st.cur.trim()) finishLine(st, st.cur)
  st.cur = ""
  st.kind = "unknown"
  st.emittedUpTo = 0
  st.inFence = false
  st.inListItem = false
  out.push(...drain(st, true))
  return out
}