/**
 * Configuration for the cosyvoice.autospeak plugin.
 *
 * OpenCode's config schema only allows `string` or `{ package, options }` plugin entries,
 * so options cannot be passed from opencode.json to a local-directory plugin. Instead this
 * module reads a dedicated JSON file: $AUTOSPEAK_CONFIG if set, else ~/.config/opencode/autospeak.json.
 *
 * Every default equals the plugin's historical behavior, so an absent or empty config file
 * changes nothing until options are opted into. Parsing never throws: unknown keys and bad
 * values produce warnings (returned for logging) and fall back to defaults.
 */
import { readFileSync } from "node:fs"

export type SkipRead = "skip" | "read"
export type LinkMode = "text" | "url" | "skip"
export type StreamMode = "auto" | "on" | "off"
export type SummarizeMode = "verbatim" | "summarize"
export type OnFailure = "speak-raw" | "silent"

export interface InlineCodeConfig {
  /** What to do with the contents of `inline code` spans. */
  content: SkipRead
  /** Path-like spans (leading / or ~/ plus two more slashes, or a file extension) follow this; command tokens like `/speak on` are always spoken. */
  pathLike: SkipRead
}

export interface FiltersConfig {
  codeBlocks: SkipRead
  lists: SkipRead
  tables: SkipRead
  headings: SkipRead
  quotes: SkipRead
  links: LinkMode
  urls: SkipRead
  paths: SkipRead
  inlineCode: InlineCodeConfig
}

/** Custom per-line rule; first match wins, evaluated before the category defaults. */
export interface Rule {
  pattern: string
  action: SkipRead
}

export interface SummarizeConfig {
  mode: SummarizeMode
  /** OpenAI-compatible endpoint (LM Studio by default). */
  baseUrl: string
  /** Model id; required when mode is "summarize". */
  model: string
  /** Prompt template; `{text}` is replaced with the buffered message prose. */
  prompt: string
  maxTokens: number
  /** Sent as `reasoning_effort` when non-empty (LM Studio / OpenAI); "none" stops reasoning models from burning the token budget on thinking. Empty = omit. */
  reasoningEffort: string
  onFailure: OnFailure
}

export interface AutospeakConfig {
  port: number
  stream: StreamMode
  filters: FiltersConfig
  rules: Rule[]
  summarize: SummarizeConfig
}

/** Historical behavior, verbatim. */
export const DEFAULT_CONFIG: AutospeakConfig = {
  port: 50777,
  stream: "auto",
  filters: {
    codeBlocks: "skip",
    lists: "skip",
    tables: "skip",
    headings: "read",
    quotes: "read",
    links: "text",
    urls: "skip",
    paths: "skip",
    inlineCode: { content: "read", pathLike: "read" },
  },
  rules: [],
  summarize: {
    mode: "verbatim",
    baseUrl: "http://127.0.0.1:1234/v1",
    model: "",
    prompt: "Condense the following assistant reply for listening aloud. Keep every key fact, decision and number; drop code, file paths, URLs and formatting. Plain sentences only, no markdown:\n\n{text}",
    maxTokens: 250,
    reasoningEffort: "",
    onFailure: "speak-raw",
  },
}

const SKIP_READ = new Set(["skip", "read"])
const LINK_MODES = new Set(["text", "url", "skip"])
const STREAM_MODES = new Set(["auto", "on", "off"])
const SUMMARIZE_MODES = new Set(["verbatim", "summarize"])
const ON_FAILURES = new Set(["speak-raw", "silent"])

function warn(warnings: string[], msg: string): void {
  warnings.push(msg)
}

/** Coerce one value to an allowed enum, warning and falling back when invalid. */
function pick<T extends string>(value: unknown, allowed: Set<string>, fallback: T, where: string, warnings: string[]): T {
  if (typeof value === "string" && allowed.has(value)) return value as T
  warn(warnings, `config: ${where} = ${JSON.stringify(value)} is not one of [${[...allowed].join(", ")}]; using "${fallback}"`)
  return fallback
}

function pickNumber(value: unknown, fallback: number, where: string, warnings: string[], min = 0, max = Number.MAX_SAFE_INTEGER): number {
  if (typeof value === "number" && Number.isFinite(value) && value >= min && value <= max) return value
  warn(warnings, `config: ${where} = ${JSON.stringify(value)} is not a finite number in [${min}, ${max}]; using ${fallback}`)
  return fallback
}

function pickString(value: unknown, fallback: string, where: string, warnings: string[]): string {
  if (typeof value === "string") return value
  warn(warnings, `config: ${where} = ${JSON.stringify(value)} is not a string; using "${fallback}"`)
  return fallback
}

/** Parse the rules array; invalid entries are dropped with a warning. */
function parseRules(value: unknown, warnings: string[]): Rule[] {
  if (value === undefined) return []
  if (!Array.isArray(value)) {
    warn(warnings, `config: rules must be an array; ignoring`)
    return []
  }
  const out: Rule[] = []
  value.forEach((r, i) => {
    if (typeof r !== "object" || r === null) {
      warn(warnings, `config: rules[${i}] is not an object; skipped`)
      return
    }
    const o = r as Record<string, unknown>
    const pattern = typeof o.pattern === "string" ? o.pattern : undefined
    if (!pattern) {
      warn(warnings, `config: rules[${i}].pattern missing or not a string; skipped`)
      return
    }
    try { new RegExp(pattern) } catch (e) {
      warn(warnings, `config: rules[${i}].pattern "${pattern}" is not a valid regex (${e instanceof Error ? e.message : String(e)}); skipped`)
      return
    }
    const action = pick(o.action, SKIP_READ, "skip", `rules[${i}].action`, warnings)
    out.push({ pattern, action })
  })
  return out
}

/** Merge one raw config object over the defaults; returns the result plus any warnings. */
function apply(raw: Record<string, unknown>, base: AutospeakConfig, warnings: string[]): AutospeakConfig {
  const known = new Set(["port", "stream", "filters", "rules", "summarize"])
  for (const k of Object.keys(raw)) if (!known.has(k)) warn(warnings, `config: unknown top-level key "${k}"; ignored`)

  const fRaw = raw.filters
  let filters = { ...base.filters }
  if (fRaw !== undefined) {
    if (typeof fRaw !== "object" || fRaw === null) {
      warn(warnings, `config: filters must be an object; using defaults for it`)
    } else {
      const o = fRaw as Record<string, unknown>
      const knownF = new Set(["codeBlocks", "lists", "tables", "headings", "quotes", "links", "urls", "paths", "inlineCode"])
      for (const k of Object.keys(o)) if (!knownF.has(k)) warn(warnings, `config: unknown filters key "${k}"; ignored`)
      filters = {
        codeBlocks: pick(o.codeBlocks, SKIP_READ, base.filters.codeBlocks, "filters.codeBlocks", warnings),
        lists: pick(o.lists, SKIP_READ, base.filters.lists, "filters.lists", warnings),
        tables: pick(o.tables, SKIP_READ, base.filters.tables, "filters.tables", warnings),
        headings: pick(o.headings, SKIP_READ, base.filters.headings, "filters.headings", warnings),
        quotes: pick(o.quotes, SKIP_READ, base.filters.quotes, "filters.quotes", warnings),
        links: pick(o.links, LINK_MODES, base.filters.links, "filters.links", warnings),
        urls: pick(o.urls, SKIP_READ, base.filters.urls, "filters.urls", warnings),
        paths: pick(o.paths, SKIP_READ, base.filters.paths, "filters.paths", warnings),
        inlineCode: { ...base.filters.inlineCode },
      }
      const ic = o.inlineCode
      if (ic !== undefined) {
        if (typeof ic !== "object" || ic === null) warn(warnings, `config: filters.inlineCode must be an object; using defaults for it`)
        else {
          const io = ic as Record<string, unknown>
          for (const k of Object.keys(io)) if (!new Set(["content", "pathLike"]).has(k)) warn(warnings, `config: unknown filters.inlineCode key "${k}"; ignored`)
          filters.inlineCode.content = pick(io.content, SKIP_READ, base.filters.inlineCode.content, "filters.inlineCode.content", warnings)
          filters.inlineCode.pathLike = pick(io.pathLike, SKIP_READ, base.filters.inlineCode.pathLike, "filters.inlineCode.pathLike", warnings)
        }
      }
    }
  }

  const sRaw = raw.summarize
  let summarize = { ...base.summarize }
  if (sRaw !== undefined) {
    if (typeof sRaw !== "object" || sRaw === null) warn(warnings, `config: summarize must be an object; using defaults for it`)
    else {
      const o = sRaw as Record<string, unknown>
      const knownS = new Set(["mode", "baseUrl", "model", "prompt", "maxTokens", "reasoningEffort", "onFailure"])
      for (const k of Object.keys(o)) if (!knownS.has(k)) warn(warnings, `config: unknown summarize key "${k}"; ignored`)
      summarize = {
        mode: pick(o.mode, SUMMARIZE_MODES, base.summarize.mode, "summarize.mode", warnings),
        baseUrl: pickString(o.baseUrl ?? base.summarize.baseUrl, base.summarize.baseUrl, "summarize.baseUrl", warnings),
        model: typeof o.model === "string" ? o.model : base.summarize.model,
        prompt: pickString(o.prompt ?? base.summarize.prompt, base.summarize.prompt, "summarize.prompt", warnings),
        maxTokens: pickNumber(o.maxTokens ?? base.summarize.maxTokens, base.summarize.maxTokens, "summarize.maxTokens", warnings, 16, 4096),
        reasoningEffort: typeof o.reasoningEffort === "string" ? o.reasoningEffort : base.summarize.reasoningEffort,
        onFailure: pick(o.onFailure, ON_FAILURES, base.summarize.onFailure, "summarize.onFailure", warnings),
      }
    }
  }

  return {
    port: typeof raw.port === "number" ? raw.port : base.port,
    stream: pick(raw.stream, STREAM_MODES, base.stream, "stream", warnings),
    filters,
    rules: parseRules(raw.rules, warnings),
    summarize,
  }
}

/** Read and validate the config file. Never throws; missing file means pure defaults. */
export function loadConfig(): { config: AutospeakConfig; path: string | null; warnings: string[] } {
  const warnings: string[] = []
  const envPath = process.env.AUTOSPEAK_CONFIG?.trim()
  const home = process.env.HOME ?? process.env.USERPROFILE ?? ""
  const path = envPath || (home ? `${home}/.config/opencode/autospeak.json` : null)
  if (!path) return { config: structuredClone(DEFAULT_CONFIG), path: null, warnings }

  let raw: unknown
  try {
    raw = JSON.parse(readFileSync(path, "utf8"))
  } catch (e) {
    const code = (e as NodeJS.ErrnoException).code
    if (code === "ENOENT") return { config: structuredClone(DEFAULT_CONFIG), path, warnings: [`config: ${path} not found; using defaults`] }
    warn(warnings, `config: cannot read ${path}: ${e instanceof Error ? e.message : String(e)}; using defaults`)
    return { config: structuredClone(DEFAULT_CONFIG), path, warnings }
  }
  if (typeof raw !== "object" || raw === null || Array.isArray(raw)) {
    warn(warnings, `config: ${path} is not a JSON object; using defaults`)
    return { config: structuredClone(DEFAULT_CONFIG), path, warnings }
  }
  const config = apply(raw as Record<string, unknown>, DEFAULT_CONFIG, warnings)
  return { config, path, warnings }
}

/** True if an inline-code span looks like a filesystem path rather than a command token. */
export function isPathLikeSpan(span: string): boolean {
  const s = span.trim()
  if (!s) return false
  if (/^(~\/|\/)/.test(s)) return (s.match(/\//g)?.length ?? 0) >= 3 // leading slash plus two more
  return /\.[A-Za-z]{1,5}$/.test(s) // file extension like .ts, .py, .log
}