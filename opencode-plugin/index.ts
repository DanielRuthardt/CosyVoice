/**
 * OpenCode plugin: spoken output of the `tts` MCP server (tts_mcp.py), per session.
 *
 * Speech is on by default: the MCP server's instructions ask the agent for a spoken summary at the
 * end of each turn, and when the speaker changes it begins with "Hey, Otto here, working on ...".
 * In a session:
 *   /speech off          no speech in this session
 *   /speech on           speech again
 *   /speech              toggle
 *   /speech name         which name this session speaks as
 *   /speech name Ida     speak as Ida;  /speech name auto: the automatic name again
 * Off means two things, both stored with the session (new sessions start with speech on):
 * - a session permission rule denies the server's tools (`tts_*`), so the agent cannot speak;
 *   subagent sessions started later inherit it
 * - a session instruction entry tells the agent so, in case the server's instructions still show
 * A chosen name goes to the speaker state of the MCP server (see tts_speaker.py), in the daemon's
 * run directory next to this plugin: .daemon/speaker-names/<session ID>.
 * Every run stamps the session's metadata with a message, which the TUI part (tui.ts) shows.
 *
 * Load it from the global config, with the MCP server's name if it is not `tts`:
 *   "plugins": [{ "package": "/path/to/CosyVoice/opencode-plugin", "options": { "server": "tts" } }]
 */
import { mkdirSync, readFileSync, renameSync, rmSync, writeFileSync } from "node:fs"
import { join } from "node:path"
import { fileURLToPath } from "node:url"
import { Plugin } from "@opencode/plugin"

/** Instruction entry and metadata key of this plugin (tui.ts reads the metadata). */
const KEY = "cosyvoice.speech"
/** The MCP server's run directory, in this checkout (tts_mcp.py: RUN_DIR). */
const RUN_DIR = fileURLToPath(new URL("../.daemon/", import.meta.url))
/** As tts_speaker.py: session IDs are file names there; names are letters with ' - or space between. */
const SESSION = /^[A-Za-z0-9_-]{1,128}$/
const NAME = /^\p{L}+(?:['\- ]\p{L}+)*$/u

type Rule = { readonly action: string; readonly resource: string; readonly effect: "allow" | "deny" | "ask" }

function readText(path: string): string | undefined {
  try {
    return readFileSync(path, "utf8").trim()
  } catch {
    return undefined
  }
}

export default Plugin.define({
  id: "cosyvoice.speech",
  async setup(ctx) {
    const server = typeof ctx.options.server === "string" && ctx.options.server ? ctx.options.server : "tts"
    const deny: Rule = { action: `${server}_*`, resource: "*", effect: "deny" }
    const isDeny = (rule: Rule) => rule.action === deny.action && rule.resource === deny.resource && rule.effect === "deny"
    const note =
      `Spoken output is off in this session: do not call the ${server} tools, and give no spoken summaries. ` +
      `If the user asks for speech, tell them that /speech on turns it on again.`

    async function stamp(sessionID: string, message: string) {
      const { metadata } = await ctx.session.get({ sessionID }) // metadata is replaced as a whole
      await ctx.session.update({ sessionID, metadata: { ...metadata, [KEY]: { message, at: Date.now() } } })
    }

    async function setSpeech(sessionID: string, on: boolean) {
      const session = await ctx.session.get({ sessionID })
      const rules = (session.permissions ?? []).filter((rule) => !isDeny(rule))
      const wasOn = rules.length === (session.permissions ?? []).length
      await ctx.session.update({ sessionID, permissions: on ? rules : [...rules, deny] })
      if (!on) await ctx.session.instructions.entry.put({ sessionID, key: KEY, value: note })
      else if ((await ctx.session.instructions.entry.list({ sessionID })).some((entry) => entry.key === KEY))
        await ctx.session.instructions.entry.remove({ sessionID, key: KEY })
      await stamp(sessionID, `Spoken summaries are ${on === wasOn ? "already" : "now"} ${on ? "on" : "off"} in this session.`)
    }

    /** The automatic name the MCP server gave this session, if it has spoken. */
    function automaticName(sessionID: string): string | undefined {
      try {
        const state = JSON.parse(readFileSync(join(RUN_DIR, "speakers.json"), "utf8"))
        const name = state?.names?.[sessionID]?.name
        return typeof name === "string" ? name : undefined
      } catch {
        return undefined
      }
    }

    async function setName(sessionID: string, name: string) {
      if (!SESSION.test(sessionID)) throw new Error(`unusual session ID ${sessionID}: no name can be stored for it`)
      const dir = join(RUN_DIR, "speaker-names")
      const file = join(dir, sessionID)
      if (name === "") {
        const chosen = readText(file)
        const auto = automaticName(sessionID)
        const current = chosen || auto
        await stamp(sessionID, current ? `This session speaks as ${current}.` : "This session gets its name when it first speaks.")
      } else if (name.toLowerCase() === "auto") {
        rmSync(file, { force: true })
        const auto = automaticName(sessionID)
        await stamp(sessionID, auto ? `This session speaks as ${auto} again.` : "This session gets its name when it first speaks.")
      } else {
        if (!NAME.test(name) || name.length > 24)
          throw new Error(`"${name}" cannot be spoken as a name: use up to 24 letters, with single spaces, hyphens or apostrophes between`)
        mkdirSync(dir, { recursive: true })
        writeFileSync(`${file}.tmp`, `${name}\n`)
        renameSync(`${file}.tmp`, file) // the MCP server never reads half a name
        await stamp(sessionID, `This session now speaks as ${name}.`)
      }
    }

    await ctx.command.transform((editor) => {
      editor.add({
        name: "speech",
        description: "Spoken summaries in this session: on, off, toggle, or name <name|auto>",
        async execute({ sessionID, prompt }) {
          const [word = "", ...rest] = prompt.text.trim().split(/\s+/)
          const arg = word.toLowerCase()
          if (arg === "name") return setName(sessionID, rest.join(" "))
          if (arg !== "" && arg !== "on" && arg !== "off")
            throw new Error(`/speech takes on, off, name, or nothing to toggle - not "${prompt.text.trim()}"`)
          const session = await ctx.session.get({ sessionID })
          await setSpeech(sessionID, arg === "" ? (session.permissions ?? []).some(isDeny) : arg === "on")
        },
      })
    })
  },
})
