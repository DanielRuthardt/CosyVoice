/**
 * OpenCode plugin: turns the spoken output of the `tts` MCP server (tts_mcp.py) off and on per session.
 *
 * Speech is on by default: the MCP server's instructions ask the agent for a spoken summary at the
 * end of each turn. In a session:
 *   /speech off   no speech in this session
 *   /speech on    speech again
 *   /speech       toggle
 * Off means two things, both stored with the session (new sessions start with speech on):
 * - a session permission rule denies the server's tools (`tts_*`), so the agent cannot speak;
 *   subagent sessions started later inherit it
 * - a session instruction entry tells the agent so, in case the server's instructions still show
 * Every run also stamps the session's metadata, so the TUI part (tui.ts) can confirm it in a toast.
 *
 * Load it from the global config, with the MCP server's name if it is not `tts`:
 *   "plugins": [{ "package": "/path/to/CosyVoice/opencode-plugin", "options": { "server": "tts" } }]
 */
import { Plugin } from "@opencode/plugin"

/** Instruction entry and metadata key of this plugin (tui.ts reads the metadata). */
const KEY = "cosyvoice.speech"

type Rule = { readonly action: string; readonly resource: string; readonly effect: "allow" | "deny" | "ask" }

export default Plugin.define({
  id: "cosyvoice.speech",
  async setup(ctx) {
    const server = typeof ctx.options.server === "string" && ctx.options.server ? ctx.options.server : "tts"
    const deny: Rule = { action: `${server}_*`, resource: "*", effect: "deny" }
    const isDeny = (rule: Rule) => rule.action === deny.action && rule.resource === deny.resource && rule.effect === "deny"
    const note =
      `Spoken output is off in this session: do not call the ${server} tools, and give no spoken summaries. ` +
      `If the user asks for speech, tell them that /speech on turns it on again.`

    async function setSpeech(sessionID: string, on: boolean) {
      const session = await ctx.session.get({ sessionID })
      const rules = (session.permissions ?? []).filter((rule) => !isDeny(rule))
      const wasOn = rules.length === (session.permissions ?? []).length
      await ctx.session.update({ sessionID, permissions: on ? rules : [...rules, deny] })
      if (!on) await ctx.session.instructions.entry.put({ sessionID, key: KEY, value: note })
      else if ((await ctx.session.instructions.entry.list({ sessionID })).some((entry) => entry.key === KEY))
        await ctx.session.instructions.entry.remove({ sessionID, key: KEY })
      // read again just before writing: metadata is replaced as a whole
      const { metadata } = await ctx.session.get({ sessionID })
      await ctx.session.update({
        sessionID,
        metadata: { ...metadata, [KEY]: { speech: on ? "on" : "off", changed: on !== wasOn, at: Date.now() } },
      })
    }

    await ctx.command.transform((editor) => {
      editor.add({
        name: "speech",
        description: "Spoken summaries in this session: on, off, or toggle",
        async execute({ sessionID, prompt }) {
          const arg = prompt.text.trim().toLowerCase()
          if (arg !== "" && arg !== "on" && arg !== "off")
            throw new Error(`/speech takes on, off, or nothing to toggle - not "${prompt.text.trim()}"`)
          const session = await ctx.session.get({ sessionID })
          const on = arg === "" ? (session.permissions ?? []).some(isDeny) : arg === "on"
          await setSpeech(sessionID, on)
        },
      })
    })
  },
})
