/**
 * TUI part of the speech plugin (see index.ts): shows each /speech result in a toast. The server
 * part stamps the session's metadata with the message on every run, so the toast also appears
 * when nothing changed.
 */
import { Plugin } from "@opencode/plugin/tui"

const KEY = "cosyvoice.speech"

export default Plugin.define({
  id: "cosyvoice.speech.tui",
  setup(context) {
    const shown = new Map<string, number>() // session -> time of the last stamp shown
    return context.data.on("session.metadata.updated", (event) => {
      const stamp = event.data.metadata[KEY]
      if (!stamp || typeof stamp !== "object" || Array.isArray(stamp)) return
      const { message, at } = stamp
      // metadata updates for other reasons carry an old stamp; skip it, and anything stale
      if (typeof message !== "string" || typeof at !== "number") return
      if (shown.get(event.data.sessionID) === at || Date.now() - at > 15_000) return
      shown.set(event.data.sessionID, at)
      context.ui.toast.show({ title: "Speech", message, variant: "info", sessionID: event.data.sessionID })
    })
  },
})
