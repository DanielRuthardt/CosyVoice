/**
 * TUI part of the speech switch (see index.ts): confirms each /speech in a toast. The server part
 * stamps the session's metadata on every run, so the toast also appears when nothing changed.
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
      const { speech, changed, at } = stamp
      // metadata updates for other reasons carry an old stamp; skip it, and anything stale
      if (typeof at !== "number" || shown.get(event.data.sessionID) === at || Date.now() - at > 15_000) return
      shown.set(event.data.sessionID, at)
      context.ui.toast.show({
        title: "Speech",
        message: `Spoken summaries are ${changed ? "now" : "already"} ${speech === "off" ? "off" : "on"} in this session.`,
        variant: "info",
        sessionID: event.data.sessionID,
      })
    })
  },
})
