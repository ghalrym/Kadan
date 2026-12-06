# Service status

Kadan stays quiet when everything is working. A status line appears under **Settings** in the sidebar—and above the chat message box—only when something needs your attention. All controls for your agent's data and AI models live in [Settings](../settings/overview.md). Status checks run regularly, so these lines can take a few seconds to update after a change. Loading and connection failures are always shown clearly rather than looking ready or empty.

## Not connected in the desktop app

When the Kadan desktop app cannot reach Kadan—because another computer running Kadan is turned off, or Kadan is stopped on this computer—the app opens directly into **Tasks** instead of blocking on a connecting screen. External coding tools installed on this computer continue to work normally.

- **Main agent and server-backed views:** Your agent appears in the sidebar marked **Not connected**, and opening **Chat**, **Group Chat**, **Space**, **Plugins**, **Routines**, **Settings › Your agent**, or **Settings › AI models** explains that Kadan isn't connected while local coding tools still work, with **Try again** (or **Sign in** when sign-in is required), **Open Tasks**, and **Change computer** / **Open Advanced settings**.
- **Inkling:** Shows **Not connected** in **Settings › Coding tools** and in the AI model picker whenever Kadan or its AI models are unavailable.
- **Reconnecting:** Kadan checks for reconnection automatically in the background and restores your agent without interrupting or leaving an open coding task.

## Storage unavailable

If Kadan can't reach its storage (**Tsuchi**), it cannot reliably load agents or confirm that new messages were saved. Kadan never disguises a storage problem as an empty list or a successful save:

- **In chat:** Shows "{name} can't reach its memories and chats right now." with **Open Advanced**.
- **In the sidebar:** Shows "Can't connect to Kadan." with **Try again**.

## Chat and AI model readiness

Chat may need an approved AI model download—or a restart if a part of Kadan isn't running—in [Settings › AI models](../settings/ai-models.md):

- **Model not downloaded yet:** Shows "{name} needs its chat AI model before it can reply." with **Set up chat**, or "The chat AI model didn't finish downloading, so {name} can't reply yet." with **Finish setup** if a previous download stopped or failed; both open **AI models**.
- **Download running:** Shows "{name} is getting ready…".
- **Other AI model problems:** Shows "{name} can't reply because its AI models aren't running." with **Open AI models**. The underlying service message is in **Settings › Advanced › Troubleshooting**, not in the chat.

Even when chat isn't ready, the message box remains usable for [saving chat notes](saving-chat-notes.md) as long as storage is reachable. Once chat returns, your agent does not automatically answer notes saved while it was unavailable.

Chat readiness indicates that the chat model is downloaded and available—not that it is already loaded into memory, that speech or image abilities are ready, or that work will [start instantaneously](runner-availability.md). A later request can still wait or fail.

An agent card's last-active label reflects its most recent delivered reply; it does not mean the agent is currently working or that all background work has finished.
