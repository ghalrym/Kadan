# Kadan agents across your computers

Every computer signed into your Kadan server can run its own optional Kadan agent using the AI models downloaded on that computer. **Kadan** coordinates agents across your network, **Tsuchi** stores each computer's local history and the server's shared message queue and Group Chat, and **Hikari** runs each computer's own downloaded models locally.

## Turning an agent on or off on each computer

Open **Settings › Computers & folders** on any desktop computer to toggle **Run a Kadan agent on this computer**:

- **On:** This computer runs its own Kadan agent on the AI models downloaded directly on this computer. Its agent appears in the sidebar and in **Group Chat** across all devices signed into your server.
- **Off:** This computer runs no local agent or AI model workers, never prompts for AI model downloads on this computer, and shows no inactive agent in the sidebar or Group Chat. Turning the switch off hides and pauses that computer's agent without deleting its saved chats, memories, or downloaded files.
- A newly connected computer starts with this switch **off** unless it already has an existing local Kadan agent on disk (so connecting a standalone computer to your server never loses your existing agent). A computer hosting the server starts with it **on**, and can also toggle it off if you want a server without local AI models.

## What stays on each computer

Each computer's Kadan agent is self-contained on its own hardware:

- **AI models & model settings:** Downloaded checkpoints and chat model choices apply only to that computer. One computer's agent never borrows models from another computer. Open **Settings › AI models** and pick a computer at the top to manage that computer's downloads.
- **Space, Routines, Plugins, Memories, Personality, and Sleep & Dreaming:** All belong to that computer's agent and stay purely on that computer. When viewing another computer's Space, Plugins, Routines, or Agent settings from a different device, they are available whenever that computer is online; if that computer is offline, Kadan lets you know it needs to be open to view them.

## Talking to agents online and offline

- **Your own computer's agent:** When you are sitting at a computer whose Kadan agent is turned on, you can keep chatting with that computer's agent and using its Space, Routines, Plugins, and downloaded AI models even when your main server is unreachable. Your messages sync back to the server automatically when it reconnects.
- **Another computer's agent while online:** Open that computer's agent from the sidebar to read its synced chat and send messages directly to its model.
- **Another computer's agent while offline:** You can still read its synced chat history and send new messages. Those messages show as **Queued** and run automatically as soon as that computer comes back online.
- **Message order:** Messages enter an agent's chat in the exact order that agent receives them. If a message was queued while a computer was offline and another message reached the agent earlier, the agent reads and answers them in arrival order without rewriting earlier conversation history.

## Group Chat across your network

Every computer with **Run a Kadan agent on this computer** turned on joins the shared **Group Chat** hosted by your server alongside any connected outside agents. You can `@`-tag any computer's Kadan agent (or several at once), and each replies using the model, memories, Space, and plugins on its own computer. If two computers' agents share the same display name, Kadan shows their computer name so you can tell them apart. If a tagged computer is offline, its turn waits until it reconnects.
