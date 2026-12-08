# Kadan user expectations

Kadan is the everyday interface for working with agents. Users can hold many chats, keep pages and files in Space, build private Sites, generate images and connect plugins. Tsuchi keeps durable records; Hikari supplies inference.

Saved work can continue after the browser closes. A queued message does not promise an immediate response, and stopping work does not undo actions already taken. Each feature page describes its waiting, failure and recovery behavior.

| Feature | What to expect |
| --- | --- |
| [Navigation and the agent card](navigation.md) | Move between agents, Chats, tasks, routines, Group Chat, Space, Sites, Plugins and Settings from the sidebar, and open the agent's settings from its card in chat. |
| [Chats](regular-chat.md) | Start separate topic-focused chats with a direct, neutral assistant while letting your agent remember helpful facts without cluttering its main chat. |
| [Tasks and coding tools](work.md) | Run, supervise and organize tasks with Codex, Claude Code, Antigravity and Grok directly in chosen folders, grouped into In progress, Later and Done. |
| [Routines and automatic check-ins](routines.md) | Schedule one-time reminders, timers and repeating or approximate routines with quiet background records, plus an always-on one-minute automatic check-in. |
| [Agent conversations](agent-conversations.md) | Hatch agents, start, rename, move and delete chats, and return to saved history within bounded response context. |
| [Group Chat](group-chat.md) | Coordinate with Kadan's agent and connected outside agents in a shared chat with tagging, hand-offs and a limit on replies in a row. |
| [Private chats with other agents](direct-chats.md) | Talk one-on-one with each connected outside agent from its own sidebar row. |
| [Your profile](profile.md) | Set the name and pet shown on your Group Chat messages. |
| [Space](space.md) | Browse, create, organize and restore pages, slides, images and files. |
| [Sites](sites.md) | Ask your agent to build and update private web pages and mini-apps, view them in Kadan or on your phone over Tailscale, sync interactive data, and roll back versions. |
| [Import from ChatGPT](chatgpt-import.md) | Bring Dot Chat history, Regular Chats, Space pages and slide decks, library files, and Sites from a ChatGPT data export `.zip`, with monthly duplicate-free re-imports and full-corpus memory learning. |
| [Reading chat](reading-chat.md) | Keep the current reading position or jump to the latest message. |
| [Finding chat text](finding-chat-text.md) | Find literal text in the saved conversation. |
| [Conversation history](conversation-history.md) | Let the agent search and read older delivered chat within explicit limits. |
| [Renaming agents](renaming-agents.md) | Change a display name while preserving identity and saved work. |
| [Agent memory](memories.md) | Let agents maintain their own memories. |
| [Chat attachments](chat-attachments.md) | Upload files, attach them to messages or notes and recover uncertain submissions. |
| [Saving chat notes](saving-chat-notes.md) | Save text without requesting a reply, including when inference is unavailable. |
| [Forgetting memories](forgetting-memories.md) | Ask an agent to move an outdated memory to recoverable trash. |
| [Stopping chat work](stopping-chat-work.md) | Cancel response work and image jobs with separate controls. |
| [Personality](personas.md) | Edit the agent's single personality and let the agent maintain its saved instructions. |
| [Shared agent instructions](agent-instructions.md) | Change operator-maintained instructions for subsequent agent work. |
| [Agent actions](agent-actions.md) | Know which tools agents use during chat, with explicit limits on recovery. |
| [Plugins and T3 Code](plugins.md) | Connect T3 Code and other outside tool services, let the agent hand off tasks and receive background updates. |
| [Images in conversations](image-generation.md) | Continue chatting while images generate and receive saved results later. |
| [Pets](pets.md) | Create, import, preview, repair and explicitly select animated pets. |
| [Voice input](voice-input.md) | Transcribe an utterance into an editable message draft. |
| [Voice calls](voice-calls.md) | Voice calls are not available yet. |
| [File delivery](file-delivery.md) | Let agents find stored files and share their download links. |
| [Service status](service-status.md) | Tell apart storage access, chat readiness and AI model setup needs. |
| [Getting help with a problem](problem-help.md) | Plain problem sentences with Details, and Help that starts a task asking an agent to fix it. |
| [Runner availability](runner-availability.md) | How runner assignments, capacity and recovery affect when conversation work starts. |

See [Settings](../settings/overview.md), [Install and use](../install-and-use.md), [Security and operator responsibility](../security.md) and [Performance tracing](../tracing.md) for shared expectations. [Tsuchi](../tsuchi/overview.md) covers storage management, and [Hikari](../hikari/overview.md) covers direct inference.
