# Agent conversations

Kadan opens directly into one ever-persistent chat with your agent — no setup form or hatch screen is required. On a fresh installation, the server automatically provisions a default **Kadan Agent** with the default avatar, a starter personality, and an opening greeting asking what you would like to name it. As you chat, the agent asks one natural question at a time to learn its name (renaming itself live in Kadan), your name (saved to memory), and its vibe, role, communication style, and appearance. Users can also [rename agents](renaming-agents.md) manually at any time, or permanently delete the agent and all its memories from [Settings › Your agent](../settings/your-agent.md) to start fresh. **Delete** asks first and only works after the user types the agent's name; it can't be undone.

A chat with no messages says "Say hello to {name}" and offers three starter messages. Choosing one fills the message box without sending it. The starters are hidden while the agent can't reply yet.

## Single persistent chat

Each agent has one ever-persistent chat stored in Tsuchi. Kadan opens that chat automatically when it loads, creating it on first use. Whenever more than 30 minutes pass between messages (including when you return and send a new message after being inactive for over 30 minutes), Kadan draws a timestamp divider bar across the chat (`--- XX:XX am/pm ---`) so the elapsed time is clear.

The chat handles context compaction automatically so users never need to start new chats or manually compact. After more than 30 minutes of inactivity, the server auto-compacts older messages into a durable rolling summary in the background while keeping all earlier messages intact in saved history. During long active sessions, Kadan also compacts older messages automatically as the chat approaches the AI model's context budget, keeping the most recent messages verbatim and preserving all saved history.

One unsent draft is kept per agent in the current browser tab; it can be lost when the tab closes and is not a saved message. When refresh opens a different agent, Kadan waits for that agent’s chat rather than showing the previous agent’s. If loading fails, it reports the problem; **Try again** refreshes the records. A failed refresh for the same agent leaves its last loaded chat visible.

Users can [upload files and attach them](chat-attachments.md) to a message or note. Core memories are loaded automatically into the conversation, and relevant saved memories are recalled when a message mentions them; the agent can also use its tools to search saved documents and deeper memories. Upload confirmation is separate from message delivery. Sending saves the message and queues work. Users can keep typing and send more messages while earlier work waits. Replies can be delayed by other work or model loading. The agent can finish work without sending a visible reply; stopped work remains visible. When an error interrupts a response, Kadan retries up to three times automatically; if the response still cannot be completed, the agent replies in chat letting the user know it struggled to complete the task without sharing exact error details unless the user asks for details. Failed responses are never shown as error notices in the chat interface.

Each queued reply receives the conversation through the message that requested it. Kadan preserves the text people and agents wrote, including indentation. Message identifiers and attached file references stay separate from that text. Kadan also gives the agent quiet background awareness of the local day, time of day, and longer pauses between messages without altering what people wrote, and lets the agent check the exact local clock when needed. Background updates are identified as results from the service that produced them. Earlier saved replies retain their original wording and can be edited in Tsuchi’s Conversations view. If Kadan cannot identify an action in an older saved response after an upgrade, it stops before repeating any work and lets the user know it struggled to complete the task. Messages already delivered remain available.

The standard deployment uses Inkling 2 Mini for text conversations. Its AI model must be downloaded in [Settings › AI models](../settings/ai-models.md) first; an unavailable worker or incomplete download never switches models. A completed plain answer becomes an agent reply when the agent is permitted to reply. Empty output can still finish silently. Malformed tool output or multiple actions in a single step are never executed or shown raw; Kadan retries up to three times before having the agent respond that it struggled to complete the task.

**Sending…** means a message or note is awaiting save confirmation. **Delivered** means it was saved in the conversation; queued messages, saved notes, and cancelled or failed responses stay **Delivered** even when an earlier reply arrives. **Read** appears once the agent hands that message to a ready model or completes its response without error.

While your agent is getting ready, replying, or blocked on a setup issue, one status line above the message box explains what is happening:

- **"{name} is getting ready…"** while the AI model downloads or loads, or while the reply waits to start.
- **"{name} is replying…"** while the reply is actively running.
- When something needs fixing first, one plain sentence says what is missing, paired with one button to open the right Settings section:
  - **"{name} needs its chat AI model before it can reply."** with **Set up chat** (AI model not downloaded yet).
  - **"The chat AI model didn't finish downloading, so {name} can't reply yet."** with **Finish setup** (download stopped or failed).
  - **"{name} can't reply because its AI models aren't running."** with **Open AI models** (any other AI model problem).
  - **"{name} can't reach its memories and chats right now."** with **Open Advanced** (storage unreachable).

  While the chat model downloads, the notice above the message box shows a progress bar with how far it has got (such as "42% · 4.2 GB of 10 GB"). The chat does not show the service's own technical message; it stays available under **Settings › Advanced › Troubleshooting**. While the chat shows one of these, the sidebar's **Settings** line stays quiet so there is only one button to press.

As your agent writes a direct reply, Kadan may stream a live preview before the final message saves; this temporary preview clears if the agent takes another action instead of replying, or is replaced by the saved message once delivered. Status indicators refresh periodically and can take a few seconds to update. Downloads always start explicitly in Settings › AI models—a status line never starts or retries work on its own.

Saved history survives navigation and service recovery. **Show earlier messages** reveals older messages. [Search this chat](finding-chat-text.md) searches saved text, and [reading controls](reading-chat.md) let users keep their place as replies arrive. Only a limited recent portion is included automatically in each response; the agent can [search and read older delivered chat](conversation-history.md) when needed. Image generation can deliver a result later in the same chat.

Users can [download the saved chat as Markdown](downloading-chat.md), including older saved messages without revealing them first.

Each response has a limit of 24 commands and a bounded context for instructions, recent messages and action results. Reaching either limit stops further work and has the agent reply that it struggled to complete the task rather than continuing indefinitely. Saved history and messages already delivered remain. Sending a new message starts new work and does not guarantee completion of the earlier task. A saved message can also wait for [runner availability](runner-availability.md).

The agent reasons privately before each step; its reasoning is never shown or saved. Kadan limits private reasoning and reply generation separately so reasoning cannot continue indefinitely. Kadan leaves estimated space for both budgets when selecting recent history and checking saved work. Instructions and tool definitions still have to fit; insufficient space prevents inference and causes the agent to reply that it struggled to complete the task. These budgets do not guarantee a fixed response time or that every command within the command-size limit will fit. If Hikari reaches the generation or context limit before completing an agent response, Kadan does not execute a command from the incomplete response, retries up to three times for output-limit errors, and otherwise has the agent respond that it struggled to complete the task. Actions completed earlier in the run remain completed.

After a send error, **Try again** on the problem message checks what was saved. A message that didn't save shows "This message didn't send." above the message box: **Try again** sends the original message and attachment list again, **Edit** puts them back in the draft, and the close button discards it, with "Message discarded." and **Undo** to bring it back. Resolve or discard it before sending another message. Closing the tab does not cancel saved work; use [Stopping chat work](stopping-chat-work.md).

Trashing or restoring conversations can change which chat opens after refreshing Kadan. Unsent submissions remain with their original conversation in the current browser tab and reappear if that conversation is reopened. The agent's ordinary draft remains available across this change.

An unsent message with no recorded chat shows the same banner. Because its chat was never saved, **Try again** sends its text in the current chat as a new message, and **Edit** copies it into the draft without sending anything, keeping any text already there. Check saved history before trying again to avoid a duplicate.

See [Chats](regular-chat.md) for separate topic-focused threads without your agent's personality, and [Conversation architecture](../../architecture/kadan/agent-conversations.md) for ownership, context and recovery.
