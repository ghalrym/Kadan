# Agent memory

Kadan agents manage their own durable memories; Tsuchi stores the records. The agent decides what to retain and keeps that saved context useful for its work with the user. Memories are separate from saved documents, which are work products users and agents work on.

During text chat, an agent can list, search, read, create and update its own memories, or move an outdated memory to recoverable Trash. In addition, Kadan automatically keeps each agent's most important memories (about you, standing preferences, rules, and active projects) and a short dated timeline of recent highlights loaded into each conversation and voice call, recalls relevant saved memories when a message or recent topic relates to them, and checks completed chat turns in the background after a brief pause in conversation to save new facts, update changing plans, or retire finished tasks without slowing down active replies (cancelling background work immediately if a new message arrives). During longer idle periods, Kadan also tidies duplicate memories and condenses older timeline highlights automatically. Voice calls have no memory tools, but they start with the agent's always-remembered profile and recent highlights.

Chat does not show or edit memories. Users can browse memories by category, search, edit, choose which memories are always remembered, review replaced facts and recent timeline highlights under **Past history**, restore a replaced memory as current, or move memories to Trash in [Settings › Your agent › Memories](../settings/your-agent.md); an edit takes effect on the agent's next reply.

When **Settings › AI models › Chat & thinking source** is set to **Local AI**, chats, saved memories, and preferences stay on the user's computer. When set to **Subscription**, Kadan clearly warns the user that chats, saved memories, and preferences are sent to the selected external provider to generate replies and update memories (while quick background memory checks stay local).

A loading or search failure must remain distinguishable from no memories. Failed saves must be reported, and conflicting edits require another read rather than silently replacing newer content. An interrupted write may already have happened: the agent must inspect the saved record before retrying. Asking an agent to remember something, or waiting for a reply, is not confirmation that it saved a memory.

Agent-managed memory does not promise that every conversation is retained or that every saved memory is recalled. [Forgetting](forgetting-memories.md) removes a memory from active reads while preserving revisions and recovery. It does not erase chat history or already prepared response context. [Stopping chat work](stopping-chat-work.md) cannot undo a write already in progress.

See [Tsuchi memories](../tsuchi/memories.md) for editing, revisions and recovery, and [Memory tools](../../architecture/kadan/memories.md) for the storage boundary.
