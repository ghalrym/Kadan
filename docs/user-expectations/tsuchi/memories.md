# Memories

Tsuchi stores the agent's Markdown memories, their category and history metadata, and recent dated timeline highlights. Users search, filter by category, read, correct, mark as always remembered, restore replaced facts, and forget memories from [Settings › Your agent → Memories](../settings/your-agent.md). Each memory can have a title, category, tags, source links, attachments and a parent Space. Linked content must belong to the same agent.

Edits remain drafts until saved; reloading can lose them. A confirmed save persists through service restarts; a failed save must show an error rather than claim success. Conflicting edits must not silently replace a newer version.

When an agent updates or retires an outdated fact, Tsuchi keeps the earlier version in Past history rather than erasing it, while excluding replaced memories from active recall. Search combines stored words (including word forms, related topics, and search cues) with local similarity matching; it does not extract text from attached files. A loading or search error must remain distinguishable from having no matching memories.

Saving a memory does not run inference or guarantee that an agent will recall it. See [Agent memory](../kadan/memories.md) for how the agent manages and automatically recalls memories.

Saved memories support [revisions](revisions.md), [trash](trash.md) and [restore](restore.md).
