# Your agent

**Settings › Your agent** brings everything about your AI agent into one place. You can also reach it from the agent card in chat (**Agent settings**), or jump straight to Memories with **See memories**. When more than one computer runs a Kadan agent, a computer switcher at the top lets you choose which computer's agent to manage; each agent's name, pet, personality, memories, chat history, Trash, and backup stay on its own computer. See [Network Kadan agents](../kadan/network-agents.md).

From top to bottom, the page includes:

- **Name:** Your agent's waving pet beside a **Name** field; **Save** appears once you change the name. See [Renaming agents](../kadan/renaming-agents.md).
- **Personality:** Described as "How {name} acts and talks." It shows as formatted text; **Edit** opens a text box with **Save** and **Cancel** (or **Undo changes** once you have unsaved edits). While a new agent is still filling in its personality during its first chats, the section says "{name} is still getting to know you." instead of showing its unfinished instructions, with **Write it yourself** to edit them anyway. See [Personality](../kadan/personas.md).
- **Pet:** Choose, preview, draw, fix, or import your agent's animated pet directly inside Settings without opening a separate window. See [Pets](../kadan/pets.md).
- **Memories and data:** **Memories**, **Chat history**, and **Trash** each open inside this section with a **Your agent** button to return. **Backup** includes **Download backup** to save a copy of your agent's data, and **Import from ChatGPT** opens the ChatGPT `.zip` import flow (or **View progress** with a live status pill while an import is running).
- **Delete {name}:** Permanently deletes the agent and everything it has saved.

If Kadan can't reach its storage, the name and delete controls are disabled until storage returns.

These same five areas (**Memories**, **Personality**, **Chat history**, **Trash**, and **Backup**) also have a dedicated browser page displaying your agent's name and pet at the top. Both places work the same way.

## Personality

Every save keeps the previous version. Expand **Earlier versions** (collapsed by default) to browse them: **View** previews an earlier version, and **Restore** makes it current without erasing history.

If someone edited the personality from another device while you were writing, saving stops rather than silently overwriting it. Kadan refreshes the latest saved version in the background while keeping your draft, and choosing **Try again** saves your changes over it. See [Personality](../kadan/personas.md).

## Memories

Lists what your agent chose to remember, newest first, with a search box. Open any memory to edit its title or text and choose **Save**; changes take effect on the agent's next reply.

Choose **Move to Trash** (which asks first) to remove a memory; you can restore it later from Trash. If a memory was edited elsewhere after you opened it, saving stops, Kadan refreshes the latest saved version while keeping your draft, and **Try again** saves your edits over it. See [Agent memory](../kadan/memories.md).

## Chat history

Shows your conversation with the agent, oldest to newest, with a button to load earlier messages in long histories. Deleting a message asks for confirmation first and cannot be undone.

If deleting fails (for example, because the conversation changed after you opened it), **Try again** reloads the chat so you can retry. To keep talking with your agent, return to the main chat.

## Trash

Lists removed memories, personality versions, pages, slides, chats, folders, and files, newest first, each with a **Restore** button. Trashed items keep their contents and files but are hidden from your agent.

Restoring an item can fail if something it depends on (such as its parent folder) is also in Trash; open **Details** on the problem message to see what to restore first. Trash cannot be permanently emptied from here. See [Trash](../tsuchi/trash.md) and [Restore](../tsuchi/restore.md).

## Backup

Choose **Download backup** to save a copy of everything your agent has stored. Downloading a backup does not change anything in Kadan. See [Export](../tsuchi/export.md).

## Import from ChatGPT

Choose **Import from ChatGPT** to upload a ChatGPT data export `.zip`, choose which categories to bring in (**Dot Chat**, **Regular Chat**, **Space**, **Images & library files**, and **Sites**), and follow live progress in the background. While an import is running, this row displays a live status badge and **View progress** so you can check on it anytime. See [Import from ChatGPT](../kadan/chatgpt-import.md).

## Deleting the agent

Choosing **Delete** asks you to type the agent's name (capitalization does not matter) before permanently deleting the agent along with all of its memories, chat history, [Chats](../kadan/regular-chat.md), personality, Space items, sites, and pets. This cannot be undone. Afterward, Kadan starts fresh with a new agent.
