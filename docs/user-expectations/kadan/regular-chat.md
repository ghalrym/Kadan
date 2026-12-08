# Chats

**Chats** gives you separate, topic-focused conversations with a direct, helpful AI assistant right inside Kadan—next to **Tasks** in the sidebar—without cluttering your agent's main continuous chat. **Kadan** provides the Chats interface, reply flow, and shared memory learning; **Tsuchi** stores each chat thread and its messages; **Hikari** (or the chat source you chose in **Settings › AI models**) generates replies and titles.

## Direct answers without your agent's personality

Unlike your agent's main chat under **Agents**, conversations in **Chats** are neutral and informational:

- Replies come from a clear, plain-spoken assistant without your agent's character voice, personality, or animated pet stage.
- Nothing in **Chats** changes your agent's personality, and **Chats** never mixes messages into your agent's main continuous chat history.
- Use **Agents** when you want an ongoing companion conversation with your agent's personality and tools; use **Chats** when you want quick answers, drafting, brainstorming, or separate threads organized by topic.

## Shared memory with your agent

Even though **Chats** does not use your agent's personality, it stays connected to what your agent knows about you:

- **Helpful context:** Replies in **Chats** can draw naturally on relevant background facts, preferences, and ongoing projects your agent already remembers, so you do not have to repeat basic context in every new thread.
- **Learning from Chats:** After a brief pause following a completed exchange, Kadan lets your agent learn useful facts, preferences, and notable updates from your Chats into its saved memories—without altering your agent's personality.
- **Reviewing and managing memories:** Anything learned from **Chats** appears alongside your agent's other memories in [Settings › Your agent › Memories](../settings/your-agent.md), where you can search, edit, pin, or move items to Trash. As with [Agent memory](memories.md), Kadan does not promise that every chat message is saved to memory or that every saved memory is recalled in every reply.

## Starting, finding, and organizing chats

Open **Chats** from the **Agents | Chats | Tasks | Routines** switcher in the sidebar:

- **Starting a new chat:** Choose **+** (**New chat**) beside the sidebar search box or in the chat header. A blank chat offers example starter prompts—choosing one fills the message box without sending it. Sending your first message creates and saves the chat.
- **Automatic titles:** After the first reply finishes, Kadan automatically gives a new chat a short, descriptive title based on your topic. If you already renamed the chat yourself, Kadan keeps your title.
- **Browsing and sorting:** Chats are listed newest-first by recent activity. Longer lists show a **Show more chats** button to load older threads. Chats brought in from another tool (such as ChatGPT) display a small source label in the list and chat header.
- **Searching across chats:** Type in **Search chats** in the sidebar to find threads matching your words in either chat titles or saved message text.
- **Renaming a chat:** Open a chat's **…** menu in the sidebar and choose **Rename**, or use the pencil button or **…** menu in the chat header. Saving updates the title immediately.
- **Deleting a chat:** Open a chat's **…** menu in the sidebar or header and choose **Delete**. Kadan asks for confirmation before permanently removing the chat and all of its messages. Deleted chats do not go to Trash and cannot be undone.

## Messaging, attachments, and reading

- **Files and images:** You can attach files and images to a message using the paperclip button (see [Chat attachments](chat-attachments.md)). Attached images display inline in the conversation; other files appear as download links. Wait for uploads to finish before sending.
- **Voice input:** You can dictate into the message box with the microphone button when chat is ready (see [Voice input](voice-input.md)).
- **Live replies and stopping:** Replies appear live as they are written. While a reply is waiting or writing, use the stop button to cancel it. Stopping halts the reply without saving an unfinished answer and leaves earlier saved messages intact.
- **One reply at a time per thread:** Wait for an active reply in a chat to finish or stop it before sending another message in that same thread. You can still switch to other chats while a reply is running.
- **Reading long threads:** Pauses longer than 30 minutes show a time divider between messages. Use **Show earlier messages** at the top to load older messages in long threads, and **Jump to latest** when scrolled up.

## Waiting, failures, and recovery

- **Model and storage readiness:** If an AI model is not downloaded yet, is still downloading, is not running, or if storage is unreachable, a plain status line above the message box explains what is missing and links to the right Settings section. Kadan never starts or retries model downloads on its own.
- **Send and connection recovery:** If sending fails before your message is saved, Kadan restores your text and attached files to the message box so you do not lose your draft. If your connection drops while a reply is streaming, Kadan reconnects or refreshes the thread so completed replies appear once saved.
- **Loading errors:** If the **Chats** list or an opened thread fails to load, Kadan shows the problem with **Try again** instead of displaying an empty list. If a rename conflicts with a newer change (for example, from another device), Kadan reports the conflict rather than silently overwriting it.
- **Context limits:** All earlier messages remain saved in history, while each new reply uses the most recent part of that thread that fits within the AI model's context limit. If a single message is too large to fit, Kadan reports an error so you can shorten it and try again.

## Deleting an agent and backups

- **Deleting an agent:** Permanently deleting an agent in [Settings › Your agent](../settings/your-agent.md) also permanently deletes all of that agent's Chats and messages.
- **Backup and export:** **Download backup** in **Settings › Your agent → Backup** includes every chat thread and all of its messages (see [Export](../tsuchi/export.md)). Full Tsuchi store backups preserve and restore all Chats and messages together (see [Backup](../tsuchi/backup.md)).

See [Regular Chat architecture](../../architecture/kadan/regular-chat.md) for the technical design.
