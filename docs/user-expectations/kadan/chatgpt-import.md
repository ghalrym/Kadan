# Import from ChatGPT

**Import from ChatGPT** brings your ChatGPT data export `.zip` directly into Kadan so you can keep your conversations, pages, slide decks, files, and sites inside one desktop app without starting from scratch. **Kadan** handles the import flow, background progress, speaker identification, persona evolution, and memory learning; **Tsuchi** stores all imported items, job progress, and deduplication records; **Hikari** (or the chat source you chose in **Settings › AI models**) powers speaker identification, folder naming, personality updates, and memory learning.

## Starting an import

Open **Settings › Your agent**, scroll to **Memories and data**, and choose **Import from ChatGPT**.

1. **Choose your export archive:** Drag and drop your ChatGPT data export `.zip` file into the dialog or choose **Choose zip file**. Kadan checks that the file is a valid `.zip` archive right away—including multi-gigabyte exports—without a built-in file size cap.
2. **Upload and inspect:** Kadan uploads your `.zip` file (showing upload progress) and inspects what is inside. Categories found in the export show a short count or status badge (for example, how many pages, files, chats, or sites were found) and are pre-selected automatically; categories absent from the archive show "Not in this export".
3. **Choose what to import:** Select any combination of the five categories:
   - **Dot Chat:** Your main companion chat history, interleaved chronologically into your agent's main conversation, along with rebuilt memories and progressive personality updates.
   - **Regular Chat:** Individual ChatGPT conversations imported into [Chats](regular-chat.md) as separate, searchable threads.
   - **Space:** Your ChatGPT spaces, pages, subpages, and slide decks brought directly into Kadan [Space](space.md)—preserving page hierarchies and rewriting links between imported pages without wrapping everything in an artificial "Imported from ChatGPT" folder.
   - **Images & library files:** Saved files and generated images from your library placed in Kadan [Space](space.md). Top-level library files go directly into Space, while unnamed grouped directories are automatically given clean, plain-language folder names (such as *Design Assets* or *Project Notes*) based on their contents.
   - **Sites:** Saved ChatGPT Sites and app bundles imported directly into Kadan [Sites](sites.md).
4. **Choose your Dot room (when needed):** If your export includes more than one group chat room and **Dot Chat** is selected, Kadan asks **Which room is your Dot chat?** showing each room's title, message count, and a short message preview. Choose your Dot chat room; all other multi-person group chats are skipped automatically. When only one room exists, Kadan selects it for you.
5. **Start the import:** Choose **Start import** to begin.

If you change your mind before starting, removing the selected file or closing the dialog discards the temporary uploaded archive immediately.

## Monthly re-imports and merging

You can safely import newer ChatGPT exports over time—for example, once a month—into the same agent:

- **No duplicates:** Kadan remembers what was already imported from earlier exports and skips unchanged items automatically, reporting how many items were **Newly imported** versus **Already imported**.
- **Folder reuse:** Previously named library folders are reused on later imports so new files from the same group land in the same Space folder.
- **Chronological Dot Chat merge:** When a newer export contains additional Dot Chat messages, Kadan interleaves only the new messages into your agent's main conversation in timestamp order and replays only those new messages for memory and personality learning—leaving your existing Kadan messages untouched.
- **Regular Chat updates:** New conversations are added to [Chats](regular-chat.md), and any new messages appended to an already-imported conversation are added to that existing thread without duplicating earlier messages.

## Personality evolution and natural gap-filling

When importing **Dot Chat**, Kadan replays newly imported messages in chronological order so your agent's personality grows organically from your shared history:

- Your agent's saved [Personality](personas.md) updates progressively as key details, tone, and preferences appear across your past conversations (and if your agent still has its default name and a name appears in your history, Kadan updates it automatically).
- After replay finishes, if core details about your agent or how you like to work together were never mentioned in the imported chat, Kadan notes only the remaining open details so your agent can pick them up naturally during normal conversation—never by putting you through a rigid form, checklist, or survey.

## Full-corpus memory learning

Importing teaches your agent across everything you bring over, not just one chat:

- **Dot Chat** learns facts, preferences, projects, dated highlights, and personality updates into your agent's [Agent memory](memories.md).
- **Regular Chat** learns helpful facts, preferences, and dated highlights into shared memory without ever changing your agent's personality or mixing messages into your agent's main continuous chat.
- **Space** learns useful context from imported pages and slide decks.
- **Sites** records a concise memory summary of each imported site so your agent knows what sites you have.
- When new memories were learned, Kadan runs a consolidation pass at the end to tidy duplicates and organize highlights.

## Background progress, live chat priority, and handoffs

- **Runs to completion in the background:** Once started, the import runs straight through to completion even if you close the import dialog. While it is running, **Settings › Your agent** shows a live status badge and changes the button to **View progress** so you can reopen the live breakdown of categories and memory learning at any time.
- **Live chats always come first:** You can keep talking with your agent in main chat or [Chats](regular-chat.md) while an import is running. Kadan automatically pauses import work whenever a live reply or image generation needs the AI model, then resumes automatically from its latest saved checkpoint once your chat finishes.
- **Automatic restart recovery:** Progress is saved continuously at durable checkpoints. If the computer restarts or Kadan closes mid-import, the import resumes automatically from its last checkpoint when Kadan starts again rather than starting over.
- **Automatic temporary file cleanup:** Once an import finishes or stops with a failure, Kadan automatically deletes the temporary uploaded `.zip` archive so large exports do not linger on disk.
- **Jump straight into your imported items:** When the import finishes, Kadan shows totals (**Newly imported**, **Already imported**, **Memories learned**, and any **Couldn't import** count), a per-category breakdown, any warnings or missing-file details, and direct handoff buttons—**Open Chats**, **Open Space**, and **Open Sites**—for the categories you imported.

## Waiting, failures, and limits

- **One active import per agent:** Wait for an in-progress import on an agent to finish before starting another import for that same agent.
- **AI model readiness:** Speaker identification, folder naming, personality updates, and memory learning wait until your configured AI model is ready. Kadan never starts or retries model downloads on its own; check **Settings › AI models** if an import stays queued waiting for a model.
- **Files missing from ChatGPT's export:** ChatGPT data exports sometimes omit individual attachments or images referenced by pages or chats. Kadan preserves the surrounding text cleanly, notes what was missing under **Show missing file names** in the completion summary, and continues importing everything else.
- **Site safety and size limits:** Imported sites follow the same sandbox, safety, and size rules as native [Sites](sites.md) (up to 10 MB per file, 50 MB total, and 500 files per site); unsafe links or paths inside a site bundle are rejected cleanly while other categories still succeed.
- **Recovering from a failed import:** If an import stops before finishing (for example, because an archive was corrupted or went missing), any items already imported remain safely saved. Uploading the export again skips already-saved items and imports only what remains.
- **Deleting an agent and backups:** Permanently deleting an agent in [Settings › Your agent](../settings/your-agent.md) also removes its import history and deduplication records. Full Tsuchi store backups preserve import history and deduplication records alongside all imported content (see [Backup](../tsuchi/backup.md)).

See [Chats](regular-chat.md), [Space](space.md), and [Sites](sites.md) for using imported content, and [ChatGPT Import architecture](../../architecture/kadan/chatgpt-import.md) and [Tsuchi ChatGPT Import storage](../../architecture/tsuchi/chatgpt-import.md) for the technical design.
