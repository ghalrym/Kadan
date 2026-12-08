# Space

**Space** is Kadan's library for everything you and your agent create and save—modeled on ChatGPT's Space. It holds pages, slide decks, images, and other files organized into folders. **Kadan** provides the library interface; **Tsuchi** stores the items. Chats, memories, and personalities are not stored in Space.

## What appears in Space

- **Pages:** Editable Markdown documents. A page can also hold subpages beneath it.
- **Slides:** Slide decks created by your agent or Tsuchi.
- **Images and Files:** Anything uploaded in chat or directly to Space.
- **Folders:** Group any of the above, including nested folders.

Replies saved with **Save to Space** in chat appear here as pages, alongside pages your agent creates during chat.

## Browsing

- **Your items** shows the top level of Space. Opening a folder displays its contents with a path back to the top.
- **Show** filters across all folders by **Pages**, **Slides**, **Images**, or **Files**, and the search box matches item names across all folders. Whenever a filter or search is active, the heading reflects it ("All pages", "Search results") and each item shows which folder it belongs to.
- **Your items**, **Pinned** and **Trash** sit as tabs above the list on a computer screen. **Pinned** gathers pinned items. Items show when they were last edited, such as "Edited today, 3:41 PM".
- **Layout** switches between **List** and **Grid** view (remembered in this browser).

Space updates automatically—checking for changes every few seconds while open and whenever you return to the window—so pages your agent creates appear without reopening Space. If a refresh check fails, the current list stays visible and Kadan tries again on the next check. If Space fails to load on first open, Kadan shows the problem with **Try again** instead of an empty Space.

## Creating and editing items

Choose **New** to create a **New page**, create a **New folder**, or **Upload files** into the current folder (no built-in per-file size limit; bounded only by available storage space, unless an operator sets a lower limit). Each item's **"…"** menu offers **Open**, **Rename**, **Pin** / **Unpin**, **Move to…** (another folder or back to Your items), **Download** (for files and images), and **Move to Trash**. A folder cannot be moved into itself or any of its own subfolders.

- **Pages:** Open formatted for reading; choose **Edit** to change the title or text. Toolbar buttons offer **Bold**, **Heading**, **List**, and **Link**, while saving as plain Markdown text. Leaving with unsaved edits asks first. If the page changed elsewhere after you opened it, saving reports the conflict rather than overwriting those changes, keeping your unsaved text in the editor so you can copy it before reopening.
- **Slides:** Open in a viewer showing "Slide 3 of 10" with previous and next controls.
- **Images and files:** Images open in a preview; other files display plain-language details (such as "PDF document") with **Download**.

## Trash

Choosing **Move to Trash** acts right away and shows "Moved to Trash." with **Undo**, which restores the item (and everything inside a folder) to its previous spot. Trashing a folder moves everything inside it to Trash too.

Items in **Trash** each have a **Restore** button:

- A page inside a trashed folder or parent page can only be restored after its parent is restored.
- A file whose folder is still in Trash restores to **Your items**.
- A file attached to a chat or page cannot be trashed while still in use; if its folder is trashed, the file moves to **Your items** instead.

Trash is never emptied automatically, and Kadan has no permanent delete for Space items.

## Limits

Space belongs to one agent and has no sharing. Kadan does not continuously sync items across devices, edit slide decks, preview arbitrary file formats, or read text inside uploaded PDFs or audio recordings. Opening an item in Space does not automatically attach it to your next chat message—your agent uses its tools to find and read Space items when mentioned. Agents can also [find stored files and share download links](file-delivery.md).

See [Space design](../../architecture/kadan/space.md).
