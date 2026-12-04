# Chat attachments

Kadan lets users attach files to a message or saved note. Choose **Attach files** beside the message box, or paste a screenshot, copied picture or copied file into the message box, then wait for each file to show "Attached", then send the message. A message can include up to ten files totaling 100 MB; going over either limit says "Attach up to 10 files per message." or "Attach up to 100 MB per message." Sizes show in MB. Tsuchi stores the files, and an operator's storage limit may be lower.

Uploading and sending are separate. Uploading saves a file into the agent's [Space](space.md); sending associates it with the message. Removing an attachment from the draft does not delete its stored file. Notes can contain attachments even when inference is unavailable. A nonblank text message is still required.

Each attachment shows "Uploading…", "Checking…" (checking an earlier upload), "Attached", or "Couldn't upload." with **Try again**. An uncertain upload is checked before it is tried again. Sending waits until every file is attached: "Wait for your files to upload or remove them before sending." After a reload, Kadan can recover a confirmed upload by its saved identity. If the file was not saved and the browser no longer has it, the attachment says "Choose the same file again." Users choose that same file again or remove the attachment; a different file is refused.

Attachment drafts belong to the conversation where they were selected. A failed send retains its original attachment list alongside its message, persona and reply-or-note choice. Retrying sends that same list even if a newer draft has other attachments. Switching agents or conversations must not attach late upload results to the new conversation.

Kadan gives the agent file references separately from the message text. The agent can also look up attachments on earlier messages and share their download links. It cannot open or process file contents itself. A saved attachment is not automatically inserted into the model's text context. Files already in Tsuchi Trash or belonging to another agent cannot be attached; a failed submission must keep its recovery state.

Users can download attachments from chat or find them in Space. Trashing a file can make an earlier attachment unavailable. See [File delivery](file-delivery.md) for files produced by agents and [Saving chat notes](saving-chat-notes.md) for notes without a reply.
