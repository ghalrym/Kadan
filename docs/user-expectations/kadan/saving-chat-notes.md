# Saving chat notes

Kadan lets users save text and [attachments](chat-attachments.md) in an agent's chat without asking for a reply. Saving requires Kadan and Tsuchi to be available, but does not require Hikari or a downloaded model.

Choose **Save as note** in the message box's **More options** menu. When the agent can't reply yet, the message box says "Leave a note for {name} to read later", its send button becomes **Save note**, and Enter saves a note. Making the AI model ready later does not answer old notes; send a new message when a reply is wanted.

A confirmed note stays in the conversation and appears as an ordinary message. It can influence later replies within the agent's limited recent context, but it does not create a saved [Memory](memories.md) or guarantee future recall.

Saving a note does not stop work already in progress. See [Stopping chat work](stopping-chat-work.md).

Text shown while sending is not confirmation that it was saved. After an error, **Try again** on the problem message checks the chat again. A note that didn't save shows "This message didn't send.": **Try again** keeps the original text, attachment list and note mode, and **Edit** puts them back in the draft. Notes cannot be saved while storage is unavailable.

The storage and retry contract is described in [Chat notes](../../architecture/kadan/chat-notes.md).
