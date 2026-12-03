# Stopping chat work

Sending a chat message saves it and queues your agent's reply. Closing the browser or switching pages never cancels saved work—reopening the chat shows its saved messages and current progress.

## Stopping a reply

While your agent is working, click **Stop** beside **Send** to cancel queued and running reply work for that chat:

- The button shows "Stopping…" while canceling, and the status line updates to "Reply stopped." once done.
- Messages already delivered stay in the chat; stopping cancels remaining work rather than undoing what already happened.
- **Stop** in chat does not stop tasks your agent already handed to [T3 Code](plugins.md). Ask your agent to stop that task, or stop it directly in T3 Code.
- Once cancellation is recorded, the canceled run will not post another message or run another saved command. Because stopping GPU inference can wait until the runner's next check, Kadan does not imply that hardware work stops instantaneously.

## Stopping background plugin work

Built-in background generation plugins (such as **Images**) have their own stop button on the status line (for example **Stop picture**):

- Stopping a chat reply does not cancel a picture already in progress—that picture may finish later and wake your agent to post it in chat. To cancel both, stop the reply and the picture separately.
- While canceling, the status line reads "Stopping your picture…", then "Picture stopped." when finished. If picture generation fails, it shows "Couldn't make your picture." so failures stay clearly distinct from stops.

After a service restart, Kadan recovers durable work without duplicating delivered messages and never restarts a canceled reply. You can send a new message in the same chat anytime after stopping.

See [chat behavior and persistence design](../../architecture/kadan/agent-conversations.md) for the supporting service contract.
