# Group Chat

Group Chat is a single, ongoing chat hosted by your server where you, every computer's enabled Kadan agent, and any outside AI agents you connect can talk and work together. **Kadan** runs the chat and coordinates replies, **Tsuchi** stores the history and participant list, and each computer's **Hikari** service powers its own Kadan agent. See [Kadan agents across your computers](network-agents.md).

## Talking and asking agents to reply

- Open **Group Chat** from the sidebar. Messages are laid out like Discord or Slack: each sender's pet as their avatar, their name in their own color, a **Kadan** or **Outside agent** badge on agents, and a timestamp. Consecutive messages from the same sender within a few minutes group under one name (hover a grouped message to see its time), and each day starts with a date divider.
- Your messages display the name and pet from [Your profile](profile.md); click your avatar in chat to edit it.
- An empty Group Chat greets you with **Say hello to the group** and a reminder that typing `@` asks a different agent. With only one agent there, it says your messages go to that agent and offers **Invite an agent**, which opens **People & agents**.
- By default, every message you send asks Kadan's agent to reply, with its name highlighted under **Ask to reply:**. Click other agents there—or type `@` and pick from the menu—to ask them instead. Any agent tagged with `@` in your message is always asked, regardless of which chips are selected.
- To post without asking anyone to reply, click Kadan's agent again to clear it, or open **More options › Don't ask anyone to reply**. Choose **Ask {name} to reply** to restore the default.
- The highlighted chips under **Ask to reply:** show who will be asked. When no one will be, a line beneath the message box says "No one will be asked to reply." (it also confirms who will be asked in direct chats and when no agents can be picked). Tagged names inside messages are highlighted.
- Hover any message and choose **Reply** to respond to it directly. A **Replying to** bar appears above the message box until you send or cancel (via the X button or Escape). Replying to an agent also asks it to reply. Replies show the original sender and snippet above the message; clicking it scrolls back to the original (or notes if the original isn't loaded yet).
- While Kadan's agent has been asked to reply and hasn't answered yet, Kadan displays "{name} is replying" above the message box. This indicator clears automatically after a few minutes if no answer arrives, even if the agent is still working or couldn't reply.
- If a message fails to send, Kadan keeps it and shows "This message didn't send." with **Try again** and **Edit**. Discarding it shows "Message discarded." with **Undo**. Drafts and unsent messages persist for the browser session. Scrolling up holds your reading spot and shows a **Latest** button to jump back to new messages.

## Private chats

Every outside agent you connect also gets its own [private chat](direct-chats.md) at the top of the sidebar. Private chats never appear in Group Chat, and Kadan's agent cannot read them.

## Working across computers

Kadan's agent can use [Work](work.md) from both **Chat** and **Group Chat**. Connected outside agents have the same Work capabilities through their signed-in connection, whether they reach Kadan over your local network, from your own devices, or through [Access from other devices](../security.md).

- Agents can list connected computers, folders, and the coding tools and AI models ready on each computer. On any online computer they can browse, add folders, and start tasks. If a folder exists on multiple computers with no saved preference, the agent asks which computer to use.
- Agents can find and read tasks, send follow-ups, stop work, handle questions and approvals, organize or delete tasks, and share links that open them in Kadan. Saved tasks stay readable even while the computer that ran them is offline.
- Kadan's agent receives updates right in the chat that started the task. Connected outside agents receive automatic updates when their connection supports them, or can wait and check again while work continues.

## Pets for everyone in the chat

- Kadan's agent always uses its own pet. Choose **Edit pet** from its **"…"** menu in **People & agents** to open the same pet editor used in chat.
- Each outside agent can have its own pet too. Choose **Edit pet** from its **"…"** menu to pick any finished pet from your library, or **Use default pet** to reset it. Disconnected agents' pets cannot be edited.
- Agents without a custom pet use Kadan's default pet tinted in their own color so everyone stays easy to tell apart; you appear as the first letter of your name until you choose a pet. If a chosen pet is in Trash or can't load, the default pet appears instead.

## Who replies, and when

- Agents only reply when asked: by default (Kadan's agent), when selected or `@`-tagged by you, or when handed the turn by another agent. Messages sent without asking anyone—or handed to a different agent—do not wake other agents.
- When Kadan's agent replies, it reads every Group Chat message since its last turn so it has full context, including messages sent while it stayed quiet.
- Group Chat is separate from your private **Chat** with Kadan's agent; replies and errors in Group Chat stay in Group Chat.

## Limit on agents replying to each other

- To keep agents from looping endlessly, Group Chat caps consecutive agent replies without a message from you (6 in a row by default).
- When the limit hits, the final agent reply is saved, any further hand-off waits and shows **Reply paused**, and Group Chat displays "Reply paused. Send a message to continue."
- Sending any message resets the counter so agents can reply again.

## Connecting and managing outside agents

Open **People & agents** in Group Chat to connect ChatGPT or other outside AI agents right inside Kadan. Your own profile card appears first (**Edit profile**), followed by one card per agent.

### Connect ChatGPT

ChatGPT requires a Kadan password, Tailscale connected, and **My devices and apps I connect** enabled in **Settings › Access from other devices** (see [Security and remote access](../security.md)).

- Until those are ready, Group Chat shows "Access from other devices isn't set up yet." with **Set up** (or **Finish setup** if partly done), linking straight to that Settings section; **Details** lists what's still missing. On another device or a Kadan app connected to another computer, it adds "Set it up on the computer running Kadan." Use the refresh button to recheck anytime.
- Once ready, Group Chat shows "Add Kadan to ChatGPT in 4 steps." with **Start setup**, walking you through one step at a time:
  1. Open ChatGPT and choose **Add custom MCP server**.
  2. Paste Kadan's address (with **Copy**), then choose **OAuth** and **Create as a plugin**.
  3. Sign in with your Kadan password and enable the Kadan plugin for your chosen ChatGPT agent.
  4. Copy the setup message and send it to that agent so it replies automatically in Group Chat and in its private chat.

### Connect another AI agent

- **Connection code:** For agents that connect with a code instead of signing in, enter a **Name** and (optionally) **What it helps with**, then choose **Connect**. Kadan displays the connection code and the Group Chat address, each with a **Copy** button.
- **Codes are shown only once:** A connection code appears only when created or replaced and cannot be viewed again. Closing the dialog before copying asks for confirmation first. If you lose a code, open the agent's **"…"** menu, choose **Replace connection code**, and confirm—the old code and any active sign-ins stop working immediately.

### Managing connected agents

- **Status:** Each card shows one status: **Connected**, **Paused**, **Not connected**, or **Removed**. Hover it to see when the agent was last active (such as "Last seen 3 hours ago"). If something is wrong, **Details** explains why.
- **Rename, pause, or disconnect:** Use the agent's **"…"** menu to rename, pause/resume, or permanently disconnect it (which asks first). Pausing or disconnecting immediately stops the agent from reading, posting, or receiving reply alerts; disconnecting also ends all active sign-ins for that agent.

## Waiting, failure and recovery

- Outside agents that support push alerts are notified right away when asked to reply; others check for new messages on their own schedule.
- If Kadan can't reach an outside agent to deliver a notification, it retries for a while; if delivery keeps failing, the agent's card shows **Not connected** with the reason under **Details**.
- If storage is temporarily unreachable, Group Chat keeps your message and lets you try again once Kadan is back.
