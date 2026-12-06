# Work: tasks and coding tools

**Work** brings together coding tasks from every computer connected to Kadan. You can find, read, organize, and delete tasks from any connected desktop app or signed-in browser on your local network or private Tailscale network.

Each task runs inside a folder on the computer you choose, using a coding tool such as Codex or Claude Code. Tsuchi stores your saved folders, task histories, and pending questions on the computer running Kadan, so you can still read and organize tasks even when the computer doing the work is offline.

## Task list

Choose **Tasks** with the sidebar's **Tasks | Routines** toggle. **Tasks** is selected by default, and the list shows on every screen. Use **Search tasks** right below it to filter the list by task title, folder, coding tool, or computer name; searching automatically expands any section with matches.

Tasks are grouped into four areas:

1. **Needs you:** Tasks that need your input or recently finished, newest first, under a **Needs you** heading. Each row shows the task title, then a colored status icon (alert for **Needs input**, eye for **Ready for review**, cross for **Failed**) and its folder. Hovering the icon names the status (such as **Needs input**, **Ready for review** when the coding tool has finished its run and the task is still open, or **Failed**). Tasks paused on a question or approval are marked **Needs input**.
2. **In progress:** Tasks currently running. This section only appears while at least one task is active.
3. **Later:** Tasks you set aside for later, ordered by whichever comes back soonest (for example, "Back in 2 hours"). When that time arrives, Kadan moves the task back to the top of the list—even if your browser is closed. Choose **Bring back now** to return a task early. This section only appears when it has tasks.
4. **Done:** Completed or older tasks tucked out of the way. This section always appears with its count, starts collapsed, and loads older items with **Show more tasks**. Choose **Reopen** to move a task back to the top.

**In progress**, **Later** and **Done** stay pinned to the bottom of the list, under **Needs you**. Each collapsible section shows a count and remembers whether you left it open in that browser. Every task row has a **"…"** menu with **Mark done**, **Reopen**, or **Bring back now** so you can organize tasks without opening them; the button stays visible on the selected row and on touch screens.

When two or more computers are connected, task rows also display the computer's name and flag tasks whose computer is offline.

## Starting a task

Choose **New task** (the **+** button beside **Search tasks**) to start right away—no title or setup form needed. The page asks "What would you like done?" with **Do it now** selected (choose **Schedule it** to turn the request into a [routine](routines.md)).

Pick a folder below the message box (or choose **Choose a folder** if none is selected yet) and send your first message. Kadan names the task automatically from your message.

### Choosing a folder

The folder list below the message box groups saved folders by computer and shows which computers are online. Picking a folder also selects its computer.

- Use **Add folder** (or **Add folder on [computer]**) to save a new folder.
- In the desktop app, adding a folder on the current computer opens your system's normal folder picker.
- For another online computer—or in a browser—Kadan opens its own folder picker: click a folder to select it, use its arrow or double-click to open it, click a folder name in the path above to go back up, and choose **Use this folder**. It supports both Linux folders and Windows drives.
- Choose **Manage computers & folders** to open [Computers & folders](#computers--folders) in Settings.

### Choosing an AI model

The message box shows the AI model you're using, with its thinking level, next to **Send**. Click it to open the picker on the coding tool you're using, with your current model highlighted:

- **Left column:** Coding tools, with **Favorites** at the top. Tools that aren't ready are dimmed with a small amber dot; clicking one explains what it needs and offers **Open Coding tools**.
- **Middle list:** Searchable models reported by each coding tool on the chosen computer (search spans all tools). Star any model to add it to **Favorites** (remembered per browser). You can pick the first nine with **Ctrl+1**–**Ctrl+9** (the rows don't show these hints), or navigate with arrow keys and **Enter**.
- **Thinking level column:** Lists the levels supported by that model, starting on its default (**Kadan** defaults to **High**). Models without thinking levels say so.
- **Bottom link:** **Manage coding tools** opens Coding tools in Settings.

Your chosen AI model and thinking level save with the task and become the default for your next new task. You can't change them while a step is running. If you switch to a computer where the selected coding tool isn't installed or signed in, Kadan keeps it selected, states what's needed (such as "Codex on Work Laptop: Not installed."), offers **Open Coding tools**, and disables **Send** until you pick a ready tool or make that one available.

## Coding tools

**Settings › Coding tools** manages **Kadan**, **Codex**, **Claude Code**, **Antigravity**, and **Grok**.

- **Ask me before making changes:** This switch at the top sets the default for new tasks, including tasks your chat agent starts. When enabled, coding tools ask before editing files or running commands. It is off by default.
- **Helper nesting depth:** Controls how many levels deep helpers can start their own helpers on large tasks (defaults to **2 levels**, configurable up to 10).
- **Prefer Kadan helpers in external coding tools:** Off by default. External tools like **Claude Code**, **Codex**, **Antigravity**, and **Grok** always have access to Kadan's helper tools so they can delegate across any ready coding tool or local model when asked. Turning this toggle on asks external tools to prefer Kadan helpers over their own built-in subagents so every helper appears as a clickable task in Kadan (which may change how those external tools count token usage).
- **Clear status and next step:** Each coding tool shows one status and at most one action: **Ready**, **Sign in needed** (with **Sign in**), **Couldn't sign in** (with **Try again**), or **Not installed** (with a note to install it on this computer so Kadan can find it). Tools that aren't ready recheck automatically every few seconds and when you return to the window. When something fails, the tool's message appears under **Details**.
- **Kadan:** Ready on every online computer once its local AI model (**Inkling 2 Mini** or **Qwen 4 35B**) is downloaded on the computer running Kadan. Because Hikari runs the model there, other computers need no separate download or outside account. Until the download completes, Kadan shows **AI model needed** with **Open AI models** (or **Downloading AI model…** with **See progress** while it downloads), linking to [Settings › AI models](../settings/ai-models.md). Whenever Kadan or its AI models are stopped or unreachable, it shows **Not connected** and returns to **Ready** automatically once they are back.
- **Cross-harness clickable helpers:** Any coding tool (**Kadan**, **Codex**, **Claude Code**, **Antigravity**, or **Grok**) can delegate work to parallel helpers in the same project folder — inheriting the parent's tool, model, and permission setting by default, or mixing models and tools (for example, running local **Qwen 4 35B** and **Inkling 2 Mini** helpers in parallel). Each helper appears as a clickable card inside the parent task showing its title, role, tool/model, and live status; clicking any helper opens its full task history with breadcrumbs back to the parent. Helpers run asynchronously and automatically wake the parent once they finish; if a helper asks a question, Kadan wakes the parent first to answer automatically before escalating to you, while permission approvals still surface directly to you. Background helpers yield to your live Kadan chat so chatting stays responsive while work runs.
- **Other coding tools:** Must be installed on the computer doing the work. They can use a sign-in saved in Kadan or an existing sign-in already on that computer. **Sign in** opens the sign-in flow (**Open sign-in**) and shows any code to enter with a **Copy** button; key-based tools offer **Get a key** and a labelled field. **Sign out** asks for confirmation first, since tasks can't use that tool until you sign in again. Kadan keeps saved sign-in details private.

## Computers & folders

**Settings › Computers & folders** starts with where Kadan runs (**This computer** or **Another computer**), followed by every connected computer with its name, **Online** or **Offline** status, and a **This computer** badge where applicable.

- Expand the summary line on a computer (such as "2 coding tools ready") to see whether it runs Kadan or connects to it, its operating system, each coding tool's status, and full folder locations.
- Saved folders appear by name, with where each one lives on its computer shown underneath, plus a remove button and **Add folder** to add new ones. Folders that don't belong to a listed computer appear under **Other folders**.
- If the list fails to load on first open, Kadan shows the problem with **Try again** instead of an empty list. Once loaded, later refresh failures keep the existing list visible.

Each computer's **"…"** menu provides **Rename**, **Disconnect** (for connected computers), and **Remove** (for offline computers), each asking for confirmation first:

- **Disconnect** takes a connected computer offline right away while keeping its saved tasks. It stays offline until you sign in on it again. If the computer you're currently using was disconnected, Kadan says "This computer was disconnected." with **Sign in again**.
- **Remove** deletes an offline computer's saved folders and tasks from Kadan. Removing a single folder deletes only that folder's tasks from Kadan. Your actual files on disk are never deleted, though removing records from Kadan cannot be undone.

On a connected computer, **Keep this computer available when the window is closed** controls whether closing the window leaves Kadan running in the system tray so you can still start tasks on that computer from other devices.

## Working in a task

At the top of an open task, Kadan displays its title and folder (plus the computer name when multiple computers are connected) along with an active or attention status badge when the task is running, waiting, failed, or stopped. A task in Later shows when it returns (for example, "Later until 4:30 PM").

A request to run a command that deletes or discards work (such as `rm -rf`) is flagged with a short warning ("Deletes files"), and the command itself shows on a red-tinted background. **Allow once** stays the main button, and **Don't allow** is always a quiet button.

Open **Task options** (**…**) to choose **Move to Later…**, **Bring back now** (when in Later), **Mark done** or **Reopen**, and **Delete…**. **Move to Later…** offers **In 30 minutes**, **In 2 hours**, **Tomorrow morning**, and **Pick a time…** (which rejects times in the past).

At the bottom, the message box has the task's folder pill beside an icon button on the left—a lightning bolt for **Makes changes without asking** or a shield for **Asks before making changes** (its tooltip names the mode)—and the current AI model and **Send** on the right (with the computer name beneath it when multiple computers are connected). **More options** appears only when it has something to offer: **Send now** and **Send after this step** (while running) and **Attach pictures…** (for coding tools that support images).

- **Live progress:** Each turn shows your message, a progress line, the coding tool's steps, its reply, and any problem. Above the message box, status reads "Waiting to start…" before a run begins, and "Working…" while active when steps are folded away (with steps showing, the progress line says it instead). The progress line counts steps live ("Working… · 3 steps") and settles into the final state, with the run's total time once it is known ("Run finished · 3 steps · 12s", "Failed · 3 steps", "Stopped · 3 steps", or "Waiting for you · 3 steps"). "Run finished" describes that turn only. Under the last reply, when the turn edited files, a short summary shows how many files the turn changed and how many lines were added and removed (such as "2 files +14 −3") with **Review changes** to open every file edit in that turn. Use **Task options** (**…**) or the task row's **"…"** menu to move the whole task to **Done**.
  - Steps are listed under the progress line while the coding tool is working (or waiting for you / failed) so you can follow along live, and fold cleanly to the summary line once the turn completes: each shows a short summary ("Read app.ts", "Edited 3 files") and, for commands, searches, and web lookups, the exact command, pattern, or address beside it. Finished steps show how long they took, and a command that failed shows its exit code (such as "Exit 1 · 4.2s"). The step still running shows a spinner. Click the progress line at any time to expand or fold the steps; **Settings › Coding tools › Show each step in tasks** (saved on each device, on by default) turns live expansion off so turns start folded.
  - Open any step for its full input, output, and changed files. A failed step opens on its own so its output is visible.
  - Thinking appears as its own step. While the coding tool is thinking, the text shows as it streams; finished thinking folds to one line with its first sentence previewed.
  - When the coding tool stops with an error, the problem shows "The coding tool stopped with an error. Changes it already made are still in place." with **Run this request again**, **Review changes** (whenever the turn already edited files), **Help**, and the tool's own error text tucked under a collapsible **Coding tool crash log**.
  - All activity survives reloads and restarts.
- **Pictures:** In **Inkling**, **Claude Code**, and **Codex** tasks, paste a screenshot or copied picture into the message box, or use **Attach pictures…**, to attach up to 8 PNG or JPEG images to a message. The coding tool sees them along with your text. Pasting a picture into a task whose coding tool can't read pictures says so and suggests choosing another AI model. Inkling can also read image files or rendered screenshots inside your folder directly without an external vision service.
- **Questions and approvals:** Because **Ask me before making changes** defaults to off (unless enabled in **Settings › Coding tools**), coding tools normally carry out commands and edits directly—including in tasks your chat agent starts. You can switch it per task while idle by clicking that button in the message box. When it is on, or when a coding tool asks a direct question, the task moves to the top of the list and displays a card:
  - *Approval cards* ask a plain question (such as "Allow Codex to run a command?") with **Allow once**, **Allow for this task**, and **Don't allow**. When the request is a command, the exact command and the folder it runs in show beneath the question so you can decide without opening anything, and a line explains what **Allow for this task** covers (for example, that the coding tool can run commands without asking again until the task ends); **Details** holds the full request (and starts open for requests that aren't commands). Routine read-only, build, and test commands run without asking.
  - *Question cards* read "{coding tool} has a question." and let you pick an option or type a reply.
- **Long tasks and memory limits:** **Inkling** does not impose short reply caps that cut off large edits or deep thinking. When a task gets nearly full, Kadan shows "This task is getting long. A new task may work better." with **New task**. As a task approaches the local memory window, Kadan trims older finished thinking and stale tool output first, and if more room is needed, summarizes earlier steps into a working-memory summary (keeping the goal, changed files, verified checks, open blockers, and next steps) rather than silently dropping messages. If a single request still won't fit available memory or the active context limit, Kadan stops cleanly and explains what to do next instead of truncating or switching AI models.
- **Follow-ups and stopping:** Send a new message whenever the task is idle. While a step is running, **More options** offers **Send now** (delivered immediately if the coding tool supports it) and **Send after this step**; pressing **Send** or **Enter** picks **Send now** when supported and **Send after this step** otherwise. Messages with pictures always wait until the current step finishes. **Stop** (beside **Send**) halts active work without undoing changes already made.
- **Restarts:** External coding tools keep working while Kadan restarts or updates on either a hosting computer or a connected computer (in-flight **Inkling** replies on the computer running Kadan still stop while the local AI service restarts). See [Running in the background](../install-and-use.md#running-in-the-background) for what happens when Kadan stays closed.
- **Offline computers:** When another computer is offline, starting a task, sending a message, or browsing its folders fails immediately with a notice such as "Work Laptop is offline. Open Kadan on that computer to continue." Existing tasks remain readable and manageable. If a computer disconnects mid-task and stays offline, Kadan marks the interrupted step as failed after waiting for reconnection while keeping all saved activity; once back online, review the saved progress and send a follow-up if needed.
- **Using coding tools while Kadan isn't connected:** In the desktop app, external coding tools installed on this computer (**Codex**, **Claude Code**, **Antigravity**, and **Grok**) keep working even when Kadan isn't connected—whether another computer running Kadan is turned off, or Kadan or its AI models are stopped on this computer. Kadan keeps one continuous list of this computer's saved folders and tasks so you can continue existing tasks or start new ones right away. When Kadan reconnects, any tasks, messages, folder changes, or deletions made while disconnected catch up automatically without duplicating history or interrupting an active task. **Inkling** and agent features stay marked **Not connected** until Kadan and its AI models are available again.
- **Can't open a task:** Shows the problem with **Try again** and **New task**.
- **Deleting a task:** **Delete…** asks for confirmation first. It permanently removes the task's history from Kadan while leaving your folder and files untouched.

## Delegation from chat

Ask your Kadan agent in **Chat** or **Group Chat** to start and manage tasks on any online computer; it replies with a link to the task. If a folder exists on more than one computer and you haven't stated a preference, the agent asks which computer to use. Once you give a standing preference for a folder, the agent remembers it for future requests. [Connected outside agents](group-chat.md#working-across-computers) can use Work the same way.

- **Automatic updates:** When an agent-started task finishes, fails, stops, or pauses for input, Kadan wakes your agent in that same chat to report the outcome or relay the question. Background agent-started Inkling tasks yield to live chat so chatting stays responsive.
- **Tasks started by routines:** Tasks kicked off by a [routine](routines.md) never pause for change approval, so they won't stall in **Needs input**. If a coding tool asks a clarifying question, the routine answers using your saved context, stopping cleanly and messaging you in chat only when a genuine blocker needs your input.
- **Optional T3 Code plugin:** If you prefer T3 Code, the [T3 Code plugin](plugins.md) stays available under **Plugins** and works alongside or instead of Work.

## Validation status

Automated checks cover saved Work surviving upgrades, keeping tasks on the chosen computer, folder browsing, coding tool readiness, offline local Work mirroring and reconnect sync, offline recovery, task organization and search, and Work updates for connected agents. Live runs across computers with Inkling or outside coding tools are verified manually by the project owner.
