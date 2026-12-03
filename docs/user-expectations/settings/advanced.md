# Advanced

**Settings › Advanced** lets you control how Kadan starts on this computer, restart it, and troubleshoot problems. Everything beyond the everyday controls starts collapsed.

## Kadan on this computer

In the desktop app on the computer running Kadan, a status line at the top shows **Kadan is running on this computer**, **Kadan is running (some parts stopped)**, **Kadan is starting…**, **Kadan is stopped**, or **Part of Kadan isn't working**, refreshing every few seconds. Next to it is one button: **Restart** (or **Start** while Kadan is stopped). If a required part of the installation is missing, the section says "Part of Kadan is missing. Reinstall Kadan."

Two startup switches save immediately when toggled:

- **Open Kadan when I sign in to this computer**
- **Start Kadan when I open the app**

Expand **More options** (collapsed by default) to adjust:

- **Where Kadan keeps its data and AI models:** Shows the folder name with **Choose folder**; expand **Details** to see the full location. Choosing a new folder does not move existing files—they stay in the old folder.
- **Let other devices on my network use Kadan**
- **Port**

Saving changes restarts Kadan if it is running (**Save and restart**, or **Save** while stopped). Choose **Undo changes** to discard unsaved edits.

When Kadan is connected to another computer, this section says "Kadan is running on another computer." with **Change where Kadan runs**, which opens "Where should Kadan run?". In a browser, it explains that starting, stopping, and restarting happen in the desktop app on the computer where Kadan runs. Troubleshooting stays available in both cases.

## Troubleshooting

Collapsed by default. Kadan only starts checking these details after you expand the section.

- **Parts of Kadan** *(desktop app on the computer running Kadan only)*: Lists each part (**Main service**, **AI agent**, **AI models**) with its status (**Running**, **Starting…**, **Stopped**, or **Not working**) and an individual **Restart** button. **AI models** and **AI agent** also offer individual **Stop** and **Start** buttons so you can free memory or turn off AI models while keeping Kadan and external coding tools usable. **Stop Kadan** asks first ("Chat stops working until you start Kadan again. Your coding tools on this computer still work."); **Start Kadan** starts it again.
- **Logs** *(collapsed)*: Shows recent messages from Kadan, filterable by part, refreshing every few seconds.
- **This computer:** Shows the computer's name and graphics card, or warns when no graphics card was found (meaning AI models may run slowly or fail to run).
- **Memory in use:** Shows total computer and graphics card memory currently used across all apps on the computer running Kadan—not just Kadan itself. It does not guarantee that an AI model will fit.
- **Connect other apps:** Shows the address that OpenAI-compatible apps can use to reach Kadan's AI models, with a copy button (no API key required), plus **Read the developer reference**.

### Activity

Collapsed by default under **Troubleshooting**, **Activity** shows recent AI model work (newest first) and refreshes every few seconds:

- Each row lists the time, type (**Chat reply**, **Image**, **Dictation**, **Reading aloud**, or **Decision**), duration, and outcome (**Done**, **Couldn't run**, or **Failed**).
- Filter by **Everything** or by individual type; longer histories split into pages with **Newer** and **Older**.
- Select a row to inspect which AI model ran, the request ID, what it was asked and what it answered, and (when available) how long the reply took to start, how fast it came in, and how long it was.
- This history is short-lived: restarting Kadan clears it, and older entries drop off as new ones arrive. Activity is read-only and does not cancel or retry work.

Kadan adds no extra network protection for these addresses beyond what is described in [Security and operator responsibility](../security.md).
