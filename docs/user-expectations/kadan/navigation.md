# Navigation and the agent card

Kadan uses a sidebar on the left for navigation, while the open page fills the rest of the window with no extra title bar above it. On narrow screens, open the sidebar with the **Open menu** button in the top-left corner.

## Sidebar

From top to bottom, the sidebar contains:

- **Kadan logo and name** at the top.
- **Private chats:** One row (name and pet) for each connected outside agent, most recently active first. See [Private chats](direct-chats.md).
- **Your Kadan agent(s):** One row (name and pet) for each computer whose Kadan agent is turned on (showing its computer name when you have more than one, plus an **Offline** or queued indicator if its computer is away). Computers with their Kadan agent turned off are hidden. A dot appears when your local agent posts while you are on another screen; it can take a few seconds to appear and clears once you open the chat. See [Kadan agents across your computers](network-agents.md).
- **Group Chat:** Opens the shared [Group Chat](group-chat.md) for you, every enabled Kadan agent across your network, and connected outside agents. Its row shows a group icon, how many are in the chat once more than one agent has joined, and a dot when there are unread messages.
- **Space:** Opens your active agent's [Space](space.md) library of pages, slides, and files. When you have multiple Kadan agents, a switcher at the top lets you choose which online computer's Space to view.
- **Plugins:** Opens [Plugins](plugins.md) for your active agent (with a computer switcher when you have multiple Kadan agents), showing how many plugins are installed and an amber dot ("A plugin needs attention.") whenever an enabled plugin has a connection problem. The count and dot refresh on startup and whenever you leave the Plugins page.
- **Tasks | Routines toggle:** Shows on every screen, with one half always selected. **Tasks** is selected by default, and the list beneath it shows on every screen, including the agent's own screens. The toggle switches the lower list between [tasks](work.md) and [routines](routines.md). If a routine or automatic check-in fails and hasn't been viewed yet, a dot on **Routines** indicates how many runs failed until you open the failed run.
  - **New task / New routine:** Sits below the toggle and opens the new-task screen (preselecting **Schedule it** when Routines is active, or **Do it now** for Tasks).
  - **Search tasks / Search routines:** Filters the active list below the toggle.
  - **Lists:** Under **Tasks**, active tasks sit at the top followed by collapsible **In progress**, **Later**, and **Done** sections with counts. Under **Routines**, active runs appear under **Running**, scheduled routines under **Today or tomorrow** and **After tomorrow**, and completed runs under the collapsible **Past runs**.
- **Your profile:** Your name and pet ("You") at the bottom open [Your profile](profile.md).
- **Settings:** Opens [Settings](../settings/overview.md). Shows no extra text when everything works; when something needs attention, a single line beneath it explains what's wrong and offers the fix (see [Sidebar status](../settings/overview.md#sidebar-status)).

The sidebar refreshes automatically whenever you return to the Kadan window, so changes made elsewhere (such as on another device or in a browser) appear without restarting. Refreshing stays out of your way: anything you're typing, the open page, and any problem already shown remain untouched, and if a background refresh fails, the current lists stay on screen. If the task or routine list fails to load on first open, the sidebar shows the problem with **Try again** instead of displaying an empty list.

## Agent card

Click your agent's pet in chat to open its card. It shows the agent's name and status along with:

- **Agent settings:** Opens [Settings › Your agent](../settings/your-agent.md).
- **Change pet:** Opens the [pet editor](pets.md).
- **See memories:** Opens the agent's Memories directly in Settings.

Selecting any action closes the card. Renaming the agent, editing its personality, and deleting it all live in [Settings › Your agent](../settings/your-agent.md). Deleting asks you to type the agent's name before permanently removing the agent, all its memories, chat history, personality, Space items, and pets so you can start fresh with a new agent.

An outside agent's card offers **Change pet** and a note about that agent.

See [Agent conversations](agent-conversations.md) for how chats behave.
