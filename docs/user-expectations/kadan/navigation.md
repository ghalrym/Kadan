# Navigation and the agent card

Kadan uses a sidebar on the left for navigation, while the open page fills the rest of the window with no extra title bar above it. On narrow screens, open the sidebar with the **Open menu** button in the top-left corner.

## Sidebar

From top to bottom, the sidebar contains:

- **Kadan logo and name** at the top, with a desktop button to collapse the sidebar into a full-screen conversation view.
- **Space:** Opens your active agent's [Space](space.md) library of pages, slides, and files. When you have multiple Kadan agents, a switcher at the top lets you choose which online computer's Space to view.
- **Sites:** Opens your active agent's [Sites](sites.md) gallery of private web pages and mini-apps (with a computer switcher when you have multiple Kadan agents), showing how many sites the agent has. The count refreshes on startup and whenever you leave Sites.
- **Plugins:** Opens [Plugins](plugins.md) for your active agent (with a computer switcher when you have multiple Kadan agents), showing how many plugins are installed and an amber dot ("A plugin needs attention.") whenever an enabled plugin has a connection problem. The count and dot refresh on startup and whenever you leave the Plugins page.
- **Settings:** Opens [Settings](../settings/overview.md) in a dedicated full-screen Settings view with a **Back to Kadan** link and **Your profile** at the bottom of the Settings list.
- **Agents | Chats | Tasks | Routines toggle:** Switches the main sidebar list between your agents, [Chats](regular-chat.md), [tasks](work.md), and [routines](routines.md). **Tasks** is selected by default; unread dots or badges appear on inactive tabs when an agent has new messages, a task needs you, or a routine run failed.
  - **Agents:** Lists each enabled Kadan agent across your computers (showing its computer name when you have more than one, plus an **Offline** or queued indicator if its computer is away; see [Kadan agents across your computers](network-agents.md)) and each connected outside agent (see [Private chats](direct-chats.md)), with **Group Chat** pinned at the bottom of the list (see [Group Chat](group-chat.md)).
  - **Chats:** Includes **Search chats** (searching titles and message text) and **New chat** (`+`) below the toggle, listing separate topic-focused [Chats](regular-chat.md) newest-first with **Show more chats** for longer lists, source labels on imported chats, and a **…** menu on each row to rename or permanently delete (with confirmation).
  - **Tasks:** Includes **Search tasks** and **New task** below the toggle, with **Needs you** tasks at the top and collapsible **In progress**, **Later**, and **Done** sections with counts pinned to the bottom.
  - **Routines:** Includes **Search routines** and **New routine** below the toggle, with active runs under **Running**, scheduled routines under **Today or tomorrow** and **After tomorrow**, and completed runs under the collapsible **Past runs** pinned to the bottom.
- **Living pet stage (desktop):** Anchored in the bottom corner of the sidebar, showing the active agent's animated pet, name, live status, and any required setup or reconnect action in one place (clicking the pet opens its agent card). When the sidebar is collapsed or on narrow screens, the pet perches above the chat message box instead.

The sidebar refreshes automatically whenever you return to the Kadan window, so changes made elsewhere (such as on another device or in a browser) appear without restarting. Refreshing stays out of your way: anything you're typing, the open page, and any problem already shown remain untouched, and if a background refresh fails, the current lists stay on screen. If the chat, task, or routine list fails to load on first open, the sidebar shows the problem with **Try again** instead of displaying an empty list.

## Agent card

Click your agent's pet in chat to open its card. It shows the agent's name and status along with:

- **Agent settings:** Opens [Settings › Your agent](../settings/your-agent.md).
- **Change pet:** Opens the [pet editor](pets.md).
- **See memories:** Opens the agent's Memories directly in Settings.

Selecting any action closes the card. Renaming the agent, editing its personality, and deleting it all live in [Settings › Your agent](../settings/your-agent.md). Deleting asks you to type the agent's name before permanently removing the agent, all its memories, chat history, Chats, personality, Space items, sites, and pets so you can start fresh with a new agent.

An outside agent's card offers **Change pet** and a note about that agent.

See [Agent conversations](agent-conversations.md) for how chats behave.
