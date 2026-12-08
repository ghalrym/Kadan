# Sites

**Sites** lets your agent build and host private web pages and interactive mini-apps—such as trackers, dashboards, planners, and personal tools—that you can use inside Kadan or open on your phone over Tailscale. **Kadan** provides the Sites gallery, viewer, and agent tools; **Tsuchi** stores each site's versions, files, and synced data.

## Creating and updating a site

Ask your agent in chat to build a site (for example, a habit tracker, recipe organizer, or workout log), or choose **New site** in **Sites** to start a pre-filled request in chat.

- Agents can build static pages and interactive mini-apps directly from chat, or publish a built web app from a coding task.
- Ask your agent to change a site anytime—or choose **Ask {agent} to edit** on a site card or inside the viewer, which opens chat with that site already named so you can describe what to change.
- Every published update creates a new saved version rather than overwriting earlier ones.
- As with other agent actions, asking for a site or edit depends on your agent completing its work; a queued chat message does not guarantee an instant publish.

## Browsing and opening Sites

Open **Sites** from the sidebar to see all sites belonging to the active agent. The sidebar tile shows how many sites the agent has. When you have Kadan agents on more than one computer, a switcher at the top lets you choose which computer's Sites to view; if a computer is offline, its Sites cannot be opened until that computer is online again.

- **Layout and search:** Switch between **Grid** and **List** views (remembered in that browser) and search by title, description, site address, or latest change summary. Each site shows when it was last updated and how many versions it has.
- **Opening a site:** Click any site to open it full-screen inside Kadan, or choose **Open in new tab** from the card menu or viewer toolbar to open it in its own browser tab.
- **Automatic updates:** The Sites gallery refreshes automatically every few seconds while open and whenever you return to the window, so sites your agent publishes appear without reloading. If a background refresh fails, the current list stays on screen; if the first load fails, Kadan shows the problem with **Try again** instead of an empty list.
- **Drafts:** If a site exists without a published version yet, opening it shows a plain message with a button to ask your agent to finish building it.

## Opening Sites on your phone and other devices

Sites are built to work on both desktop and phone screens and are reachable privately from your other devices over Tailscale (or your local network) using your Kadan password.

- **Copying a private link:** Choose **Copy link** on a site card or inside the viewer to copy the site's private Tailscale link. If remote access is not turned on yet, Kadan guides you to **Settings › Access from other devices** (and inside the viewer also offers **Copy local link** for the current computer).
- **Signing in on another device:** Opening a site link from your phone or another computer asks for your Kadan password if that browser is not already signed in, then takes you straight to the site once you sign in.
- **Immediate cut-off:** Signing out a device in **Settings › Access from other devices**, changing your Kadan password (with **Sign out all other devices**), or turning off access from other devices ends remote site access immediately.

See [Security and remote access](../security.md) for setting up your Kadan password and Tailscale.

## Synced interactive data

Sites that save interactive data—such as checked items, notes, scores, or form entries—store that data in Kadan rather than only inside one browser.

- Changes you make on your computer appear on your phone (and vice versa) automatically within moments, without manually refreshing or syncing.
- Your agent can also read and update a site's saved data when you ask—for example, summarizing what you logged on your phone or adding new items from chat.
- If a connection briefly drops, Kadan checks again automatically until live updates reconnect.

## Version history and rollback

Inside any open site, choose **History** to open the version list, newest first. Each entry shows its version number, timestamp, file count, size, and the summary saved with that update.

- **Previewing an older version:** Choose **Preview** on any earlier version to inspect it safely while a banner at the top shows which version you are previewing, with buttons to **Restore** it or go **Back to current**.
- **Rolling back:** Choose **Restore** on any earlier version to make it the active version right away. Rolling back does not erase newer versions, and you can switch back at any time.
- **Retention:** Kadan keeps up to 20 recent versions per site and always keeps the currently active version even if you rolled back to an older one.

## Deleting sites and backups

- **Deleting a site:** Choose **Delete site** from a site card's menu or the trash button in the viewer. Kadan asks for confirmation before permanently removing the site, all of its saved versions, and all of its saved interactive data. Deleted sites do not go to Trash and cannot be undone.
- **Deleting an agent:** Permanently deleting an agent in **Settings › Your agent** also permanently deletes all of that agent's sites, versions, and saved data.
- **Backup and restore:** **Download backup** in **Settings › Your agent → Backup** includes every site, its retained versions, and its saved interactive data in the exported archive (see [Export](../tsuchi/export.md)). Full Tsuchi store backups preserve and restore all sites, versions, and saved state together (see [Backup](../tsuchi/backup.md)).

## Privacy, isolation, and limits

- **Strictly private:** Sites are never published to the public internet—even when **My devices and apps I connect** is turned on for Group Chat. Only your own devices on your local network or private Tailscale network can reach them, and remote devices always need your Kadan password.
- **Isolated from Kadan:** Every site runs in an isolated sandbox. A site can read and update only its own saved data; it cannot read or change your Kadan settings, chats, memories, Space files, or other sites.
- **Static frontends with synced data:** Sites host static web pages and client-side interactive apps backed by synced per-site data. Kadan does not run arbitrary always-on custom backend servers or databases for a site.
- **Size and data limits:** Each file in a site is limited to 10 MB, each site version is limited to 50 MB total and 500 files, and each site's synced data is limited to 1 MB total across up to 256 saved keys (up to 64 KB per value).
- **Single-owner scope:** Each site belongs to one agent and has no public links or multi-user sharing.

See [Sites architecture](../../architecture/kadan/sites.md) for the technical design.
