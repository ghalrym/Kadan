# Agent pages for a browser

The management pages that used to make up "Kadan Server" now live in Kadan's one [Settings](../../user-expectations/settings/overview.md) page. What remains under `/server` is a small browser view of the agent and the redirects that keep old addresses working. This note explains where those pieces live and which services they read.

## What moved where

`services/frontend/src/server/` once held Home, AI models, the agent page, Activity and Settings. The plan to simplify Kadan gave people one place to look, so each page's controls moved into a Settings section (see [Web app](../frontend/web-app.md#one-settings-page)):

| Old page | Now |
| --- | --- |
| Home (readiness and ability summary) | Settings › AI models |
| Home (agent card) | Settings › Your agent |
| AI models | Settings › AI models |
| Activity, memory meters, Settings (hosting controls, logs, addresses) | Settings › Advanced |
| Agent page | Settings › Your agent, and still `/server/agent` |

The components behind the agent page, Activity, memory meters, logs and hosting controls stayed in `src/server/` and are imported by the Settings sections, so the browser page and Settings cannot drift apart.

## Redirects

Old addresses keep working because people have them bookmarked and other apps link to them. `server/movedToSettings.ts` maps the first path segment after `/server` to a Settings section, and `ServerApp` checks it before rendering anything:

- `/server` and `/server/` open Settings › Your agent.
- `/server/models` opens Settings › AI models.
- `/server/activity` and `/server/settings` open Settings › Advanced.
- `/server/agent/*` stays as the browser agent page.
- Any other `/server/*` opens Settings › Your agent.

`src/main.tsx` also sends `/hikari/*` to Settings › AI models and `/tsuchi/*` to `/server/agent`. Redirects go to `/#settings/<id>`, which the Kadan app reads on load. Keeping the map in one file means a section that moves again needs one change.

The page's own nav keeps only **AI models** and **Advanced** (links into Settings) and the agent. **Open Kadan** returns to the app and is hidden when the page is embedded, since there is nowhere to go back to.

## One web route, served by the combined stack

The pages are a section of the main web app, routed at `/server/*` beside the Kadan client. Serving them from the combined stack rather than from the Tauri bundle has three effects:

- **Same origin.** The pages call `/kadan/api`, `/tsuchi/api` and `/hikari/v1` directly. The combined API has no CORS setup, and the Tauri webview's origin would otherwise need one.
- **Updates ship with the web app.** Rebuilding `services/frontend/dist` updates the pages without rebuilding the Rust app.
- **Browsers work too.** Anyone signed in with the Kadan password can open Kadan in a browser, including Settings.

Hosting controls that need the app itself (start, stop, restarts, startup choices, data folder, network access, port, logs) come from the desktop proxy's `/__kadan_desktop__/host` endpoints and appear in Settings › Advanced only when `window.__KADAN_DESKTOP__` is set; a browser sees a sentence pointing to the Kadan app on the computer where it runs. See [Desktop application](../desktop-apps.md). Because the page's own origin is the private proxy in the app, `address.ts` builds the address to share from the hosting computer's network address and port, or the connected computer's address.

## Styling

The section imports `src/kadan/styles.css` and sets `html[data-app="kadan"]`, so it shares the client's tokens, buttons, dialogs and sidebar. `server.css` adds `srv-*` classes, each prefixed with `:root .srv-app` to outrank the client's `html[data-app="kadan"]`-scoped element rules without editing them.

## Data sources

| Where | Reads | Writes |
| --- | --- | --- |
| Settings › AI models | `GET /kadan/api/status`, Hikari's generated client via `src/hikari/api/settings.ts` | model downloads, `llm_model` switches |
| Your agent (Settings and `/server/agent`) | Kadan `/agents`, `/agents/{key}/pet`, `/memories`, `/persona`, `/conversations`, `/resources/{id}`; Tsuchi `/resources/{id}/versions`, trashed `/resources` and `/assets` | memory `PUT` through Kadan (so its version checks apply), forgetting via Tsuchi `DELETE /resources/{id}`, persona `PUT` through Kadan, version restore and trash restore through Tsuchi |
| Settings › Advanced | `GET /hikari/v1/requests` (paged, filtered by type), `/hikari/v1/metrics`, desktop host endpoints | desktop host start, stop, restart and settings |

The first agent the API returns is the agent, as in the client. Ability names and states are derived in `abilities.ts` from Hikari's model statuses, so the plain wording lives in one place. Models poll every 1.5 seconds while a download runs and every 10 seconds otherwise.

Hikari's playgrounds (chat, decisions, images, text to speech, speech to text) and its API-access page were removed with their UI code; the corresponding APIs remain for Kadan and direct clients. Tsuchi's namespace switcher, resource editors, search, copies, image library and activity pages were removed as well; pages, slides, folders and files are edited in Kadan's Space.
