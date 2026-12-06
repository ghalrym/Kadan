# Web app

`services/frontend` is the single browser app for Kadan. It replaced the three
standalone frontends so there is one origin and one dependency set, and it is the
UI embedded in the desktop app. User-facing behavior is described in
[Kadan navigation](../../user-expectations/kadan/navigation.md),
[Settings](../../user-expectations/settings/overview.md) and
[service status](../../user-expectations/kadan/service-status.md).

## Sections

| Path | Section | Source |
| --- | --- | --- |
| `/` and anything not below | Kadan | `src/kadan/` |
| `/server/*` | Agent pages for a browser | `src/server/` |
| `/hikari/*` | Redirects to Settings › AI models | |
| `/tsuchi/*` | Redirects to `/server/agent` | |

`src/main.tsx` owns the router and lazily imports each section's `index.tsx`, so
a section's code loads on first visit. Kadan keeps per-chat drafts, unsent
messages and the chosen personality in session storage, and reloads its agent and
chats when it remounts.

Kadan uses component state rather than URLs for its internal pages. The one
exception is Settings, which also opens from `#settings/<id>` so that plain
addresses and the `/server` pages can link to a section. `src/hikari/` keeps only
the generated Hikari client and the model settings helpers that Settings › AI
models uses; it has no pages.

## One Settings page

Settings is one page (`kadan/SettingsPage.tsx`) with a list of six sections and
the section being shown. Titles, order and stable ids live in
`kadan/settings/sections.ts`, and `kadan/settings/registry.ts` maps each id to its
component, one file per section under `kadan/settings/`. Each section receives the
same `SettingsSectionProps`, loads its own data when it opens and shows its own
problems. This keeps the shell free of section logic, lets each section change
without touching the others, and gives every other screen one way to send someone
to the right control: `show({ name: "settings", section })` inside the app, or
`settingsHash(id)` from outside it. `settingsAttention` derives the single sidebar
status line under Settings from the same status the sections read.

Advanced and Your agent reuse components from `src/server/` (activity, memory
meters, logs and hosting controls; memories, chat history, trash and backup) rather
than duplicating them, so the browser agent page and Settings show the same thing.

## Shared building blocks

Screens share a small set of components so the same situation always looks and
reads the same:

- **Composer.** `kadan/ChatComposer.tsx` is the only message box. Agent chat,
  private chats, Group Chat and Work fill its slots (problem, unsent message,
  notices, status line, context, attach, voice, tools, hint, actions, **More
  options**, Stop, Send) instead of building their own, so keyboard handling,
  voice input, the failed-message banner and undoable discard behave the same in
  every chat.
- **Problems.** `kadan/ProblemMessage.tsx` and `kadan/problem.ts` turn any caught
  error into one of the shared plain sentences (can't connect, sign in again,
  can't find, busy, something went wrong) by HTTP status, with **Try again** when a
  retry is attached and service text only under **Details**. `plainServiceText`
  rewrites old place names in that text. Screens keep the error object, never its
  message, so wording stays in one place.
- **Confirmations.** `kadan/ConfirmDialog.tsx` is the only confirmation: the title
  names the item, one sentence says what happens, and the buttons are **Cancel**
  and the verb. It handles async confirms, busy labels and failures itself, and
  busy labels come from `kadan/confirmLabels.ts`.
- **UI kit.** `kadan/ui.tsx` holds `Notice`, `StatusPill`, `Button`, `Choice`,
  `EmptyState` and `Loading`, replacing the per-screen banner, pill, tab and empty
  classes that used to drift apart.

`src/glossary.test.mjs` keeps retired words out of visible text. It parses the UI
source and checks only what reaches the screen (JSX text, visible attributes and
sentence-like strings), skipping text shown under **Details**, and fails on
icon-only buttons without an accessible name. Exceptions go in its commented
`ALLOWED` list, so each one is a reviewed decision.

## API routing

Browser API paths match the [combined API](../api/combined-app.md)'s, so the
Vite dev server forwards them unchanged to `API_URL` (default `http://127.0.0.1:8000`):

| Browser path | Service | Notes |
| --- | --- | --- |
| `/kadan/api` | Kadan | WebSocket upgrades are relayed. |
| `/tsuchi/api` | Tsuchi | |
| `/hikari/v1`, `/hikari/model-lifecycle`, `/hikari/health` | Hikari | The generated client's base URL is `/hikari`. |
| `/hikari/openapi.json`, `/hikari/docs` | Hikari | Settings › Advanced links here for developers. |

The `/hikari/*` and `/tsuchi/*` page redirects only catch paths the API does not
serve, so new pages must not use the API prefixes above. Kadan's API no longer
reports browser URLs for Tsuchi or Hikari, since everything shares Kadan's origin.

## Stylesheets

`config/scopeSectionCss.ts` is a PostCSS plugin that prefixes every rule in
`src/kadan/` with `html[data-app="kadan"]`, and the shell sets `data-app` on
`<html>` (`index.html` sets it before the app loads to avoid an unstyled flash).
Rules for the document root attach to `html` itself. The `/server` pages share
Kadan's stylesheet and add their own `srv-*` rules; see
[Agent pages for a browser](../kadan-server/management-pages.md#styling).

### Design tokens and appearance

Every color, font and text size in `styles.css` comes from custom properties on
`:root`, so one place decides how Kadan looks. Text sizes use a small rem scale
(`--text-2xs` through `--text-4xl`) rather than pixels, and the root font size is
`100% × --text-scale`; the Text size setting changes only that multiplier, so all
text grows together while spacing and layout stay put. Colors come in a dark set
(the default) and a light set under `:root[data-theme="light"]`; hue-tinted
badges read their lightness from `--tint-*` tokens instead of fixed values so the
same rule works on both backgrounds. New rules should use these tokens rather
than literal colors or pixel font sizes.

`src/kadan/appearance.ts` owns Settings › Appearance. The choice is per device
(`localStorage` key `kadan:appearance`) because a phone and a desktop often want
different text sizes, and appearance is not something the agent or another device
needs to know. It writes `data-theme`, `data-text-size` and `data-motion` on
`<html>`; `index.html` applies the saved values before the first paint, and
`watchAppearance` keeps them current when the computer switches between light and
dark or another window changes them. Inter and JetBrains Mono ship with the app
(`@fontsource-variable/*`) so Windows, macOS and Linux render the same type
instead of whatever fonts happen to be installed.

## Tests and tooling

Unit tests stay beside the code (`src/**/*.test.mjs`) and run with one
`npm test`. They transpile sources with TypeScript and mock imports by name,
so a new import in a tested module needs a matching mock. TypeScript is pinned to
5.9 because TypeScript 6 changes the module interop of that transpile step.
Hikari's OpenAPI schema (`openapi.json`) and client generator config live at the
app root; `services/hikari/bin/hikari.py generate api` writes the client into
`src/hikari/api/generated`.

### Disabled buttons

Every disabled button, whatever its variant, uses one neutral style: a faint neutral fill, a 1px line and a label at 4.5:1 contrast, with a `not-allowed` cursor. Disabled buttons never keep their accent or red colour, so "not available yet" always looks the same. When the reason is not obvious, the form shows it in a line next to the button (for example "Add instructions to save").
