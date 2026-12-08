# Sites

See [Sites user expectations](../../user-expectations/kadan/sites.md) for product behavior, [Owner authentication for remote access](owner-auth.md) for the trust boundary and Funnel isolation rules, and [Tsuchi Sites storage](../tsuchi/sites.md) for SQLite tables, bundle layout, and backup/restore internals.

**Sites** hosts agent-authored static web bundles and interactive mini-apps at `/sites/{slug}/` inside the owner's private Tailnet/LAN boundary while isolating site scripts from Kadan's origin, session cookie, and APIs.

## Service boundaries and ownership

| Layer | Files | Responsibilities |
| --- | --- | --- |
| Combined API | `services/api/combined/mounting.py`, `owner_auth.py` | Forwards root `/sites` and `/sites/*` to Kadan (`_KadanRootForwardMiddleware`), blocks all Sites routes with `404` on Tailscale Funnel traffic, rejects non-canonical Sites paths (`//`, `.`, `..`), exempts `GET`/`HEAD /kadan/api/sites/content/{token}/{slug}/...` from cookie auth, delegates `GET`/`HEAD /sites/*` auth to Kadan, and guards delegated `/sites/*` redirects against open redirects. |
| Kadan API | `services/kadan/kadan/api/sites.py`, `routes/sites.py`, `sites_client.py`, `pydantic_models/sites.py`, `routes/auth.py` | Site management & state proxy endpoints, short-lived capability token issuance and revocation (`SiteTokenStore`), trusted Tailscale shell HTML renderer, sandboxed content server, HTML root-relative normalization and `window.kadanSite` injection, and in-process SSE state broadcaster (`SiteStateBroadcaster`). |
| Kadan Runner | `services/kadan/kadan/runner/tools/sites.py`, `agent_runs.py`, `pet_expressions.py` | Nine conversation tools for authoring, publishing Work `dist/` directories, inspecting, rolling back, deleting, and reading/writing synced state. |
| Frontend | `services/frontend/src/kadan/SitesLibrary.tsx`, `SiteViewer.tsx`, `siteBridge.ts`, `sites.ts`, `Sidebar.tsx`, `App.tsx` | Sidebar **Sites** tile with live count, Grid/List gallery with search and multi-computer switcher, full-bleed sandboxed viewer, version history/preview/rollback drawer, and trusted `postMessage` state bridge + proactive token refresh. |
| Tsuchi | `services/tsuchi/tsuchi/site_routes.py`, `site_storage.py`, `repository.py`, `services.py` | Durable SQLite tables (`sites`, `site_versions`, `site_state`), atomic cross-platform static bundle storage under `<data_dir>/sites/`, version retention pruning, optimistic state revision concurrency, and backup/restore integrity checks. |

## Opaque-origin sandbox model and security headers

Site HTML and JavaScript must never share Kadan's origin, read `kadan_session`, touch the parent DOM, or navigate the top-level window.

1. **Iframe sandbox attribute:** Both `SiteViewer.tsx` (in-app desktop/web viewer) and `render_site_shell_html()` (direct Tailscale shell at `/sites/{slug}/`) embed the site inside:

   ```html
   <iframe
     sandbox="allow-scripts allow-forms allow-downloads allow-popups allow-modals"
     referrerpolicy="no-referrer"
     src="..."
   ></iframe>
   ```

   Omitting `allow-same-origin` places the document in an opaque (`null`) origin; omitting `allow-top-navigation*` prevents the site from hijacking the parent window.

2. **Defense-in-depth content response headers:** Every response from `GET`/`HEAD /kadan/api/sites/content/{site_token}/{slug}[/{asset_path}]`—including error responses—sets:
   - `Content-Security-Policy: sandbox allow-scripts allow-forms allow-downloads allow-popups allow-modals; frame-ancestors 'self'; object-src 'none'`
   - `X-Content-Type-Options: nosniff`
   - `Referrer-Policy: no-referrer`
   - `Cache-Control: private, no-store` (plus `Pragma: no-cache` for HTML and error responses)

   Because CSP `sandbox` is enforced by the server itself, opening a content URL directly in a browser tab still executes in an opaque origin and cannot access Kadan's cookies or APIs. MIME types are resolved from a deterministic web extension map (`DETERMINISTIC_WEB_MIME_TYPES`) independent of host OS registries, appending `; charset=utf-8` for text/HTML/CSS/JS/JSON/SVG types.

3. **Trusted parent shell headers (`/sites/{slug}/`):**
   - `Content-Security-Policy: default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; frame-src 'self'; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'`
   - `X-Frame-Options: DENY`
   - `X-Content-Type-Options: nosniff`
   - `Referrer-Policy: no-referrer`
   - `Cache-Control: private, no-store` and `Pragma: no-cache`

   The shell serves no user-supplied markup outside escaped titles and JSON-escaped config (`_safe_inline_json`).

## Short-lived session-bound capability tokens (`kdn_site_...`)

An opaque-origin iframe does not attach `SameSite=Lax` owner cookies when fetching relative CSS, JS, fonts, or images. To authenticate those sub-resource loads without weakening cookie isolation, Kadan issues short-lived capability tokens scoped to a single site (and optionally a specific preview version):

- **Issuance:** `POST /kadan/api/sites/{site_id}/session` or `POST /kadan/api/agents/{key}/sites/{site_id}/session` (and automatically inside `GET /sites/{slug}/`) returns `{ token, site_id, slug, version_id, expires_at, expires_in, content_url, shell_url }` with `Cache-Control: no-store`. Default TTL is 900 s (15 min), clamped to `60..1800` s.
- **Storage & lookup:** `SiteTokenStore` (`services/kadan/kadan/api/sites.py`) keeps only SHA-256 digests of `kdn_site_<32-byte-urlsafe>` tokens in an in-memory bounded map (max 2,048 entries, pruning expired entries and evicting oldest on overflow), verified in constant time with `hmac.compare_digest`.
- **Session & scope binding:** Each `SiteTokenRecord` records `site_id`, optional `version_id`, `is_local`, `session_id`, `configured_at_issue`, and `password_updated_at`. On every content fetch, `validate_site_token()`:
  - Rejects any Funnel request with `404`.
  - Rejects local tokens presented over a non-local request (`401 site_token_scope_mismatch`).
  - Verifies live owner-auth status against Tsuchi (checking `configured` and `password_updated_at` have not changed) and, for remote tokens, confirms `session_id` is still active in Tsuchi's `owner_sessions` list; otherwise revokes and returns `401 site_token_revoked`.
  - Verifies the token's `site_id` matches the URL `{slug}` (`403 site_scope_mismatch`).
- **Immediate revocation hooks:**
  - Site deletion (`DELETE .../sites/{site_id}`): `revoke_for_site(site_id)`.
  - Owner logout (`POST /kadan/api/auth/logout`) and single-session revocation (`DELETE /kadan/api/auth/sessions/{id}`): `revoke_for_session(session_id)`.
  - Revoke all other sessions (`DELETE /kadan/api/auth/sessions`): `revoke_all_remote(except_session_id=...)`.
  - Password setup, change, or removal (`POST /kadan/api/auth/setup`, `POST /kadan/api/auth/password`, `DELETE /kadan/api/auth/password`): `revoke_all()`.
- **Proactive client refresh:** Both the Tailscale shell and `siteBridge.ts` schedule a silent session refresh at 75% of `expires_in` (minimum 30 s, retrying after 60 s on transient error) and re-check on `visibilitychange` when within 60 s of expiry. The iframe `src` is reloaded only when the previous token had already expired.

## Root-relative HTML bundle normalization

Many static bundlers (for example Vite or React builds) emit root-relative references such as `/assets/index.js` or `/favicon.svg`. Served under `/kadan/api/sites/content/{token}/{slug}/`, unrewritten root-relative URLs would miss the site prefix.

When serving `text/html` files, `normalize_site_html()` (`services/kadan/kadan/api/sites.py`):

1. Scans HTML start tags while leaving comments, declarations, and raw text inside `<script>` and `<style>` blocks untouched.
2. Inspects `src`, `href`, `poster`, `srcset`, and `imagesrcset` attributes for root-relative paths (`/foo...`, excluding protocol-relative `//...` and absolute URLs with scheme/netloc).
3. Rewrites a path to `{content_base}{encoded_rel}` **only if** the validated relative path matches an existing file in the version bundle (or `{dir}/index.html` for `<a>` and `<area>` `href` links). Paths outside the bundle remain unchanged so external or Kadan routes are never accidentally targeted.
4. Injects `<script>{KADAN_SITE_CLIENT_SCRIPT}</script>` immediately after `<head>` (falling back to wrapping after `<html>`, after `<!doctype>`, or at the start of the document) so `window.kadanSite` is defined before any site scripts run.

Bundle resolution (`resolve_bundle_file()`) maps empty/root paths to the version's `entry_file` (default `index.html`) and directory paths to `{path}/index.html` when present.

## `window.kadanSite` / `kadan:site-state:v1` bridge and live sync

Because the sandboxed iframe has an opaque origin, `localStorage` is unavailable or non-persistent across devices, and direct calls to Kadan's API are blocked. Instead, the injected `window.kadanSite` global (defined non-writable and non-configurable via `Object.defineProperty` with a frozen API object) talks to the trusted parent window over `postMessage` on channel `kadan:site-state:v1`:

| Method | Parent bridge action | Notes |
| --- | --- | --- |
| `get(key)` | `GET .../state/{key}` | Resolves `null` on `404`. |
| `getAll()` | `GET .../state` | Returns the full `values` map. |
| `set(key, value)` | `PUT .../state/{key}` | Persists one JSON value and triggers a snapshot refresh. |
| `patch(partial)` | `PATCH .../state` | Merges a plain object of keys atomically and broadcasts the new snapshot. |
| `delete(key)` | `DELETE .../state/{key}` | Removes one key and returns a boolean. |
| `subscribe(callback)` | `GET .../state` + SSE stream | Immediately invokes `callback(values, { revision, updatedAt })` when a snapshot is known and on every revision change; returns an `unsubscribe()` function. |

Each request times out after 15 s if the parent does not reply. Both the Tailscale shell script and the SPA `createSiteBridge()` (`services/frontend/src/kadan/siteBridge.ts`) enforce `event.source === frame.contentWindow` and `msg.channel === "kadan:site-state:v1"`, and always target the parent's bound `siteId`—the iframe can never choose or escape to another site's state.

**Live sync transport:**

- `GET /kadan/api/sites/{site_id}/state/events` (and the agent-scoped equivalent) streams `text/event-stream` (`Cache-Control: private, no-store, no-transform`, `X-Accel-Buffering: no`) supporting `since_revision` or `Last-Event-ID`.
- Every state write through Kadan routes publishes the new revision to the in-process `SiteStateBroadcaster`, waking subscribed SSE streams immediately; streams also poll Tsuchi every 2 s (catching direct Tsuchi/runner writes), emit `: keepalive` comments every 15 s, and re-verify `_is_owner_still_active()` on every wakeup so revoked sessions disconnect promptly.
- If `EventSource` is unavailable or errors, the parent bridge falls back to polling `GET .../state` every 5 s (paused while the tab is hidden in `siteBridge.ts`) and stops polling once SSE delivers a `state` event.
- On `401`, the Tailscale shell blanks the iframe and redirects to `/?next={currentPathAndQuery}`; `siteBridge.ts` dispatches `kadan:auth-required` so the SPA displays the owner sign-in gate.

## Funnel isolation, routing, and open-redirect protection

1. **Root forwarding:** `_KadanRootForwardMiddleware` (`services/api/combined/mounting.py`) forwards `/sites` and `/sites/*` to the mounted Kadan app with `root_path="{base_root}/kadan"`, while `_wrap_frontend_spa` excludes `/sites`, `/kadan/sites`, and `/kadan/api` from SPA fallback.
2. **Strict Tailscale Funnel `404`:** `OwnerAuthMiddleware` checks `is_public_funnel_headers()` before all routing. None of `/sites*`, `/kadan/sites*`, or `/kadan/api/sites*` appear in `_FUNNEL_EXACT_METHODS` or discovery prefixes, so every Funnel request returns HTTP `404` (`Cache-Control: no-store`) even if an owner cookie or local token is attached. Kadan's routes enforce `_reject_funnel(request)` as a second barrier.
3. **Canonical path enforcement:** Both `OwnerAuthMiddleware` (`_has_non_canonical_sites_path`) and Kadan (`has_unsafe_raw_request_path`) inspect raw and URL-decoded paths (including double-decoded raw bytes in Kadan) and return `400` on `//`, `.`, `..`, `\`, NUL bytes, or ASCII control characters.
4. **Delegated `/sites/*` auth and redirect guard:** `OwnerAuthMiddleware` delegates `GET`/`HEAD /sites/*` to Kadan so unauthenticated Tailnet browsers receive a `303` redirect to `/?next=/sites/{slug}/...` (and bare `/sites/{slug}` redirects `307` to `/sites/{slug}/` once authenticated; `/sites` and `/sites/` redirect `303` to `/`). Both Kadan (`validate_sites_next_path`) and `OwnerAuthMiddleware._guard_sites_redirect_send()` (`_is_safe_sites_redirect_location`) validate every redirect `Location` header and any `next` query value to be a relative `/sites/{slug}[/...]` path (no scheme, no netloc, no `//`, no `\`, no traversal/control chars, valid slug). Invalid redirects are blocked with `400 invalid_redirect`.
5. **Multi-computer relay:** In `SitesLibrary.tsx` / `sites.ts`, selecting a secondary Kadan agent via `NetworkAgentSwitcher` routes session issuance and state requests through the agent-scoped path and rewrites content URLs through `/__kadan_local__/kadan/api/...` (local desktop host) or `/kadan/api/network/agents/{machineId}/relay/kadan/api/...` (relayed peer).

## HTTP API summary

All management and state routes exist in both agent-scoped (`/kadan/api/agents/{key}/sites...`) and direct (`/kadan/api/sites...`) forms, require owner auth (`_require_site_owner_auth`, which also validates CSRF for loopback cookie requests), and reject unknown request fields (`extra="forbid"`):

| Route | Purpose |
| --- | --- |
| `GET /sites`, `POST /sites` | List (optional `?q=`) or create a site (with optional initial version bundle). |
| `GET /sites/by-slug/{slug}`, `GET/PUT/PATCH/DELETE /sites/{site_id}` | Fetch, update metadata (`slug`, `title`, `description`), or permanently delete a site (revoking its tokens). |
| `GET/POST /sites/{site_id}/versions`, `GET /sites/{site_id}/versions/{version_id}` | List retained versions, publish a new immutable version, or inspect a version manifest. |
| `GET /sites/{site_id}/files`, `GET /sites/{site_id}/versions/{version_id}/files` | List file metadata (`path`, `size_bytes`, `sha256`, `media_type`). |
| `POST /sites/{site_id}/rollback` | Switch `current_version_id` by `version_id` or `version_number`. |
| `POST /sites/{site_id}/session` | Issue a short-lived `kdn_site_...` capability token and `content_url`. |
| `GET/PUT/PATCH/DELETE /sites/{site_id}/state`, `GET/PUT/DELETE /sites/{site_id}/state/{state_key}` | Read/write/patch/delete/clear per-site JSON key-value state with optional `expected_revision`. |
| `GET /sites/{site_id}/state/events` | Authenticated SSE stream of `SiteStateSnapshot` revisions. |
| `GET/HEAD /sites/{slug}[/{subpath}]` | Trusted direct Tailscale shell hosting the sandboxed iframe. |
| `GET/HEAD /kadan/api/sites/content/{site_token}/{slug}[/{asset_path}]` | Capability-token-authenticated sandboxed static file server. |

## Runner tools and Work `dist/` publishing

`services/kadan/kadan/runner/tools/sites.py` registers nine conversation tools in `CONVERSATION_TOOLS` (and classifies them under `READ_TOOLS` / `WRITE_TOOLS` in `pet_expressions.py`, while excluding them from restricted background contexts in `agent_runs.py`):

- **Read/inspect:** `list_sites`, `get_site` (metadata, versions, file list, or UTF-8 file contents up to `max_file_chars`, default 64,000), `read_site_state`.
- **Author & manage:** `create_site`, `update_site` (metadata and/or full inline `files` / base64 `binary_files` bundle with `source="agent"`), `publish_site_directory` (default `source="work"`), `rollback_site`, `delete_site`, `write_site_state` (`set`, `patch`, `delete`, `replace`, `clear` with optional `expected_revision`).

`publish_site_directory` publishes a static output folder (such as a Work coding thread's `dist/` build) into an existing or newly created site. Before uploading to Tsuchi, `collect_site_directory_files()` validates on both Linux and Windows:

- Rejects `..` segments, NUL/control characters, backslashes in relative paths, Windows forbidden characters (`<>:"|?*`), trailing spaces/dots, and Windows reserved device names (`CON`, `NUL`, `PRN`, `AUX`, `COM0`–`COM9`, `LPT0`–`LPT9`, superscript variants).
- Rejects symlinks and Windows junctions/reparse points (`os.lstat`, `FILE_ATTRIBUTE_REPARSE_POINT`, `os.O_NOFOLLOW`), non-regular files, paths resolving outside the root directory, case-insensitive path collisions, and file/directory name conflicts.
- Enforces the default 10 MB per-file, 50 MB total bundle, and 500-file limits, encoding valid UTF-8 text files as `content` and binary files as `content_base64`.

**Replay safety:** After a runner restart (`conversation.replayed`), `create_site`, `update_site` (when publishing files), and `publish_site_directory` refuse to auto-replay and return an error instructing the agent to inspect current state with `list_sites` / `get_site` first. `delete_site` treats `404` during replay as an idempotent success.

## Tsuchi storage and backups

Sites metadata (`sites`), immutable version manifests (`site_versions`, default retention 20 versions while always keeping `current_version_id`), and synced key-value state (`site_state`) live in Tsuchi SQLite, with static files staged atomically under `<data_dir>/sites/{site_id}/versions/{version_id}/`. All Sites data and retained version bundles are included in agent export ZIPs and full Tsuchi store backups. See [Tsuchi Sites storage](../tsuchi/sites.md) for the schema, limits, and integrity checks.
