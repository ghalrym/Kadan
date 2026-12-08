# Owner authentication for remote access

See [Security and remote access](../../user-expectations/security.md) for the user-facing expectations, and [Guided Tailscale and Funnel setup](tailscale.md) for how Kadan manages Tailscale Serve and Funnel on the host computer.

In the UI the owner password is called the **Kadan password**. It is created, changed, and removed (**Turn off access from other devices**) in **Settings → Access from other devices**, where signed-in sessions are listed by device name and last activity; the client metadata that sessions store is not shown there.

## Trust boundary (local vs remote)

The Combined API (`services/api/combined/owner_auth.py`) wraps all mounted services (`/kadan`, `/tsuchi`, `/hikari`) in `OwnerAuthMiddleware` for both HTTP and WebSocket connections:

1. **Trusted local requests** pass without an owner session:
   - Requests carrying a valid `X-Kadan-Local-Token` matching `KADAN_LOCAL_AUTH_TOKEN` (generated per launch by `apps/kadan/src-tauri/src/supervisor.rs` and shared with the Combined API, `kadan.runner`, local `WorkSidecar`, and `proxy.rs` in `Host` mode only).
   - Direct loopback requests (`127.0.0.1` / `::1`) with a loopback `Host` header (`localhost`, `127.0.0.1`, `::1`) and **no** reverse-proxy forwarding headers (`X-Forwarded-For`, `X-Forwarded-Host`, `X-Forwarded-Proto`, `Forwarded`, `X-Real-IP`, `CF-Connecting-IP`, `Tailscale-User-*`, `Tailscale-Funnel-Request`).
   - Any request arriving through a local reverse proxy or Tailscale Funnel carries forwarding headers and/or a non-loopback `Host` header, so it is always classified as **remote**. Requests carrying `Tailscale-Funnel-Request` are never trusted as local even if `X-Kadan-Local-Token` is present.
2. **Public Tailscale Funnel surface isolation:**
   - When `Tailscale-Funnel-Request` is truthy (e.g., `?1`), `OwnerAuthMiddleware` (and `_wrap_frontend_spa` in `services/api/combined/mounting.py`) restricts traffic to an explicit HTTP-only allowlist for Group Chat MCP and OAuth 2.1:
     - `GET`/`HEAD` discovery metadata: `/.well-known/oauth-protected-resource*`, `/.well-known/oauth-authorization-server*`, `/.well-known/openid-configuration*`, `/kadan/.well-known/*`, `/kadan/api/group-chat/oauth/.well-known/*`.
     - `/kadan/mcp/group-chat` (`GET`, `POST`, `DELETE`, `OPTIONS`).
     - `/kadan/api/group-chat/oauth/register` (`POST`), `/kadan/api/group-chat/oauth/token` (`POST`), `/kadan/api/group-chat/oauth/authorize` (`GET`, `POST`).
     - `/kadan/api/auth/login-form` (`POST` only, where `routes/auth.py` additionally enforces CSRF and restricts `next` strictly to `/kadan/api/group-chat/oauth/authorize`).
     - `/kadan/api/mcp/events/{subscription_id}` (`POST` only, strict UUID segment; authenticated strictly via Standard Webhooks HMAC-SHA256 signature against the stored subscription signing secret).
   - All other HTTP routes (including `/`, `/server`, `/assets/*`, `/sites/*`, `/kadan/sites/*`, `/kadan/api/sites/*`, health probes, `/kadan/api/auth/login`, `/kadan/api/auth/work-device-token`, `/kadan/api/work/*`, `/kadan/api/agents*`, `/tsuchi/*`, `/hikari/*`) return HTTP `404` (`Cache-Control: no-store`), and all WebSocket upgrades (including `/hikari/v1/workers`) are closed with `4403`, even if an owner session cookie or local token is presented. External agents invoke Work tools through their authenticated Group Chat MCP connection.
   - Path normalization collapses repeated slashes (`//`) before prefix matching and rejects `..`, `\`, and NUL bytes with `400` (`4400` on WebSockets) to prevent traversal or double-slash bypasses. On Sites paths (`/sites/*`, `/kadan/sites/*`, `/kadan/api/sites/*`), non-canonical double slashes (`//`) and `.`/`..` segments (raw or URL-decoded) are also rejected with `400` (`4400` on WebSockets).
3. **Remote requests (Tailnet / LAN)** must present a valid opaque owner session token (`kdn_own_...`) via either the `kadan_session` cookie or `Authorization: Bearer kdn_own_...`.
   - When no owner password is configured yet, remote requests receive HTTP `401` (`code: "auth_not_configured"`) or WebSocket close `4401`.
   - When configured without a valid session, remote requests receive HTTP `401` (`code: "auth_required"`) or WebSocket close `4401`.
4. **Exempt machine/discovery/public paths (non-Funnel remote traffic):**
   - Health probes: `/kadan/api/health`, `/tsuchi/api/health`, `/hikari/health`.
   - Owner auth entrypoints: `/kadan/api/auth/status`, `/kadan/api/auth/login`, `/kadan/api/auth/mobile-login`, `/kadan/api/auth/pair/redeem`, `/kadan/api/auth/login-form`, `/kadan/api/auth/logout`.
   - External MCP & OAuth endpoints (authenticated by their own OAuth/Bearer tokens or Standard Webhooks HMAC signatures): `/.well-known/oauth-*`, `/.well-known/openid-configuration`, `/kadan/.well-known/*`, `/kadan/api/group-chat/oauth/register`, `/kadan/api/group-chat/oauth/token`, exact `/kadan/mcp/group-chat`, and `/kadan/api/mcp/events/{subscription_id}`.
   - Sandboxed site content assets (`GET`/`HEAD /kadan/api/sites/content/{site_token}/{slug}/...`, non-Funnel only): opaque-origin site iframes do not send `SameSite=Lax` cookies, so Kadan validates the short-lived, session-bound `kdn_site_...` capability token and checks live Tsuchi owner-auth and session state on every request. See [Sites](sites.md#short-lived-session-bound-capability-tokens-kdn_site_).
   - Hikari worker WebSocket: `/hikari/v1/workers` (authenticated by `HIKARI_WORKER_TOKEN` inside Hikari).
   - Static frontend shell (`/`, `/server`, `/assets/*`) so the sign-in screen can render; all user data lives behind protected API routes.
5. **Group Chat OAuth consent (`/kadan/api/group-chat/oauth/authorize`):**
   - `GET` and `POST` delegate enforcement to Kadan's route handler (`services/kadan/kadan/api/routes/group_chat_oauth.py`), which checks `resolve_owner_auth(request)` and fail-closed CSRF (`validate_csrf_for_cookie_request(request, require_origin_or_fetch_metadata=True)`) before reading room data or issuing authorization codes.
   - Unauthenticated remote browsers receive an HTML owner sign-in form (`POST /kadan/api/auth/login-form`) with clickjacking and caching protections (`X-Frame-Options: DENY`, `Content-Security-Policy: frame-ancestors 'none'`, `Referrer-Policy: no-referrer`, `Cache-Control: no-store`) that sets the `kadan_session` cookie and redirects back to the exact authorize URL.
   - `require_owner_auth(request)` in `services/kadan/kadan/api/owner_auth.py` provides the reusable guard for Kadan routes.
6. **Private Sites shell delegation and redirect guard (`/sites/*`):**
   - `OwnerAuthMiddleware` includes `/sites` in its protected prefixes and delegates `GET`/`HEAD /sites/*` (non-Funnel only) to Kadan's `routes/sites.py` (forwarded from root by `_KadanRootForwardMiddleware`) so unauthenticated remote browsers receive a `303` redirect to `/?next=/sites/{slug}/...` instead of a raw JSON `401`.
   - As defense-in-depth against open redirects, `OwnerAuthMiddleware._guard_sites_redirect_send()` validates every `3xx` `Location` header (and any `next` query parameter) returned by `/sites/*` via `_is_safe_sites_redirect_location()` and `validate_sites_next_path()`, blocking non-relative targets, protocol-relative URLs, backslashes, traversal segments, control characters, or invalid slugs with `400` (`code: "invalid_redirect"`).
   - Logout, session revocation, password setup/change, and password removal immediately revoke the affected `kdn_site_...` capability tokens in Kadan's `SiteTokenStore`. See [Sites](sites.md).

## Persistence & cryptography

Owner credentials and sessions live in Tsuchi SQLite (`services/tsuchi/tsuchi/repository.py`):

- **`owner_auth` table (singleton `id = 1`):** stores `password_hash` formatted as `scrypt$16384$8$1$<salt_b64>$<dk_b64>` via stdlib `hashlib.scrypt` (`services/tsuchi/tsuchi/owner_passwords.py`), verified with `hmac.compare_digest`. Password hashes are never returned by any API endpoint.
- **`owner_sessions` table:** stores the SHA-256 digest of the opaque `kdn_own_...` token, client metadata, `revoked_at`, `kind` (`browser`, `work_device`, or `mobile_device`), and `machine_id` (a reference to `work_machines` for Work devices). `expires_at` is required for browser sessions (sliding 30-day TTL) and mobile device sessions (sliding 90-day TTL), and null for persistent Work device sessions. Tsuchi stores only the hash and omits it from public responses.

## Mobile device sessions and QR pairing

Native mobile apps (`apps/kadan/` built for iOS/Android) do not rely on cross-origin browser cookies or register as Work computers:

- **Password login (`POST /kadan/api/auth/mobile-login`):** Rate-limited with `OwnerLoginRateLimiter` and blocked (`404`) on public Tailscale Funnel. Verifies the owner password, creates a `kind="mobile_device"` session (90-day sliding TTL, labeled from `X-Kadan-Mobile-Platform`, e.g., `Kadan on iPhone` or `Kadan on Android`), and returns `{ token, session_id, ... }` with `Cache-Control: no-store`.
- **Single-use QR pairing (`POST /kadan/api/auth/pair` and `POST /kadan/api/auth/pair/redeem`):** An authenticated owner session on a computer with a configured password can request a short-lived (5-minute), single-use 192-bit pairing code stored only as its SHA-256 hash in `MobilePairingStore` (`services/kadan/kadan/api/owner_auth.py`). Both endpoints are blocked (`404`) on public Tailscale Funnel. `POST /kadan/api/auth/pair/redeem` is rate-limited, consumes the code atomically, and issues a `mobile_device` Bearer token. Changing the owner password (with `revoke_other_sessions=True`) or deleting the password clears all pending pairing codes and revokes all active mobile sessions immediately.

## Work device sessions

Connect-mode Kadan Desktop registers its computer and uses the owner session to call Kadan's `POST /api/auth/work-device-token` with its `machine_id`. The route issues a persistent bearer credential for that computer. The desktop stores the credential locally for the sidecar. The WebView uses its owner cookie for interactive requests.

On registration, heartbeat, offline, and command poll and result routes, `require_work_access` checks that a Work device bearer token's `machine_id` matches the computer in the request. The command poll checks access again before returning a command after a wait. The same guard prevents a Work device token from calling the token minting or computer administration handlers.

The owner-facing Kadan route `POST /api/work/machines/{machine_id}/revoke` calls Tsuchi's `DELETE /api/owner-auth/machines/{machine_id}/sessions` and disconnects pending folder commands. Tsuchi revokes the computer's active Work device sessions and marks it offline in the same transaction. Removing the owner password revokes every session. Changing it with `revoke_other_sessions` enabled (the default) revokes all Work device sessions as well as the other browser sessions. Both paths mark computers with revoked device sessions offline immediately. See [Desktop application](../desktop-apps.md#connected-work-computers) for client teardown and sign-in recovery.

## Cookies, CSRF, and rate limiting

- `kadan_session` cookies are set with `HttpOnly`, `SameSite=Lax`, `Path=/`, 30-day `Max-Age`, and `Secure` whenever the request arrives over HTTPS (`https` scheme or `X-Forwarded-Proto: https`).
- Cookie-authenticated state-changing HTTP requests (`POST`, `PUT`, `PATCH`, `DELETE`) and cookie-authenticated WebSocket upgrades verify `Sec-Fetch-Site != cross-site` and match `Origin`/`Referer` against the request's scheme and `Host`/`X-Forwarded-Host` (never against the untrusted `Origin` header).
- Failed owner login attempts (and remote password-change current-password failures) are rate-limited in memory per client IP (10 per 15 min) and globally (30 per 15 min) via `OwnerLoginRateLimiter`.

## Desktop app proxy (`apps/kadan/src-tauri/`)

- In `Host` mode, `ServerSupervisor` creates a per-launch random `KADAN_LOCAL_AUTH_TOKEN` passed to the Combined API, `kadan.runner`, and local `WorkSidecar`. `proxy.rs` attaches `X-Kadan-Local-Token` on HTTP, download, and WebSocket requests only in `Host` mode and strips any client-supplied `X-Kadan-Local-Token`.
- In `Connect` mode, `proxy.rs` never attaches `X-Kadan-Local-Token`. Because the Tauri WebView talks to the loopback proxy over `http://127.0.0.1:<port>` while the remote server may be `https://`, `proxy.rs`:
  - Rewrites `Origin` and `Referer` headers matching the loopback proxy's own origin to the upstream origin so CSRF checks pass without weakening third-party protection.
  - Strips the `Secure` attribute from relayed `Set-Cookie` headers over the local loopback hop so WebKitGTK and WebView2 persist `kadan_session` across reloads.
  - Forwards `Cookie` headers on WebSocket upgrades and downloads. The desktop observes the owner's `kadan_session` to register and mint a separate Work device credential for `WorkSidecar`.
