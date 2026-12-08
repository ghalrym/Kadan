import {
  KADAN_SITE_BRIDGE_CHANNEL,
  createSiteSession,
  siteStateBaseUrl,
  type SiteSessionRequest,
  type SiteSessionResponse,
  type SiteStateEntry,
  type SiteStateKeyDeleteResult,
  type SiteStateSnapshot,
} from "./sites.ts";

export interface FrameWindowLike {
  postMessage(message: unknown, targetOrigin: string): void;
}

export interface MessageEventLike {
  source: unknown;
  data: unknown;
}

export interface WindowEventTargetLike {
  addEventListener(type: string, listener: (event: MessageEventLike) => void): void;
  removeEventListener(type: string, listener: (event: MessageEventLike) => void): void;
  dispatchEvent?: (event: Event) => boolean;
}

export interface DocumentVisibilityLike {
  visibilityState?: string;
  addEventListener(type: string, listener: () => void): void;
  removeEventListener(type: string, listener: () => void): void;
}

export interface EventSourceLike {
  addEventListener(type: string, listener: (event: { data: string }) => void): void;
  onerror: ((event?: unknown) => void) | null;
  close(): void;
}

export interface SiteBridgeOptions {
  siteId: string;
  agentKey?: string;
  versionId?: string | null;
  initialExpiresIn: number;
  getFrameWindow: () => FrameWindowLike | null;
  onSessionRefreshed?: (session: SiteSessionResponse, expiredBeforeRefresh: boolean) => void;
  onAuthRequired?: () => void;
  stateBaseUrl?: string;
  fetchImpl?: typeof fetch;
  eventSourceFactory?: (url: string) => EventSourceLike;
  windowTarget?: WindowEventTargetLike | null;
  documentTarget?: DocumentVisibilityLike | null;
  now?: () => number;
  setTimeoutFn?: typeof setTimeout;
  clearTimeoutFn?: typeof clearTimeout;
  setIntervalFn?: typeof setInterval;
  clearIntervalFn?: typeof clearInterval;
  refreshSession?: (
    siteId: string,
    options?: SiteSessionRequest,
    agentKey?: string,
  ) => Promise<SiteSessionResponse>;
  pollIntervalMs?: number;
}

export interface SiteBridgeController {
  handleMessage(event: MessageEventLike): Promise<void>;
  refreshNow(reloadIfExpired?: boolean): Promise<void>;
  destroy(): void;
}

const DEFAULT_POLL_MS = 5000;
const MIN_REFRESH_SECONDS = 30;
const RETRY_REFRESH_SECONDS = 60;
const VISIBILITY_REFRESH_WINDOW_MS = 60_000;
const EXPIRY_SKEW_MS = 5000;

/**
 * Trusted parent-window bridge for a sandboxed Kadan Site iframe.
 *
 * Implements the exact `kadan:site-state:v1` protocol injected into site HTML by
 * `services/kadan/kadan/api/sites.py`, forwarding operations strictly for the
 * active `siteId`, pushing live SSE/polling state revisions, and refreshing
 * short-lived sessions before expiry.
 */
export function createSiteBridge(options: SiteBridgeOptions): SiteBridgeController {
  const {
    siteId,
    agentKey,
    versionId = null,
    getFrameWindow,
    onSessionRefreshed,
    onAuthRequired,
    pollIntervalMs = DEFAULT_POLL_MS,
  } = options;

  const stateBase = options.stateBaseUrl ?? siteStateBaseUrl(siteId, agentKey);
  const fetchFn = options.fetchImpl ?? ((...args: Parameters<typeof fetch>) => fetch(...args));
  const nowFn = options.now ?? (() => Date.now());
  const scheduleTimeout =
    options.setTimeoutFn ?? ((cb: () => void, ms: number) => setTimeout(cb, ms));
  const cancelTimeout =
    options.clearTimeoutFn ?? ((id: ReturnType<typeof setTimeout>) => clearTimeout(id));
  const scheduleInterval =
    options.setIntervalFn ?? ((cb: () => void, ms: number) => setInterval(cb, ms));
  const cancelInterval =
    options.clearIntervalFn ?? ((id: ReturnType<typeof setInterval>) => clearInterval(id));
  const requestSession =
    options.refreshSession ??
    ((id: string, req?: SiteSessionRequest, key?: string) => createSiteSession(id, req, key));

  const winTarget: WindowEventTargetLike | null =
    options.windowTarget !== undefined
      ? options.windowTarget
      : typeof window !== "undefined"
        ? (window as unknown as WindowEventTargetLike)
        : null;
  const docTarget: DocumentVisibilityLike | null =
    options.documentTarget !== undefined
      ? options.documentTarget
      : typeof document !== "undefined"
        ? (document as unknown as DocumentVisibilityLike)
        : null;

  const makeEventSource =
    options.eventSourceFactory ??
    (typeof EventSource === "function"
      ? (url: string) => new EventSource(url, { withCredentials: true }) as unknown as EventSourceLike
      : null);

  let destroyed = false;
  let lastRevision = -1;
  let eventSource: EventSourceLike | null = null;
  let pollTimer: ReturnType<typeof setInterval> | null = null;
  let refreshTimer: ReturnType<typeof setTimeout> | null = null;
  let tokenExpiresAt = nowFn() + Math.max(MIN_REFRESH_SECONDS, options.initialExpiresIn) * 1000;

  function postToFrame(payload: Record<string, unknown>) {
    if (destroyed) return;
    const frameWindow = getFrameWindow();
    if (!frameWindow) return;
    frameWindow.postMessage(payload, "*");
  }

  function emitStateSnapshot(snapshot: SiteStateSnapshot | null | undefined, force = false) {
    if (destroyed || !snapshot || typeof snapshot !== "object") return;
    const rev = typeof snapshot.revision === "number" ? snapshot.revision : 0;
    if (!force && rev === lastRevision) return;
    lastRevision = rev;
    postToFrame({
      channel: KADAN_SITE_BRIDGE_CHANNEL,
      kind: "event",
      event: "state",
      values: snapshot.values || {},
      revision: rev,
      updated_at: snapshot.updated_at || null,
    });
  }

  function notifyAuthRequired() {
    onAuthRequired?.();
    if (typeof window !== "undefined" && typeof CustomEvent === "function") {
      window.dispatchEvent(new CustomEvent("kadan:auth-required"));
    }
  }

  async function apiFetch(url: string, init?: RequestInit): Promise<Response> {
    const res = await fetchFn(url, { credentials: "same-origin", ...init });
    if (res.status === 401) {
      notifyAuthRequired();
      const err = new Error("Sign in required.") as Error & { code?: string };
      err.code = "auth_required";
      throw err;
    }
    return res;
  }

  async function readErrorMessage(res: Response, fallback: string): Promise<{ message: string; code?: string }> {
    try {
      const body = (await res.json()) as { detail?: unknown; code?: unknown };
      return {
        message: typeof body.detail === "string" && body.detail ? body.detail : fallback,
        code: typeof body.code === "string" ? body.code : undefined,
      };
    } catch {
      return { message: fallback };
    }
  }

  async function fetchSnapshot(): Promise<SiteStateSnapshot> {
    const res = await apiFetch(stateBase, { method: "GET" });
    if (!res.ok) {
      const info = await readErrorMessage(res, "Could not load site state.");
      const err = new Error(info.message) as Error & { code?: string };
      if (info.code) err.code = info.code;
      throw err;
    }
    const snap = (await res.json()) as SiteStateSnapshot;
    emitStateSnapshot(snap);
    return snap;
  }

  function stopPolling() {
    if (pollTimer !== null) {
      cancelInterval(pollTimer);
      pollTimer = null;
    }
  }

  function startPolling() {
    if (destroyed || pollTimer !== null) return;
    pollTimer = scheduleInterval(() => {
      if (destroyed) return;
      if (docTarget?.visibilityState === "hidden") return;
      void fetchSnapshot().catch(() => {});
    }, pollIntervalMs);
  }

  function connectEvents() {
    if (destroyed) return;
    if (!makeEventSource) {
      startPolling();
      return;
    }
    if (eventSource) {
      eventSource.close();
      eventSource = null;
    }
    const url = `${stateBase}/events${lastRevision >= 0 ? `?since_revision=${lastRevision}` : ""}`;
    try {
      const es = makeEventSource(url);
      eventSource = es;
      es.addEventListener("state", (ev) => {
        if (destroyed) return;
        stopPolling();
        try {
          emitStateSnapshot(JSON.parse(ev.data) as SiteStateSnapshot);
        } catch {
          // Ignore malformed event frames.
        }
      });
      es.onerror = () => {
        if (!destroyed) startPolling();
      };
    } catch {
      startPolling();
    }
  }

  function scheduleSessionRefresh(expiresInSeconds: number) {
    if (destroyed) return;
    if (refreshTimer !== null) {
      cancelTimeout(refreshTimer);
      refreshTimer = null;
    }
    const delayMs =
      Math.max(MIN_REFRESH_SECONDS, Math.floor(expiresInSeconds * 0.75)) * 1000;
    refreshTimer = scheduleTimeout(() => {
      void refreshNow(false);
    }, delayMs);
  }

  async function refreshNow(reloadIfExpired = false): Promise<void> {
    if (destroyed) return;
    const expired = nowFn() >= tokenExpiresAt - EXPIRY_SKEW_MS;
    try {
      const session = await requestSession(
        siteId,
        versionId ? { version_id: versionId } : undefined,
        agentKey,
      );
      if (destroyed) return;
      const nextExpiresIn =
        typeof session.expires_in === "number" && session.expires_in > 0
          ? session.expires_in
          : options.initialExpiresIn;
      tokenExpiresAt = nowFn() + nextExpiresIn * 1000;
      onSessionRefreshed?.(session, reloadIfExpired && expired);
      scheduleSessionRefresh(nextExpiresIn);
    } catch (err) {
      if (destroyed) return;
      const status =
        typeof err === "object" && err !== null && "status" in err
          ? (err as { status?: unknown }).status
          : undefined;
      if (status === 401) {
        notifyAuthRequired();
        return;
      }
      scheduleSessionRefresh(RETRY_REFRESH_SECONDS);
    }
  }

  async function handleMessage(event: MessageEventLike): Promise<void> {
    if (destroyed) return;
    const frameWindow = getFrameWindow();
    if (!frameWindow || event.source !== frameWindow) return;

    const raw = event.data;
    if (!raw || typeof raw !== "object") return;
    const msg = raw as Record<string, unknown>;
    if (msg.channel !== KADAN_SITE_BRIDGE_CHANNEL || msg.kind !== "request") return;
    const id = msg.id;
    if (typeof id !== "string" || !id) return;

    try {
      if (msg.op === "get") {
        if (typeof msg.key !== "string" || !msg.key) {
          throw new Error("Invalid key.");
        }
        const res = await apiFetch(`${stateBase}/${encodeURIComponent(msg.key)}`, {
          method: "GET",
        });
        if (res.status === 404) {
          postToFrame({
            channel: KADAN_SITE_BRIDGE_CHANNEL,
            kind: "response",
            id,
            ok: true,
            result: null,
          });
          return;
        }
        if (!res.ok) {
          const info = await readErrorMessage(res, "Failed to read state key.");
          const err = new Error(info.message) as Error & { code?: string };
          if (info.code) err.code = info.code;
          throw err;
        }
        const entry = (await res.json()) as SiteStateEntry;
        postToFrame({
          channel: KADAN_SITE_BRIDGE_CHANNEL,
          kind: "response",
          id,
          ok: true,
          result: entry.value,
          revision: entry.revision,
        });
        return;
      }

      if (msg.op === "getAll") {
        const snap = await fetchSnapshot();
        postToFrame({
          channel: KADAN_SITE_BRIDGE_CHANNEL,
          kind: "response",
          id,
          ok: true,
          result: snap.values || {},
          revision: snap.revision,
        });
        return;
      }

      if (msg.op === "set") {
        if (typeof msg.key !== "string" || !msg.key) {
          throw new Error("Invalid key.");
        }
        const putRes = await apiFetch(`${stateBase}/${encodeURIComponent(msg.key)}`, {
          method: "PUT",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ value: msg.value }),
        });
        if (!putRes.ok) {
          const info = await readErrorMessage(putRes, "Failed to save state key.");
          const err = new Error(info.message) as Error & { code?: string };
          if (info.code) err.code = info.code;
          throw err;
        }
        const saved = (await putRes.json()) as SiteStateEntry;
        postToFrame({
          channel: KADAN_SITE_BRIDGE_CHANNEL,
          kind: "response",
          id,
          ok: true,
          result: saved.value,
          revision: saved.revision,
        });
        void fetchSnapshot().catch(() => {});
        return;
      }

      if (msg.op === "patch") {
        if (!msg.partial || typeof msg.partial !== "object" || Array.isArray(msg.partial)) {
          throw new Error("Invalid patch payload.");
        }
        const patchRes = await apiFetch(stateBase, {
          method: "PATCH",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ values: msg.partial }),
        });
        if (!patchRes.ok) {
          const info = await readErrorMessage(patchRes, "Failed to update site state.");
          const err = new Error(info.message) as Error & { code?: string };
          if (info.code) err.code = info.code;
          throw err;
        }
        const patched = (await patchRes.json()) as SiteStateSnapshot;
        emitStateSnapshot(patched);
        postToFrame({
          channel: KADAN_SITE_BRIDGE_CHANNEL,
          kind: "response",
          id,
          ok: true,
          result: patched.values || {},
          revision: patched.revision,
        });
        return;
      }

      if (msg.op === "delete") {
        if (typeof msg.key !== "string" || !msg.key) {
          throw new Error("Invalid key.");
        }
        const delRes = await apiFetch(`${stateBase}/${encodeURIComponent(msg.key)}`, {
          method: "DELETE",
        });
        if (!delRes.ok) {
          const info = await readErrorMessage(delRes, "Failed to delete state key.");
          const err = new Error(info.message) as Error & { code?: string };
          if (info.code) err.code = info.code;
          throw err;
        }
        const deleted = (await delRes.json()) as SiteStateKeyDeleteResult;
        postToFrame({
          channel: KADAN_SITE_BRIDGE_CHANNEL,
          kind: "response",
          id,
          ok: true,
          result: Boolean(deleted.deleted),
          revision: deleted.revision,
        });
        void fetchSnapshot().catch(() => {});
        return;
      }

      if (msg.op === "subscribe") {
        const current = await fetchSnapshot();
        emitStateSnapshot(current, true);
        if (!eventSource) connectEvents();
        postToFrame({
          channel: KADAN_SITE_BRIDGE_CHANNEL,
          kind: "response",
          id,
          ok: true,
          result: current.values || {},
          revision: current.revision,
        });
        return;
      }

      throw new Error("Unsupported site state operation.");
    } catch (err) {
      const errorObj = err as Error & { code?: string };
      const payload: Record<string, unknown> = {
        channel: KADAN_SITE_BRIDGE_CHANNEL,
        kind: "response",
        id,
        ok: false,
        error: errorObj?.message ? String(errorObj.message) : "Site state request failed.",
      };
      if (typeof errorObj?.code === "string") {
        payload.code = errorObj.code;
      }
      postToFrame(payload);
    }
  }

  const onMessage = (event: MessageEventLike) => {
    void handleMessage(event);
  };
  const onVisibilityChange = () => {
    if (destroyed) return;
    if (
      docTarget?.visibilityState === "visible" &&
      nowFn() >= tokenExpiresAt - VISIBILITY_REFRESH_WINDOW_MS
    ) {
      void refreshNow(true);
    }
  };

  winTarget?.addEventListener("message", onMessage);
  docTarget?.addEventListener("visibilitychange", onVisibilityChange);
  connectEvents();
  scheduleSessionRefresh(options.initialExpiresIn);

  return {
    handleMessage,
    refreshNow,
    destroy() {
      if (destroyed) return;
      destroyed = true;
      winTarget?.removeEventListener("message", onMessage);
      docTarget?.removeEventListener("visibilitychange", onVisibilityChange);
      if (eventSource) {
        eventSource.close();
        eventSource = null;
      }
      stopPolling();
      if (refreshTimer !== null) {
        cancelTimeout(refreshTimer);
        refreshTimer = null;
      }
    },
  };
}
