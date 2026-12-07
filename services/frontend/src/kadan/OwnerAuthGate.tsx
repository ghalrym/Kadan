import { useCallback, useEffect, useMemo, useRef, useState, type ReactNode } from "react";
import { ApiError } from "./api";
import {
  AUTH_CHANGED_EVENT,
  AUTH_REQUIRED_EVENT,
  getAuthStatus,
  type OwnerAuthStatus,
} from "./auth";
import {
  canManageConnections,
  consumePendingMobilePairUri,
  getDesktopConnection,
  isDesktopApp,
  isMobileApp,
  parseKadanPairUri,
  redeemMobilePairing,
  type DesktopConnectionStatus,
  type DesktopServerState,
} from "./desktop";
import OwnerSignIn from "./OwnerSignIn";
import { ServerConnectionContext, type ServerConnectionInfo } from "./serverConnection";

type GateState =
  | { kind: "loading" }
  | { kind: "pair"; detail: string }
  | { kind: "connecting"; detail: string; activeHost?: string }
  | { kind: "ready"; status: OwnerAuthStatus; connection: DesktopConnectionStatus | null }
  | {
      kind: "offline";
      serverState: Exclude<DesktopServerState, "connected">;
      detail: string;
      connection: DesktopConnectionStatus | null;
      authStatus?: OwnerAuthStatus;
    };

export default function OwnerAuthGate({ children }: { children: ReactNode }) {
  const desktopMode = isDesktopApp();
  const mobileMode = typeof isMobileApp === "function" && isMobileApp();
  const managesConnections =
    desktopMode || (typeof canManageConnections === "function" && canManageConnections());
  const [state, setState] = useState<GateState>({ kind: "loading" });
  const checkRevision = useRef(0);
  const enteredApp = useRef(false);
  const forceSignIn = useRef(false);
  const lastConnectionKey = useRef<string | null>(null);

  const checkAuth = useCallback(async () => {
    const rev = ++checkRevision.current;
    if (mobileMode && typeof consumePendingMobilePairUri === "function") {
      const pendingUri = await consumePendingMobilePairUri();
      if (rev !== checkRevision.current) return;
      const parsed = pendingUri ? parseKadanPairUri(pendingUri) : null;
      if (parsed) {
        try {
          const paired = await redeemMobilePairing(parsed);
          if (rev !== checkRevision.current) return;
          const connection = await getDesktopConnection();
          enteredApp.current = true;
          forceSignIn.current = false;
          setState({ kind: "ready", status: paired, connection });
          return;
        } catch (err) {
          if (rev !== checkRevision.current) return;
          setState({ kind: "pair", detail: (err as Error).message || "" });
          return;
        }
      }
    }
    const connection = managesConnections ? await getDesktopConnection() : null;
    if (rev !== checkRevision.current) return;

    if (mobileMode && (!connection || !connection.active_host.trim())) {
      enteredApp.current = false;
      setState({ kind: "pair", detail: "" });
      return;
    }

    const connectionKey = connection ? `${connection.mode}:${connection.active_host}` : null;
    if (
      connectionKey !== null &&
      lastConnectionKey.current !== null &&
      lastConnectionKey.current !== connectionKey
    ) {
      enteredApp.current = false;
      forceSignIn.current = true;
    }
    if (connectionKey !== null) {
      lastConnectionKey.current = connectionKey;
    }

    if (desktopMode && connection?.server_state === "disconnected") {
      enteredApp.current = true;
      forceSignIn.current = false;
      setState({
        kind: "offline",
        serverState: "disconnected",
        detail: connection.detail || "",
        connection,
      });
      return;
    }

    if (mobileMode && connection?.server_state === "disconnected") {
      setState({
        kind: "connecting",
        detail: connection.detail || "",
        activeHost: connection.active_host,
      });
      return;
    }

    try {
      const status = await getAuthStatus();
      if (rev !== checkRevision.current) return;
      if (status.authenticated) {
        enteredApp.current = true;
        forceSignIn.current = false;
        setState({ kind: "ready", status, connection });
        return;
      }
      if (desktopMode && enteredApp.current && !forceSignIn.current) {
        setState({
          kind: "offline",
          serverState: "auth_required",
          detail: connection?.detail || "",
          connection,
          authStatus: status,
        });
        return;
      }
      setState({ kind: "ready", status, connection });
    } catch (err) {
      if (rev !== checkRevision.current) return;
      if (err instanceof ApiError && err.status === 404) {
        // Older backend without owner auth endpoint: do not block the UI.
        enteredApp.current = true;
        setState({
          kind: "ready",
          status: {
            configured: false,
            authenticated: true,
            is_local: true,
            can_setup: false,
            session_id: null,
            password_updated_at: null,
          },
          connection,
        });
        return;
      }
      const detail = (err as Error).message || connection?.detail || "";
      if (desktopMode) {
        enteredApp.current = true;
        forceSignIn.current = false;
        setState({
          kind: "offline",
          serverState: "disconnected",
          detail,
          connection,
        });
        return;
      }
      setState({
        kind: "connecting",
        detail,
        activeHost: connection?.active_host,
      });
    }
  }, [desktopMode, mobileMode, managesConnections]);

  useEffect(() => {
    void checkAuth();
  }, [checkAuth]);

  useEffect(() => {
    if (state.kind !== "connecting") return;
    const timer = setTimeout(() => {
      void checkAuth();
    }, mobileMode ? 4000 : 1500);
    return () => clearTimeout(timer);
  }, [state, checkAuth, mobileMode]);

  // Desktop offline mode: watch for Kadan to start or reconnect in the background.
  useEffect(() => {
    if (!desktopMode || state.kind !== "offline") return;
    const timer = setInterval(() => {
      void checkAuth();
    }, 5000);
    return () => clearInterval(timer);
  }, [desktopMode, state.kind, checkAuth]);

  // Desktop connected mode: detect if Kadan stops or disconnects so the UI updates promptly.
  useEffect(() => {
    if (!desktopMode || state.kind !== "ready" || !state.status.authenticated) return;
    const timer = setInterval(() => {
      void getDesktopConnection().then((connection) => {
        if (!connection || connection.server_state === "connected") return;
        void checkAuth();
      });
    }, 10000);
    return () => clearInterval(timer);
  }, [desktopMode, state, checkAuth]);

  // Waiting for a Kadan password to be created on the other computer: check by itself.
  const waitingForPassword =
    state.kind === "ready" && !state.status.authenticated && !state.status.configured;
  useEffect(() => {
    if (!waitingForPassword) return;
    const timer = setInterval(() => {
      void checkAuth();
    }, 4000);
    return () => clearInterval(timer);
  }, [waitingForPassword, checkAuth]);

  useEffect(() => {
    if (typeof window === "undefined" || !window.visualViewport) return;
    const vv = window.visualViewport;
    let rafId = 0;
    const syncViewport = () => {
      const root = typeof document !== "undefined" ? document.documentElement : null;
      if (root?.style) {
        root.style.setProperty("--visual-vh", `${Math.round(vv.height)}px`);
        root.style.setProperty("--visual-top", `${Math.max(0, Math.round(vv.offsetTop))}px`);
      }
      const keyboardOpen = window.innerHeight - vv.height > 120;
      root?.classList?.toggle?.("is-keyboard-open", keyboardOpen);
      if (typeof window.scrollTo === "function" && (window.scrollY !== 0 || window.scrollX !== 0)) {
        window.scrollTo(0, 0);
      }
    };
    const scheduleSync = () => {
      syncViewport();
      if (typeof requestAnimationFrame === "function") {
        cancelAnimationFrame(rafId);
        rafId = requestAnimationFrame(syncViewport);
      }
    };
    syncViewport();
    vv.addEventListener?.("resize", scheduleSync);
    vv.addEventListener?.("scroll", scheduleSync);
    window.addEventListener?.("scroll", scheduleSync, { passive: true });
    return () => {
      if (typeof cancelAnimationFrame === "function") cancelAnimationFrame(rafId);
      vv.removeEventListener?.("resize", scheduleSync);
      vv.removeEventListener?.("scroll", scheduleSync);
      window.removeEventListener?.("scroll", scheduleSync);
      const root = typeof document !== "undefined" ? document.documentElement : null;
      root?.classList?.remove?.("is-keyboard-open");
      root?.style?.removeProperty?.("--visual-vh");
      root?.style?.removeProperty?.("--visual-top");
    };
  }, []);

  useEffect(() => {
    const onAuthEvent = () => {
      void checkAuth();
    };
    window.addEventListener(AUTH_REQUIRED_EVENT, onAuthEvent);
    window.addEventListener(AUTH_CHANGED_EVENT, onAuthEvent);
    window.addEventListener("kadan:pair-uri", onAuthEvent);
    return () => {
      window.removeEventListener(AUTH_REQUIRED_EVENT, onAuthEvent);
      window.removeEventListener(AUTH_CHANGED_EVENT, onAuthEvent);
      window.removeEventListener("kadan:pair-uri", onAuthEvent);
    };
  }, [checkAuth]);

  const openSignIn = useCallback(() => {
    forceSignIn.current = true;
    void checkAuth();
  }, [checkAuth]);

  const continueOffline = useCallback(() => {
    enteredApp.current = true;
    forceSignIn.current = false;
    setState((current) => {
      if (current.kind === "ready") {
        return {
          kind: "offline",
          serverState: "auth_required",
          detail: current.connection?.detail || "",
          connection: current.connection,
          authStatus: current.status,
        };
      }
      return {
        kind: "offline",
        serverState: "disconnected",
        detail: current.kind === "connecting" ? current.detail : "",
        connection: null,
      };
    });
  }, []);

  const connectionInfo = useMemo<ServerConnectionInfo>(() => {
    if (state.kind === "offline") {
      return {
        state: state.serverState,
        detail: state.detail,
        mode: state.connection?.mode ?? null,
        activeHost: state.connection?.active_host ?? "",
        workLocalReady: state.connection?.work_local_ready ?? true,
        dirtySyncPending: state.connection?.dirty_sync_pending ?? false,
        machineId: state.connection?.machine_id,
        localAgentEnabled: state.connection?.local_agent_enabled,
        localAgentReady: state.connection?.local_agent_ready,
        retry: () => void checkAuth(),
        openSignIn,
      };
    }
    const conn = state.kind === "ready" ? state.connection : null;
    return {
      state: "connected",
      detail: conn?.detail ?? "",
      mode: conn?.mode ?? null,
      activeHost: conn?.active_host ?? "",
      workLocalReady: conn?.work_local_ready ?? false,
      dirtySyncPending: conn?.dirty_sync_pending ?? false,
      machineId: conn?.machine_id,
      localAgentEnabled: conn?.local_agent_enabled,
      localAgentReady: conn?.local_agent_ready,
      retry: () => void checkAuth(),
      openSignIn,
    };
  }, [state, checkAuth, openSignIn]);

  if (state.kind === "loading") {
    return null;
  }

  if (state.kind === "pair") {
    return (
      <OwnerSignIn
        mode="pair"
        detail={state.detail}
        onAuthenticated={(status) => {
          enteredApp.current = true;
          forceSignIn.current = false;
          setState({ kind: "ready", status, connection: null });
          void checkAuth();
        }}
        onRetry={() => void checkAuth()}
      />
    );
  }

  if (state.kind === "connecting") {
    return (
      <OwnerSignIn
        mode="connecting"
        detail={state.detail}
        activeHost={state.activeHost}
        onAuthenticated={(status) => {
          enteredApp.current = true;
          forceSignIn.current = false;
          setState({ kind: "ready", status, connection: null });
        }}
        onRetry={() => void checkAuth()}
        onContinueOffline={desktopMode ? continueOffline : undefined}
      />
    );
  }

  if (state.kind === "ready" && !state.status.authenticated) {
    return (
      <OwnerSignIn
        mode={state.status.configured ? "signin" : "not_configured"}
        onAuthenticated={(status) => {
          enteredApp.current = true;
          forceSignIn.current = false;
          setState({ kind: "ready", status, connection: state.connection });
        }}
        onRetry={() => void checkAuth()}
        onContinueOffline={desktopMode ? continueOffline : undefined}
      />
    );
  }

  const sessionKey = desktopMode
    ? "desktop"
    : state.kind === "ready"
      ? state.status.is_local
        ? "local"
        : state.status.session_id || "remote"
      : "desktop";

  return (
    <ServerConnectionContext.Provider value={connectionInfo}>
      <div key={sessionKey} className="owner-auth-shell">{children}</div>
    </ServerConnectionContext.Provider>
  );
}
