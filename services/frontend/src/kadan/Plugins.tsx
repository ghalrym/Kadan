import { useEffect, useRef, useState } from "react";
import { ArrowLeft, ArrowUpRight, LogOut, MoreHorizontal, Plus, RefreshCw, Search, Trash2 } from "lucide-react";
import { api } from "./api";
import ConfirmDialog from "./ConfirmDialog";
import PluginIcon from "./PluginIcon";
import { isRetryable, retryable } from "./problem";
import ProblemMessage from "./ProblemMessage";
import { Button, EmptyState, Loading, Notice, ScreenHeader, StatusPill } from "./ui";
import type { SettingsSectionId } from "./settings/sections";
import {
  builtinStatusLabel,
  builtinStatusTone,
  connectProblem,
  mainAction,
  recommendedPinned,
  showSearch,
  statusLabel,
  statusTone,
  T3_TOOL_GROUPS,
  toggleGroupTools,
  toolCount,
  toolSummary,
  usesRecommended,
  type BuiltinPlugin,
  type McpConnectResponse,
  type McpEventSubscription,
  type McpServer,
} from "./integrations";

interface Props {
  agentName: string;
  onOpenSettings?: (section: SettingsSectionId) => void;
}

/** What the plugin page has open: the catalog, an installed plugin, a built-in plugin, or a setup form. */
type Selection =
  | { name: "catalog" }
  | { name: "server"; id: string }
  | { name: "builtin"; slug: string }
  | { name: "setup"; preset: "t3_code" | "custom" };

const T3_DESCRIPTION = "Only if you use the T3 Code coding app: your agent can start work there, follow along, and answer its questions in chat.";
const CUSTOM_DESCRIPTION = "Have an app that offers a connection link? Paste it here so your agent can use that app.";
const LINK_PLACEHOLDER = "Paste the link the app gave you";
const FALLBACK_BUILTIN_PLUGINS: BuiltinPlugin[] = [
  {
    slug: "images",
    name: "Images",
    description: "Let your agent create images in chat and routines. Images run in the background and wake your agent automatically when ready.",
    model_requirement: "You must have the Images model downloaded in Settings › AI models to use this plugin.",
    enabled: false,
    supports_wake: true,
    model_state: "unavailable",
    model_download_state: null,
    model_message: null,
    tools: [
      {
        name: "generate_image",
        description: "Start background image generation and wake the agent on completion.",
        read_only: false,
        idempotent: false,
      },
      {
        name: "read_task_status",
        description: "Check status of recorded background generation work in this conversation.",
        read_only: true,
        idempotent: true,
      },
    ],
    version: null,
    updated_at: null,
  },
];

/** Close a popover on an outside click or Escape. */
function useDismiss(open: boolean, ref: React.RefObject<HTMLElement | null>, close: () => void) {
  useEffect(() => {
    if (!open) return;
    const outside = (event: PointerEvent) => { if (!ref.current?.contains(event.target as Node)) close(); };
    const escape = (event: KeyboardEvent) => { if (event.key === "Escape") close(); };
    document.addEventListener("pointerdown", outside);
    document.addEventListener("keydown", escape);
    return () => {
      document.removeEventListener("pointerdown", outside);
      document.removeEventListener("keydown", escape);
    };
  }, [open, ref, close]);
}

/** The **More** menu on a plugin page: the controls that are not the main action. */
function PluginMenu({ server, busy, showOpen, onRefresh, onSignOut, onRemove }: {
  server: McpServer;
  busy: boolean;
  showOpen: boolean;
  onRefresh: () => void;
  onSignOut: () => void;
  onRemove: () => void;
}) {
  const [open, setOpen] = useState(false);
  const box = useRef<HTMLDivElement>(null);
  useDismiss(open, box, () => setOpen(false));
  const pick = (action: () => void) => () => { setOpen(false); action(); };
  return (
    <div className="plugin-menu" ref={box}>
      <button type="button" aria-haspopup="menu" aria-expanded={open} disabled={busy} onClick={() => setOpen(!open)}>
        <MoreHorizontal size={16} aria-hidden="true" />
        More
      </button>
      {open && (
        <div className="menu" role="menu">
          {showOpen && server.app_url && (
            <a role="menuitem" className="menu-link" href={server.app_url} target="_blank" rel="noreferrer" onClick={() => setOpen(false)}>
              <ArrowUpRight size={14} />Open {server.name}
            </a>
          )}
          <button role="menuitem" onClick={pick(onRefresh)}><RefreshCw size={14} />Refresh tools</button>
          {server.has_credentials && (
            <button role="menuitem" onClick={pick(onSignOut)}><LogOut size={14} />Sign out</button>
          )}
          <hr />
          <button role="menuitem" className="danger" onClick={pick(onRemove)}><Trash2 size={14} />Remove</button>
        </div>
      )}
    </div>
  );
}

export default function Plugins({ agentName, onOpenSettings }: Props) {
  const active = useRef(true);
  const [servers, setServers] = useState<McpServer[]>([]);
  const [builtins, setBuiltins] = useState<BuiltinPlugin[]>(FALLBACK_BUILTIN_PLUGINS);
  const [loading, setLoading] = useState(true);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<unknown>("");
  const [notice, setNotice] = useState("");
  const [pendingAuthUrl, setPendingAuthUrl] = useState<string | null>(null);
  const [confirmRemove, setConfirmRemove] = useState<McpServer | null>(null);
  const [manualCallback, setManualCallback] = useState(false);
  const [callbackUrl, setCallbackUrl] = useState("");
  const [query, setQuery] = useState("");
  const [selection, setSelection] = useState<Selection>({ name: "catalog" });
  const [warning, setWarning] = useState("");
  const [working, setWorking] = useState("");

  function savePendingAuth(serverId: string, authorizeUrl: string, manual: boolean) {
    setPendingAuthUrl(authorizeUrl);
    setManualCallback(manual);
    setCallbackUrl("");
    try {
      sessionStorage.setItem(
        `kadan:mcp-pending-auth:${serverId}`,
        JSON.stringify({ authorizeUrl, manual }),
      );
    } catch {
      // Ignore storage errors.
    }
  }

  function clearPendingAuth(serverId?: string) {
    setPendingAuthUrl(null);
    setManualCallback(false);
    setCallbackUrl("");
    if (serverId) {
      try {
        sessionStorage.removeItem(`kadan:mcp-pending-auth:${serverId}`);
      } catch {
        // Ignore storage errors.
      }
    }
  }

  const [t3Url, setT3Url] = useState("");
  const [customName, setCustomName] = useState("");
  const [customUrl, setCustomUrl] = useState("");
  const [customAuth, setCustomAuth] = useState<"oauth" | "bearer" | "none">("oauth");
  const authLink = (auth: "oauth" | "bearer" | "none", label: string) => (
    <button type="button" className="text-link plugin-auth-link" disabled={busy}
      onClick={() => { setCustomAuth(auth); if (auth !== "bearer") setCustomToken(""); }}>{label}</button>
  );
  const [customToken, setCustomToken] = useState("");

  const t3Server = servers.find((s) => s.preset === "t3_code") ?? null;
  const selected = selection.name === "server" ? servers.find((s) => s.id === selection.id) ?? null : null;
  const selectedBuiltin = selection.name === "builtin" ? builtins.find((b) => b.slug === selection.slug) ?? null : null;

  async function refresh() {
    setLoading(true);
    try {
      const [list, builtinList] = await Promise.all([
        api<McpServer[]>("/mcp/servers"),
        api<BuiltinPlugin[]>("/mcp/builtin").catch(() => FALLBACK_BUILTIN_PLUGINS),
      ]);
      if (active.current) {
        setServers(list);
        setBuiltins(builtinList.length > 0 ? builtinList : FALLBACK_BUILTIN_PLUGINS);
        setError("");
      }
    } catch (e) {
      if (active.current) {
        setBuiltins((prev) => (prev.length > 0 ? prev : FALLBACK_BUILTIN_PLUGINS));
        setError(e);
      }
    } finally {
      if (active.current) setLoading(false);
    }
  }

  useEffect(() => {
    active.current = true;
    void refresh();
    const onMessage = (event: MessageEvent) => {
      if (event.origin !== window.location.origin) return;
      if (event.data?.type === "kadan:mcp-oauth") {
        setPendingAuthUrl(null);
        setManualCallback(false);
        setCallbackUrl("");
        if (event.data.ok) {
          setNotice("Connected.");
          setWarning("");
        } else {
          setNotice("");
          setWarning("Sign-in didn't finish.");
        }
        void refresh();
      }
    };
    window.addEventListener("message", onMessage);
    return () => {
      active.current = false;
      window.removeEventListener("message", onMessage);
    };
  }, []);

  useEffect(() => {
    if (selection.name !== "server") return;
    try {
      const raw = sessionStorage.getItem(`kadan:mcp-pending-auth:${selection.id}`);
      if (!raw) return;
      const saved = JSON.parse(raw) as { authorizeUrl?: string; manual?: boolean };
      if (typeof saved.authorizeUrl === "string" && saved.authorizeUrl) {
        setPendingAuthUrl(saved.authorizeUrl);
        setManualCallback(Boolean(saved.manual));
      }
    } catch {
      // Ignore invalid saved state.
    }
  }, [selection]);

  useEffect(() => {
    if (!pendingAuthUrl) return;
    const checkConnected = async () => {
      try {
        const list = await api<McpServer[]>("/mcp/servers");
        if (!active.current) return;
        setServers(list);
        const target = selection.name === "server" ? list.find((s) => s.id === selection.id) : null;
        if (target?.status === "connected") {
          clearPendingAuth(target.id);
          setNotice(`${target.name} is connected.`);
        }
      } catch {
        // Ignore transient poll errors while waiting for browser approval.
      }
    };
    const onFocus = () => {
      if (document.visibilityState !== "hidden") void checkConnected();
    };
    window.addEventListener("focus", onFocus);
    document.addEventListener("visibilitychange", onFocus);
    return () => {
      window.removeEventListener("focus", onFocus);
      document.removeEventListener("visibilitychange", onFocus);
    };
  }, [pendingAuthUrl, selection]);

  function open(next: Selection) {
    setSelection(next);
    setError("");
    setNotice("");
    setWarning("");
    setPendingAuthUrl(null);
    setManualCallback(false);
    setCallbackUrl("");
  }

  /** Run one plugin action, keeping its message visible and reloading the list afterwards. */
  async function run(action: () => Promise<string | void>, label = "") {
    if (busy) return;
    setBusy(true);
    setWorking(label);
    setError("");
    setNotice("");
    setWarning("");
    try {
      const message = await action();
      if (active.current && message) setNotice(message);
      await refresh();
    } catch (e) {
      if (active.current) setError(retryable(e, () => void run(action, label)));
    } finally {
      if (active.current) {
        setBusy(false);
        setWorking("");
      }
    }
  }

  async function connect(server: McpServer) {
    clearPendingAuth(server.id);
    const result = await api<McpConnectResponse>(`/mcp/servers/${server.id}/connect`, {}, "POST");
    if (result.authorize_url) {
      const manual = Boolean(result.manual_callback);
      savePendingAuth(server.id, result.authorize_url, manual);
      if (!manual) {
        window.open(result.authorize_url, "_blank", "noopener");
        return `Approve access to ${server.name} in the new browser tab, then come back here.`;
      }
      return `Finish connecting ${server.name} in two steps.`;
    }
    return `${result.server.name} is connected.`;
  }

  function finishManualCallback(event: React.FormEvent) {
    event.preventDefault();
    if (!callbackUrl.trim()) return;
    void run(async () => {
      const connected = await api<McpServer>(
        "/mcp/oauth/complete",
        { callback_url: callbackUrl.trim() },
        "POST",
      );
      if (!active.current) return;
      clearPendingAuth(connected.id);
      return `${connected.name} is connected.`;
    });
  }

  function addT3(event: React.FormEvent) {
    event.preventDefault();
    if (!t3Url.trim()) return;
    void run(async () => {
      const created = await api<McpServer>(
        "/mcp/servers",
        { name: "T3 Code", url: t3Url.trim(), preset: "t3_code", auth_type: "oauth" },
        "POST",
      );
      if (!active.current) return;
      setServers((prev) => [...prev.filter((s) => s.id !== created.id), created]);
      setT3Url("");
      setSelection({ name: "server", id: created.id });
      return connect(created);
    });
  }

  function addCustom(event: React.FormEvent) {
    event.preventDefault();
    if (!customName.trim() || !customUrl.trim()) return;
    void run(async () => {
      const created = await api<McpServer>(
        "/mcp/servers",
        {
          name: customName.trim(),
          url: customUrl.trim(),
          preset: "custom",
          auth_type: customAuth,
          bearer_token: customAuth === "bearer" ? customToken.trim() || null : null,
        },
        "POST",
      );
      if (!active.current) return;
      setServers((prev) => [...prev.filter((s) => s.id !== created.id), created]);
      setCustomName("");
      setCustomUrl("");
      setCustomToken("");
      setSelection({ name: "server", id: created.id });
      return connect(created);
    });
  }

  const update = (server: McpServer, change: Record<string, unknown>) =>
    api<McpServer>(`/mcp/servers/${server.id}`, { expected_version: server.version, ...change }, "PUT");

  const updateBuiltin = (plugin: BuiltinPlugin, enabled: boolean) =>
    api<BuiltinPlugin>(
      `/mcp/builtin/${encodeURIComponent(plugin.slug)}`,
      { enabled, ...(plugin.version !== null ? { expected_version: plugin.version } : {}) },
      "PUT",
    );

  const messages = (
    <>
      <ProblemMessage error={error} onRetry={isRetryable(error) ? undefined : () => void refresh()} retrying={busy || loading} />
      {notice && <Notice tone="success">{notice}</Notice>}
      {warning && (
        <Notice tone="warning" onDismiss={() => setWarning("")} actions={selected && (
          <Button disabled={busy} onClick={() => void run(() => connect(selected))}>Sign in again</Button>
        )}>{warning}</Notice>
      )}
      {pendingAuthUrl && !manualCallback && (
        <a className="text-link" href={pendingAuthUrl} target="_blank" rel="noreferrer">
          Open the sign-in page again <ArrowUpRight size={14} />
        </a>
      )}
      {pendingAuthUrl && manualCallback && (
        <form className="plugin-form" onSubmit={finishManualCallback}>
          <p>
            <strong>Step 1:</strong>{" "}
            <a className="text-link" href={pendingAuthUrl} target="_blank" rel="noreferrer">
              Open the sign-in page <ArrowUpRight size={14} />
            </a>{" "}
            and approve access.
          </p>
          <label>
            Step 2: Paste the address from that tab
            <input
              type="text"
              autoComplete="off"
              required
              placeholder="Paste the address"
              value={callbackUrl}
              disabled={busy}
              onChange={(e) => setCallbackUrl(e.target.value)}
            />
          </label>
          <p className="field-hint">
            After you approve, that page may show an error. That&apos;s fine. Copy the address at the top of it and paste it here.
          </p>
          <div className="form-actions">
            <Button variant="primary" type="submit" busy={busy} disabled={!callbackUrl.trim()}>Finish sign-in</Button>
          </div>
        </form>
      )}
    </>
  );
  const back = (
    <ScreenHeader
      leading={
        <button type="button" className="icon screen-back" aria-label="Back to plugins" title="Back to plugins"
          onClick={() => open({ name: "catalog" })}>
          <ArrowLeft size={18} aria-hidden="true" />
        </button>
      }
    >
      Plugins
    </ScreenHeader>
  );

  if (selection.name === "setup") {
    const t3 = selection.preset === "t3_code";
    return (
      <section className="page plugins-page" aria-labelledby="plugin-title">
        {back}
        <div className="page-inner narrow">
          <header className="plugin-hero">
            <PluginIcon preset={selection.preset} name={t3 ? "T3 Code" : ""} size={56} />
            <div>
              <h2 id="plugin-title">{t3 ? "T3 Code" : "Custom plugin"}</h2>
              <p>{t3 ? T3_DESCRIPTION : CUSTOM_DESCRIPTION}</p>
            </div>
          </header>
          {messages}
          {t3 ? (
            <form className="plugin-form" onSubmit={addT3}>
              <label>
                Link
                <input type="url" required autoFocus placeholder={LINK_PLACEHOLDER} value={t3Url}
                  disabled={busy} onChange={(e) => setT3Url(e.target.value)} />
              </label>
              <p className="field-hint">In T3 Code, open Settings → Environments and choose Copy MCP URL.</p>
              <div className="form-actions">
                <Button variant="primary" type="submit" busy={busy} busyLabel="Connecting…" disabled={!t3Url.trim()}>Connect T3 Code</Button>
              </div>
            </form>
          ) : (
            <form className="plugin-form" onSubmit={addCustom}>
              <label>
                Name
                <input type="text" required autoFocus placeholder="Linear, Home Assistant…" value={customName}
                  disabled={busy} onChange={(e) => setCustomName(e.target.value)} />
              </label>
              <label>
                Link
                <input type="url" required placeholder={LINK_PLACEHOLDER} value={customUrl}
                  disabled={busy} onChange={(e) => setCustomUrl(e.target.value)} />
              </label>
              {customAuth === "bearer" && (
                <label>
                  Access key
                  <input type="password" required autoComplete="off" value={customToken} disabled={busy}
                    onChange={(e) => setCustomToken(e.target.value)} />
                </label>
              )}
              {customAuth === "none" && <p className="field-hint">No sign-in needed.</p>}
              <p className="plugin-auth-links">
                {customAuth === "oauth" ? (
                  <>
                    {authLink("bearer", "I have an access key")}
                    {authLink("none", "No sign-in needed")}
                  </>
                ) : authLink("oauth", "Sign in with your browser instead")}
              </p>
              <div className="form-actions">
                <Button variant="primary" type="submit" busy={busy}
                  disabled={!customName.trim() || !customUrl.trim()}>Connect</Button>
              </div>
            </form>
          )}
        </div>
      </section>
    );
  }

  if (selection.name === "builtin") {
    if (!selectedBuiltin) {
      return (
        <section className="page plugins-page" aria-label="Plugin">
          {back}
          <div className="page-inner narrow">
            {messages}
            {loading ? <Loading>Loading plugin…</Loading> : <EmptyState>This plugin is unavailable.</EmptyState>}
          </div>
        </section>
      );
    }
    const plugin = selectedBuiltin;
    return (
      <section className="page plugins-page" aria-labelledby="plugin-title">
        {back}
        <div className="page-inner narrow">
          <header className="plugin-hero">
            <PluginIcon preset="builtin" slug={plugin.slug} name={plugin.name} size={56} />
            <div>
              <h2 id="plugin-title">{plugin.name}</h2>
              <p>{plugin.description}</p>
              <StatusPill tone={builtinStatusTone(plugin)}>{builtinStatusLabel(plugin)}</StatusPill>
            </div>
          </header>
          {messages}
          {plugin.model_requirement && (
            <Notice tone={plugin.model_state === "ready" ? "success" : "warning"}>
              {plugin.model_requirement}
              {plugin.model_state !== "ready" && plugin.model_message ? ` ${plugin.model_message}` : ""}
            </Notice>
          )}
          <div className="plugin-actions">
            <Button
              variant={plugin.enabled ? undefined : "primary"}
              disabled={busy}
              onClick={() => void run(async () => {
                await updateBuiltin(plugin, !plugin.enabled);
                return plugin.enabled
                  ? `${plugin.name} is off.`
                  : `${plugin.name} is on for ${agentName}.`;
              })}
            >
              {plugin.enabled ? "Turn off" : "Turn on"}
            </Button>
            {plugin.model_requirement && (
              onOpenSettings ? (
                <Button onClick={() => onOpenSettings("ai-models")}>Open AI models</Button>
              ) : (
                <a className="button" href="/server/models">
                  Open AI models <ArrowUpRight size={14} />
                </a>
              )
            )}
          </div>
          {plugin.supports_wake && (
            <section className="plugin-section" aria-labelledby="plugin-wakes">
              <h2 id="plugin-wakes">Background wakes</h2>
              <p className="field-hint">
                When {agentName} starts work with {plugin.name}, Kadan runs it in the background and wakes {agentName} automatically to deliver the result.
              </p>
            </section>
          )}
          <details className="plugin-section plugin-disclosure">
            <summary>What it can do <span className="count">{toolCount(plugin.tools.length)}</span></summary>
            <ul className="tool-list">
              {plugin.tools.map((tool) => (
                <li key={tool.name}><span>{toolSummary(tool)}</span></li>
              ))}
            </ul>
          </details>
          {plugin.tools.length > 0 && (
            <details className="plugin-section plugin-disclosure plugin-details">
              <summary>Details</summary>
              <dl>
                <dt>Tool IDs</dt>
                <dd>{plugin.tools.map((tool) => <code key={tool.name}>{tool.name}</code>)}</dd>
              </dl>
            </details>
          )}
        </div>
      </section>
    );
  }

  if (selection.name === "server") {
    if (!selected) {
      return (
        <section className="page plugins-page" aria-label="Plugin">
          {back}
          <div className="page-inner narrow">
            {messages}
            {loading ? <Loading>Loading plugin…</Loading> : <EmptyState>This plugin was removed.</EmptyState>}
          </div>
        </section>
      );
    }
    const server = selected;
    const t3 = server.preset === "t3_code";
    const main = mainAction(server);
    const mainLabel = main === "sign_in" ? `Sign in to ${server.name}` : "Connect";
    const groups = T3_TOOL_GROUPS
      .map((group) => ({ ...group, available: group.tools.filter((name) => server.tools.some((t) => t.name === name)) }))
      .filter((group) => group.available.length > 0);
    const setPinned = (pinned: string[]) => void run(() => update(server, { pinned_tools: pinned }).then(() => undefined));
    return (
      <section className="page plugins-page" aria-labelledby="plugin-title">
        {back}
        <div className="page-inner narrow">
          <header className="plugin-hero">
            <PluginIcon preset={server.preset} name={server.name} size={56} />
            <div>
              <h2 id="plugin-title">{server.name}</h2>
              {t3 && <p>{T3_DESCRIPTION}</p>}
              <StatusPill tone={statusTone(server)}>{statusLabel(server)}</StatusPill>
            </div>
          </header>
          {messages}
          {!pendingAuthUrl && server.status_error && (
            <ProblemMessage error={{ message: connectProblem(server), detail: server.status_error }}
              onRetry={main === "connect" ? () => void run(() => connect(server), mainLabel) : undefined} retrying={busy}
              actions={main === "sign_in" && (
                <Button disabled={busy} onClick={() => void run(() => connect(server), mainLabel)}>Sign in again</Button>
              )} />
          )}
          <div className="plugin-actions">
            {main === "open" && server.app_url ? (
              <a className="primary plugin-open" href={server.app_url} target="_blank" rel="noreferrer">
                Open {server.name} <ArrowUpRight size={14} />
              </a>
            ) : main && (
              <Button variant="primary" busy={working === mainLabel} disabled={busy}
                onClick={() => void run(() => connect(server), mainLabel)}>{mainLabel}</Button>
            )}
            <PluginMenu
              server={server}
              busy={busy}
              showOpen={main !== "open"}
              onRefresh={() => void run(async () => {
                await api<McpServer>(`/mcp/servers/${server.id}/refresh`, {}, "POST");
                return `Refreshed tools for ${server.name}.`;
              })}
              onSignOut={() => void run(async () => {
                await api<McpServer>(`/mcp/servers/${server.id}/disconnect`, {}, "POST");
                return `Signed out of ${server.name}.`;
              })}
              onRemove={() => setConfirmRemove(server)}
            />
            <label className="switch-row plugin-switch">
              <span>{server.enabled ? "On" : "Off"}</span>
              <input type="checkbox" role="switch" aria-label={`Use ${server.name}`} checked={server.enabled} disabled={busy}
                onChange={() => void run(async () => {
                  await update(server, { enabled: !server.enabled });
                  return server.enabled ? `${server.name} is off.` : `${server.name} is on.`;
                })} />
            </label>
          </div>
          {confirmRemove && (
            <ConfirmDialog
              title={`Remove "${confirmRemove.name}"?`}
              message="You'll be signed out. You can add it again later."
              confirm="Remove"
              onConfirm={() => run(async () => {
                await api<void>(`/mcp/servers/${confirmRemove.id}`, undefined, "DELETE");
                if (active.current) setSelection({ name: "catalog" });
                return `Removed ${confirmRemove.name}.`;
              })}
              onClose={() => setConfirmRemove(null)}
            />
          )}
          {server.tools.length === 0 ? (
            <section className="plugin-section" aria-labelledby="tool-list">
              <h2 id="tool-list">What it can do</h2>
              <p className="field-hint">
                {server.status === "connected"
                  ? `${server.name} offers no tools yet.`
                  : `${main === "sign_in" ? "Sign in" : "Connect"} to see what it can do.`}
              </p>
            </section>
          ) : (
            <details className="plugin-section plugin-disclosure">
              <summary>What it can do <span className="count">{toolCount(server.tools.length)}</span></summary>
              <ul className="tool-list">
                {server.tools.map((tool) => <li key={tool.name}><span>{toolSummary(tool)}</span></li>)}
              </ul>
            </details>
          )}
          {server.supports_events && (server.events?.length ?? 0) > 0 && (
            <section className="plugin-section" aria-labelledby="event-wakes">
              <h2 id="event-wakes">Background wakes</h2>
              <p className="field-hint">
                This plugin can push updates to Kadan so {agentName} wakes automatically when background tasks finish.
              </p>
              <div className="plugin-toggles">
                {(server.events ?? []).map((ev) => {
                  const activeSub = (server.event_subscriptions ?? []).find(
                    (s) => s.event_name === ev.name && s.status === "active",
                  );
                  return (
                    <label key={ev.name} className="switch-row">
                      <span>
                        <code>{ev.name}</code>
                        {ev.description ? ` — ${ev.description}` : ""}
                      </span>
                      <input
                        type="checkbox"
                        role="switch"
                        checked={Boolean(activeSub)}
                        disabled={busy || !server.enabled || server.status !== "connected"}
                        onChange={(e) => void run(async () => {
                          if (e.target.checked) {
                            await api<McpEventSubscription>(
                              `/mcp/servers/${server.id}/events/subscribe`,
                              { event_name: ev.name },
                              "POST",
                            );
                            return `Enabled background wakes for ${ev.name}.`;
                          }
                          if (activeSub) {
                            await api<void>(
                              `/mcp/servers/${server.id}/events/${activeSub.id}`,
                              undefined,
                              "DELETE",
                            );
                            return `Disabled background wakes for ${ev.name}.`;
                          }
                        })}
                      />
                    </label>
                  );
                })}
              </div>
            </section>
          )}
          {t3 && groups.length > 0 && (
            <details className="plugin-section plugin-disclosure">
              <summary>Advanced</summary>
              <h2 id="tool-groups">Always ready</h2>
              <p className="field-hint">
                Turn these on to keep them ready in every chat. {agentName} can still use the other tools when needed.
              </p>
              <div className="plugin-toggles" aria-labelledby="tool-groups">
                {groups.map((group) => (
                  <label key={group.id} className="switch-row">
                    <span>{group.label}</span>
                    <input type="checkbox" role="switch" disabled={busy}
                      checked={group.available.every((name) => server.pinned_tools.includes(name))}
                      onChange={(e) => setPinned(toggleGroupTools(server.pinned_tools, server.tools, group.tools, e.target.checked))} />
                  </label>
                ))}
              </div>
              {!usesRecommended(server.pinned_tools, server.tools) && (
                <div>
                  <Button disabled={busy} onClick={() => setPinned(recommendedPinned(server.tools))}>Use recommended settings</Button>
                </div>
              )}
            </details>
          )}
          <details className="plugin-section plugin-disclosure plugin-details">
            <summary>Details</summary>
            <dl>
              <dt>Link</dt>
              <dd><code>{server.url}</code></dd>
              {server.tools.length > 0 && (
                <>
                  <dt>Tool IDs</dt>
                  <dd>{server.tools.map((tool) => <code key={tool.name}>{tool.name}</code>)}</dd>
                </>
              )}
            </dl>
          </details>
        </div>
      </section>
    );
  }

  const needle = query.trim().toLowerCase();
  const matches = (text: string) => !needle || text.toLowerCase().includes(needle);
  const installedBuiltins = builtins.filter((plugin) => plugin.enabled && matches(`${plugin.name} ${plugin.description}`));
  const availableBuiltins = builtins.filter((plugin) => !plugin.enabled && matches(`${plugin.name} ${plugin.description}`));
  const installed = servers.filter((server) => matches(`${server.name} ${server.url}`));
  const allCatalog = [
    ...(!t3Server ? [{ preset: "t3_code" as const, name: "T3 Code", description: T3_DESCRIPTION }] : []),
    { preset: "custom" as const, name: "Connect your own app", description: CUSTOM_DESCRIPTION },
  ];
  const catalogSize = allCatalog.length;
  const catalog = allCatalog.filter((entry) => matches(`${entry.name} ${entry.description}`));
  const hasInstalled = installed.length > 0 || installedBuiltins.length > 0;
  // Coding apps such as T3 Code sit in their own group, so everyday plugins come first.
  const codingCatalog = catalog.filter((entry) => entry.preset === "t3_code");
  const everydayCatalog = catalog.filter((entry) => entry.preset !== "t3_code");
  const hasAvailable = availableBuiltins.length > 0 || everydayCatalog.length > 0;

  return (
    <section className="page plugins-page" aria-labelledby="plugins-title">
      <ScreenHeader id="plugins-title">Plugins</ScreenHeader>
      <div className="page-inner">
        <p className="page-lead">Turn on built-in abilities or connect apps so {agentName} can use them in chats and routines.</p>
        {showSearch(servers.length + builtins.length + catalogSize, query) && (
          <label className="search-field plugin-search">
            <Search size={16} />
            <span className="sr-only">Search plugins</span>
            <input type="search" placeholder="Search plugins" value={query} onChange={(e) => setQuery(e.target.value)} />
          </label>
        )}
        {messages}
        {(hasInstalled || (loading && !servers.length && !builtins.length)) && (
          <>
            <h2 className="page-section-title">Installed</h2>
            {loading && !servers.length && !builtins.length ? <Loading>Loading plugins…</Loading> : (
              <div className="plugin-grid">
                {installedBuiltins.map((plugin) => (
                  <button key={`builtin:${plugin.slug}`} className="plugin-card" onClick={() => open({ name: "builtin", slug: plugin.slug })}>
                    <PluginIcon preset="builtin" slug={plugin.slug} name={plugin.name} />
                    <span className="plugin-card-text">
                      <strong>{plugin.name}</strong>
                      <span>
                        {plugin.model_state === "ready" || plugin.model_state === "not_applicable"
                          ? plugin.description
                          : (plugin.model_requirement || plugin.description)}
                      </span>
                    </span>
                    <StatusPill tone={builtinStatusTone(plugin)}>{builtinStatusLabel(plugin)}</StatusPill>
                  </button>
                ))}
                {installed.map((server) => (
                  <button key={server.id} className="plugin-card" onClick={() => open({ name: "server", id: server.id })}>
                    <PluginIcon preset={server.preset} name={server.name} />
                    <span className="plugin-card-text">
                      <strong>{server.name}</strong>
                      <span>{server.preset === "t3_code" ? T3_DESCRIPTION : toolCount(server.tools.length)}</span>
                    </span>
                    <StatusPill tone={statusTone(server)}>{statusLabel(server)}</StatusPill>
                  </button>
                ))}
              </div>
            )}
          </>
        )}
        <h2 className="page-section-title">Available</h2>
        {!hasAvailable ? <EmptyState>No plugins match “{query}”.</EmptyState> : (
          <div className="plugin-grid">
            {availableBuiltins.map((plugin) => (
              <button key={`builtin:${plugin.slug}`} className="plugin-card" onClick={() => open({ name: "builtin", slug: plugin.slug })}>
                <PluginIcon preset="builtin" slug={plugin.slug} name={plugin.name} />
                <span className="plugin-card-text">
                  <strong>{plugin.name}</strong>
                  <span>{plugin.description}</span>
                  {plugin.model_requirement && plugin.model_state !== "ready" && plugin.model_state !== "not_applicable" && (
                    <small className="plugin-card-note">
                      {plugin.model_state === "downloading" ? "Its AI model is downloading" : "Needs a download before first use"}
                    </small>
                  )}
                </span>
                <span className="plugin-add" aria-hidden="true">
                  {plugin.model_requirement && plugin.model_state !== "ready" && plugin.model_state !== "not_applicable"
                    ? "Download"
                    : <><Plus size={14} />Add</>}
                </span>
              </button>
            ))}
            {everydayCatalog.map((entry) => (
              <button key={entry.preset} className="plugin-card" onClick={() => open({ name: "setup", preset: entry.preset })}>
                <PluginIcon preset={entry.preset} name={entry.preset === "custom" ? "" : entry.name} />
                <span className="plugin-card-text">
                  <strong>{entry.name}</strong>
                  <span>{entry.description}</span>
                </span>
                <span className="plugin-add" aria-hidden="true"><Plus size={14} />Add</span>
              </button>
            ))}
          </div>
        )}
        {codingCatalog.length > 0 && (
          <>
            <h2 className="page-section-title">For coding apps</h2>
            <div className="plugin-grid">
              {codingCatalog.map((entry) => (
                <button key={entry.preset} className="plugin-card" onClick={() => open({ name: "setup", preset: entry.preset })}>
                  <PluginIcon preset={entry.preset} name={entry.name} />
                  <span className="plugin-card-text">
                    <strong>{entry.name}</strong>
                    <span>{entry.description}</span>
                  </span>
                  <span className="plugin-add" aria-hidden="true"><Plus size={14} />Add</span>
                </button>
              ))}
            </div>
          </>
        )}
      </div>
    </section>
  );
}
