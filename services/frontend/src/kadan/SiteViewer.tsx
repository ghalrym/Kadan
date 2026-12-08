import { useCallback, useEffect, useRef, useState } from "react";
import {
  ArrowLeft,
  Check,
  Copy,
  ExternalLink,
  History,
  MessageSquare,
  RotateCcw,
  Trash2,
  X,
} from "lucide-react";
import ConfirmDialog from "./ConfirmDialog";
import { isRetryable, retryable } from "./problem";
import ProblemMessage from "./ProblemMessage";
import type { RemoteAccessStatus } from "./remoteAccess";
import type { SettingsSectionId } from "./settings/sections";
import { createSiteBridge } from "./siteBridge";
import {
  SITE_SANDBOX_FLAGS,
  buildSiteLocalUrl,
  buildSiteOpenUrl,
  buildSiteTailscaleUrl,
  createSiteSession,
  deleteAgentSite,
  formatVersionTimestamp,
  listSiteVersions,
  resolveSiteContentUrl,
  rollbackSite,
  versionTitle,
  type Site,
  type SiteSessionResponse,
  type SiteVersion,
} from "./sites";
import { formatSize } from "./spaceItems";
import { Button, EmptyState, Loading, Notice, StatusPill } from "./ui";

interface Props {
  agentKey: string;
  agentName: string;
  site: Site;
  remoteAccess: RemoteAccessStatus | null;
  onBack: () => void;
  onSiteUpdated: (site: Site) => void;
  onSiteDeleted: (site: Site) => void;
  onAskAgentToEdit: (site: Site) => void;
  onOpenSettings: (section: SettingsSectionId) => void;
}

/** Full-bleed sandboxed Site viewer with postMessage state sync, version history, and sharing controls. */
export default function SiteViewer({
  agentKey,
  agentName,
  site,
  remoteAccess,
  onBack,
  onSiteUpdated,
  onSiteDeleted,
  onAskAgentToEdit,
  onOpenSettings,
}: Props) {
  const iframeRef = useRef<HTMLIFrameElement>(null);
  const [session, setSession] = useState<SiteSessionResponse | null>(null);
  const [iframeSrc, setIframeSrc] = useState<string>("");
  const [sessionLoading, setSessionLoading] = useState(Boolean(site.current_version_id));
  const [sessionError, setSessionError] = useState<unknown>("");
  const [sessionAttempt, setSessionAttempt] = useState(0);

  const [versions, setVersions] = useState<SiteVersion[]>([]);
  const [versionsLoading, setVersionsLoading] = useState(false);
  const [versionsError, setVersionsError] = useState<unknown>("");
  const [versionsAttempt, setVersionsAttempt] = useState(0);
  const [historyOpen, setHistoryOpen] = useState(false);
  const [previewVersionId, setPreviewVersionId] = useState<string | null>(null);
  const [restoringId, setRestoringId] = useState<string | null>(null);

  const [copied, setCopied] = useState<"tailscale" | "local" | null>(null);
  const [copyFailed, setCopyFailed] = useState(false);
  const [shareNudgeOpen, setShareNudgeOpen] = useState(false);
  const [notice, setNotice] = useState<string>("");
  const [actionError, setActionError] = useState<unknown>("");
  const [confirmDelete, setConfirmDelete] = useState(false);

  const origin = typeof window !== "undefined" ? window.location?.origin : undefined;
  const tailscaleUrl = buildSiteTailscaleUrl(site.slug, remoteAccess, origin);
  const openUrl = buildSiteOpenUrl(site.slug, session?.shell_url);
  const localUrl = buildSiteLocalUrl(site.slug, origin);

  const sortedVersions = [...versions].sort((a, b) => b.version_number - a.version_number);
  const activePreviewVersion =
    previewVersionId && previewVersionId !== site.current_version_id
      ? sortedVersions.find((entry) => entry.id === previewVersionId) ?? null
      : null;

  // Load version list so the History badge and drawer stay up to date.
  useEffect(() => {
    let active = true;
    setVersionsLoading(true);
    setVersionsError("");
    listSiteVersions(agentKey, site.id)
      .then((list) => {
        if (!active) return;
        setVersions(list);
      })
      .catch((err) => {
        if (active) setVersionsError(err);
      })
      .finally(() => {
        if (active) setVersionsLoading(false);
      });
    return () => {
      active = false;
    };
  }, [agentKey, site.id, site.current_version_id, versionsAttempt]);

  // Request a short-lived sandboxed session for the active or previewed version.
  useEffect(() => {
    if (!site.current_version_id && !previewVersionId) {
      setSession(null);
      setIframeSrc("");
      setSessionLoading(false);
      setSessionError("");
      return;
    }
    let active = true;
    setSessionLoading(true);
    setSessionError("");
    createSiteSession(
      site.id,
      previewVersionId ? { version_id: previewVersionId } : undefined,
      agentKey,
    )
      .then((next) => {
        if (!active) return;
        setSession(next);
        setIframeSrc(resolveSiteContentUrl(next.content_url));
      })
      .catch((err) => {
        if (active) setSessionError(err);
      })
      .finally(() => {
        if (active) setSessionLoading(false);
      });
    return () => {
      active = false;
    };
  }, [agentKey, site.id, site.current_version_id, previewVersionId, sessionAttempt]);

  // Host the trusted postMessage state bridge, live state sync, and proactive session refresh.
  useEffect(() => {
    if (!session) return;
    const bridge = createSiteBridge({
      siteId: site.id,
      agentKey,
      versionId: previewVersionId,
      initialExpiresIn: session.expires_in,
      getFrameWindow: () => iframeRef.current?.contentWindow ?? null,
      onSessionRefreshed: (refreshed, reloadIfExpired) => {
        if (reloadIfExpired) {
          setIframeSrc(resolveSiteContentUrl(refreshed.content_url));
        }
      },
    });
    return () => {
      bridge.destroy();
    };
  }, [agentKey, site.id, previewVersionId, session]);

  const copyAddress = useCallback((url: string, kind: "tailscale" | "local") => {
    if (typeof navigator === "undefined" || !navigator.clipboard?.writeText) {
      setCopyFailed(true);
      return;
    }
    navigator.clipboard.writeText(url).then(
      () => {
        setCopied(kind);
        setCopyFailed(false);
        setTimeout(() => setCopied((current) => (current === kind ? null : current)), 2000);
      },
      () => setCopyFailed(true),
    );
  }, []);

  function handleCopyLink() {
    setCopyFailed(false);
    if (tailscaleUrl) {
      setShareNudgeOpen(false);
      copyAddress(tailscaleUrl, "tailscale");
      return;
    }
    setShareNudgeOpen((open) => !open);
  }

  async function restoreVersion(version: SiteVersion) {
    if (restoringId) return;
    setRestoringId(version.id);
    setActionError("");
    setNotice("");
    try {
      const updated = await rollbackSite(agentKey, site.id, { version_id: version.id });
      onSiteUpdated(updated);
      setPreviewVersionId(null);
      setVersionsAttempt((n) => n + 1);
      setSessionAttempt((n) => n + 1);
      setNotice(`Restored version ${version.version_number}.`);
    } catch (err) {
      setActionError(retryable(err, () => void restoreVersion(version)));
    } finally {
      setRestoringId(null);
    }
  }

  const versionBadgeNumber = activePreviewVersion
    ? activePreviewVersion.version_number
    : site.current_version?.version_number ?? null;

  return (
    <div className="site-viewer">
      <header className="site-viewer-bar">
        <div className="site-viewer-lead">
          <button type="button" className="page-back site-back" onClick={onBack}>
            <ArrowLeft size={16} aria-hidden="true" />
            Sites
          </button>
          <div className="site-viewer-heading">
            <h1 className="site-viewer-title" title={site.title}>{site.title}</h1>
            {activePreviewVersion ? (
              <StatusPill tone="warn">Previewing v{activePreviewVersion.version_number}</StatusPill>
            ) : versionBadgeNumber !== null ? (
              <span className="site-version-chip">v{versionBadgeNumber}</span>
            ) : (
              <StatusPill tone="muted">Draft</StatusPill>
            )}
          </div>
        </div>
        <div className="site-viewer-actions" role="toolbar" aria-label="Site actions">
          <Button
            onClick={handleCopyLink}
            title={
              tailscaleUrl
                ? `Copy private phone link (${tailscaleUrl})`
                : "Get a private link to open this site from your phone"
            }
          >
            {copied === "tailscale" ? (
              <Check size={15} aria-hidden="true" />
            ) : (
              <Copy size={15} aria-hidden="true" />
            )}
            {copied === "tailscale" ? "Copied link" : "Copy link"}
          </Button>
          <a
            className="button"
            href={openUrl}
            target="_blank"
            rel="noreferrer"
            title="Open this site in a new browser tab"
          >
            <ExternalLink size={15} aria-hidden="true" />
            Open in new tab
          </a>
          <Button
            className={historyOpen ? "is-active" : undefined}
            aria-expanded={historyOpen}
            onClick={() => setHistoryOpen((open) => !open)}
          >
            <History size={15} aria-hidden="true" />
            History
            {versions.length > 0 && <span className="site-action-count">{versions.length}</span>}
          </Button>
          <Button variant="primary" onClick={() => onAskAgentToEdit(site)}>
            <MessageSquare size={15} aria-hidden="true" />
            Ask {agentName} to edit
          </Button>
          <button
            type="button"
            className="icon danger site-delete-btn"
            aria-label={`Delete ${site.title}`}
            title={`Delete ${site.title}`}
            onClick={() => setConfirmDelete(true)}
          >
            <Trash2 size={16} aria-hidden="true" />
          </button>
        </div>
      </header>

      {(shareNudgeOpen || copyFailed || activePreviewVersion || notice || Boolean(actionError)) && (
        <div className="site-viewer-banners">
          {shareNudgeOpen && !tailscaleUrl && (
            <Notice
              tone="info"
              onDismiss={() => setShareNudgeOpen(false)}
              actions={
                <>
                  <Button
                    variant="primary"
                    onClick={() => onOpenSettings("remote-access")}
                  >
                    Open Access settings
                  </Button>
                  <Button onClick={() => copyAddress(localUrl, "local")}>
                    {copied === "local" ? (
                      <Check size={14} aria-hidden="true" />
                    ) : (
                      <Copy size={14} aria-hidden="true" />
                    )}
                    {copied === "local" ? "Copied local link" : "Copy local link"}
                  </Button>
                </>
              }
            >
              Turn on sharing in <strong>Settings › Access from other devices</strong> to get a
              private Tailscale link you can open from your phone.
            </Notice>
          )}
          {copyFailed && (
            <Notice tone="warning" onDismiss={() => setCopyFailed(false)}>
              Can't copy automatically on this browser.{" "}
              {tailscaleUrl ? (
                <>
                  Copy this link: <code>{tailscaleUrl}</code>
                </>
              ) : (
                <>
                  Copy this link: <code>{localUrl}</code>
                </>
              )}
            </Notice>
          )}
          {activePreviewVersion && (
            <Notice
              tone="warning"
              actions={
                <>
                  <Button
                    variant="primary"
                    busy={restoringId === activePreviewVersion.id}
                    busyLabel="Restoring…"
                    onClick={() => void restoreVersion(activePreviewVersion)}
                  >
                    Restore version {activePreviewVersion.version_number}
                  </Button>
                  <Button
                    disabled={restoringId !== null}
                    onClick={() => setPreviewVersionId(null)}
                  >
                    Back to current
                  </Button>
                </>
              }
            >
              Previewing version {activePreviewVersion.version_number}
              {activePreviewVersion.summary ? ` — ${activePreviewVersion.summary}` : "."}
            </Notice>
          )}
          {notice && (
            <Notice tone="success" onDismiss={() => setNotice("")}>
              {notice}
            </Notice>
          )}
          <ProblemMessage
            error={actionError}
            about={{ item: "site" }}
            onDismiss={() => setActionError("")}
          />
        </div>
      )}

      <div className="site-viewer-body">
        <div className="site-viewer-stage">
          {!site.current_version_id && !previewVersionId ? (
            <EmptyState
              fill
              action={
                <Button variant="primary" onClick={() => onAskAgentToEdit(site)}>
                  <MessageSquare size={15} aria-hidden="true" />
                  Ask {agentName} to build it
                </Button>
              }
            >
              This site does not have a published version yet. Ask {agentName} to finish building
              it.
            </EmptyState>
          ) : sessionError ? (
            <div className="site-viewer-error">
              <ProblemMessage
                error={sessionError}
                about={{ item: "site" }}
                onRetry={
                  isRetryable(sessionError)
                    ? undefined
                    : () => setSessionAttempt((n) => n + 1)
                }
              />
            </div>
          ) : sessionLoading && !iframeSrc ? (
            <Loading fill>Opening site…</Loading>
          ) : (
            <iframe
              ref={iframeRef}
              key={iframeSrc}
              className="site-viewer-frame"
              title={site.title}
              sandbox={SITE_SANDBOX_FLAGS}
              referrerPolicy="no-referrer"
              src={iframeSrc}
            />
          )}
        </div>

        {historyOpen && (
          <aside className="site-history-panel" aria-label="Version history">
            <div className="site-history-head">
              <h2>Version history</h2>
              <button
                type="button"
                className="icon"
                aria-label="Close version history"
                title="Close version history"
                onClick={() => setHistoryOpen(false)}
              >
                <X size={16} aria-hidden="true" />
              </button>
            </div>
            <div className="site-history-list">
              <ProblemMessage
                error={versionsError}
                about={{ item: "site history" }}
                onRetry={() => setVersionsAttempt((n) => n + 1)}
              />
              {versionsLoading && sortedVersions.length === 0 ? (
                <Loading>Loading versions…</Loading>
              ) : sortedVersions.length === 0 ? (
                <EmptyState>No saved versions yet.</EmptyState>
              ) : (
                sortedVersions.map((version) => {
                  const isCurrent = version.id === site.current_version_id;
                  const isPreviewing = previewVersionId === version.id && !isCurrent;
                  const isViewing =
                    (isCurrent && (!previewVersionId || previewVersionId === site.current_version_id)) ||
                    isPreviewing;
                  return (
                    <article
                      key={version.id}
                      className={`site-version-row ${isViewing ? "is-viewing" : ""}`}
                    >
                      <div className="site-version-top">
                        <strong>{versionTitle(version.version_number)}</strong>
                        {isCurrent && <StatusPill tone="ok">Current</StatusPill>}
                        {isPreviewing && <StatusPill tone="warn">Previewing</StatusPill>}
                      </div>
                      <p className="site-version-meta">
                        <time dateTime={version.created_at}>
                          {formatVersionTimestamp(version.created_at)}
                        </time>
                        {" · "}
                        {version.file_count === 1 ? "1 file" : `${version.file_count} files`}
                        {" · "}
                        {formatSize(version.total_bytes)}
                      </p>
                      {version.summary && (
                        <p className="site-version-summary">{version.summary}</p>
                      )}
                      <div className="site-version-actions">
                        {!isViewing && (
                          <Button
                            disabled={restoringId !== null}
                            onClick={() => setPreviewVersionId(isCurrent ? null : version.id)}
                          >
                            {isCurrent ? "Show current" : "Preview"}
                          </Button>
                        )}
                        {!isCurrent && (
                          <Button
                            variant={isPreviewing ? "primary" : "secondary"}
                            busy={restoringId === version.id}
                            busyLabel="Restoring…"
                            disabled={restoringId !== null && restoringId !== version.id}
                            onClick={() => void restoreVersion(version)}
                          >
                            <RotateCcw size={14} aria-hidden="true" />
                            Restore
                          </Button>
                        )}
                      </div>
                    </article>
                  );
                })
              )}
            </div>
          </aside>
        )}
      </div>

      {confirmDelete && (
        <ConfirmDialog
          title={`Delete "${site.title}"?`}
          message="This deletes the site, its past versions, and its saved data. This can't be undone."
          confirm="Delete"
          tone="danger"
          onConfirm={async () => {
            await deleteAgentSite(agentKey, site.id);
            onSiteDeleted(site);
          }}
          onClose={() => setConfirmDelete(false)}
        />
      )}
    </div>
  );
}
