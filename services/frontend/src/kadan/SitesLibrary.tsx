import { useEffect, useRef, useState } from "react";
import {
  AppWindow,
  Copy,
  ExternalLink,
  Globe,
  LayoutGrid,
  List,
  MessageSquare,
  MoreHorizontal,
  Plus,
  Search,
  Smartphone,
  Trash2,
} from "lucide-react";
import ConfirmDialog from "./ConfirmDialog";
import { NavTile } from "./NavTile";
import { isRetryable, retryable } from "./problem";
import ProblemMessage from "./ProblemMessage";
import { getRemoteAccessStatus, type RemoteAccessStatus } from "./remoteAccess";
import type { SettingsSectionId } from "./settings/sections";
import {
  buildCreateSitePrompt,
  buildEditSitePrompt,
  buildSiteOpenUrl,
  buildSiteTailscaleUrl,
  deleteAgentSite,
  filterSites,
  listAgentSites,
  siteHue,
  siteSummaryText,
  siteUpdatedLabel,
  siteVersionLabel,
  type Site,
} from "./sites";
import SiteViewer from "./SiteViewer";
import { Button, Choice, EmptyState, Loading, Notice, ScreenHeader } from "./ui";

interface Props {
  agentKey: string;
  agentName: string;
  /** Optional site id to open right away once loaded. */
  openSiteId?: string;
  onAskAgentToEdit: (prompt: string) => void;
  onOpenSettings: (section: SettingsSectionId) => void;
  onSitesChanged?: (sites: Site[]) => void;
}

type Layout = "grid" | "list";

const LAYOUT_KEY = "kadan.sites.layout";
const REFRESH_MS = 15000;

const LAYOUTS = [
  { value: "grid", label: <><LayoutGrid size={15} aria-hidden="true" />Grid</> },
  { value: "list", label: <><List size={15} aria-hidden="true" />List</> },
] as const;

function readLayout(): Layout {
  try {
    return localStorage.getItem(LAYOUT_KEY) === "list" ? "list" : "grid";
  } catch {
    return "grid";
  }
}

function SiteCardMenu({
  site,
  openUrl,
  onOpen,
  onCopyLink,
  onAskEdit,
  onDelete,
}: {
  site: Site;
  openUrl: string;
  onOpen: () => void;
  onCopyLink: () => void;
  onAskEdit: () => void;
  onDelete: () => void;
}) {
  const [open, setOpen] = useState(false);
  const box = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (!open) return;
    const outside = (event: PointerEvent) => {
      if (!box.current?.contains(event.target as Node)) setOpen(false);
    };
    const escape = (event: KeyboardEvent) => {
      if (event.key === "Escape") setOpen(false);
    };
    document.addEventListener("pointerdown", outside);
    document.addEventListener("keydown", escape);
    return () => {
      document.removeEventListener("pointerdown", outside);
      document.removeEventListener("keydown", escape);
    };
  }, [open]);

  const run = (action: () => void) => () => {
    setOpen(false);
    action();
  };

  return (
    <div className="item-menu site-card-menu" ref={box}>
      <button
        type="button"
        className="icon item-more"
        aria-label={`More options for ${site.title}`}
        title={`More options for ${site.title}`}
        aria-haspopup="menu"
        aria-expanded={open}
        onClick={(event) => {
          event.stopPropagation();
          setOpen((current) => !current);
        }}
      >
        <MoreHorizontal size={16} aria-hidden="true" />
      </button>
      {open && (
        <div className="menu" role="menu" onClick={(event) => event.stopPropagation()}>
          <button type="button" role="menuitem" onClick={run(onOpen)}>
            <AppWindow size={14} aria-hidden="true" />
            Open
          </button>
          <button type="button" role="menuitem" onClick={run(onCopyLink)}>
            <Copy size={14} aria-hidden="true" />
            Copy link
          </button>
          <a
            role="menuitem"
            className="menu-link"
            href={openUrl}
            target="_blank"
            rel="noreferrer"
            onClick={() => setOpen(false)}
          >
            <ExternalLink size={14} aria-hidden="true" />
            Open in new tab
          </a>
          <button type="button" role="menuitem" onClick={run(onAskEdit)}>
            <MessageSquare size={14} aria-hidden="true" />
            Ask agent to edit
          </button>
          <hr />
          <button type="button" role="menuitem" className="danger" onClick={run(onDelete)}>
            <Trash2 size={14} aria-hidden="true" />
            Delete site
          </button>
        </div>
      )}
    </div>
  );
}

/** Gallery of the agent's interactive Sites and the full-bleed sandboxed Site viewer. */
export default function SitesLibrary({
  agentKey,
  agentName,
  openSiteId,
  onAskAgentToEdit,
  onOpenSettings,
  onSitesChanged,
}: Props) {
  const [sites, setSites] = useState<Site[]>([]);
  const [loading, setLoading] = useState(true);
  const [loaded, setLoaded] = useState(false);
  const [error, setError] = useState<unknown>("");
  const [notice, setNotice] = useState<{ text: string; tone?: "info" | "success" | "warning"; openSettings?: boolean } | null>(null);
  const [revision, setRevision] = useState(0);
  const [query, setQuery] = useState("");
  const [layout, setLayout] = useState<Layout>(readLayout);
  const [openSite, setOpenSite] = useState<Site | null>(null);
  const [remoteAccess, setRemoteAccess] = useState<RemoteAccessStatus | null>(null);
  const [deletingSite, setDeletingSite] = useState<Site | null>(null);
  const pendingOpen = useRef(openSiteId);
  const onSitesChangedRef = useRef(onSitesChanged);
  onSitesChangedRef.current = onSitesChanged;

  useEffect(() => {
    let active = true;
    setLoading(true);
    listAgentSites(agentKey)
      .then((list) => {
        if (!active) return;
        setSites(list);
        setLoaded(true);
        setError("");
        onSitesChangedRef.current?.(list);
        const wanted = pendingOpen.current && list.find((item) => item.id === pendingOpen.current);
        pendingOpen.current = undefined;
        if (wanted) setOpenSite(wanted);
      })
      .catch((err) => {
        if (active) setError(err);
      })
      .finally(() => {
        if (active) setLoading(false);
      });
    return () => {
      active = false;
    };
  }, [agentKey, revision]);

  // Keep the list fresh when the agent publishes or updates a site in the background.
  useEffect(() => {
    let active = true;
    const refresh = () => {
      if (typeof document !== "undefined" && document.visibilityState === "hidden") return;
      listAgentSites(agentKey)
        .then((list) => {
          if (!active) return;
          setSites(list);
          setLoaded(true);
          onSitesChangedRef.current?.(list);
          setOpenSite((current) =>
            current ? list.find((item) => item.id === current.id) ?? current : null,
          );
        })
        .catch(() => {});
    };
    const timer = setInterval(refresh, REFRESH_MS);
    if (typeof window !== "undefined") window.addEventListener("focus", refresh);
    if (typeof document !== "undefined") document.addEventListener("visibilitychange", refresh);
    return () => {
      active = false;
      clearInterval(timer);
      if (typeof window !== "undefined") window.removeEventListener("focus", refresh);
      if (typeof document !== "undefined") document.removeEventListener("visibilitychange", refresh);
    };
  }, [agentKey]);

  // Load Tailscale status once so Copy link uses the private Tailscale address when available.
  useEffect(() => {
    let active = true;
    getRemoteAccessStatus()
      .then((status) => {
        if (active) setRemoteAccess(status);
      })
      .catch(() => {});
    return () => {
      active = false;
    };
  }, [agentKey]);

  function changeLayout(next: Layout) {
    setLayout(next);
    try {
      localStorage.setItem(LAYOUT_KEY, next);
    } catch {
      // Per-browser preference only.
    }
  }

  function handleSiteUpdated(updated: Site) {
    setSites((rows) => {
      const next = rows.some((row) => row.id === updated.id)
        ? rows.map((row) => (row.id === updated.id ? updated : row))
        : [updated, ...rows];
      onSitesChangedRef.current?.(next);
      return next;
    });
    setOpenSite((current) => (current?.id === updated.id ? updated : current));
  }

  function handleSiteDeleted(removed: Site) {
    setSites((rows) => {
      const next = rows.filter((row) => row.id !== removed.id);
      onSitesChangedRef.current?.(next);
      return next;
    });
    setOpenSite((current) => (current?.id === removed.id ? null : current));
    setNotice({ text: `Deleted "${removed.title}".`, tone: "success" });
  }

  function copySiteLink(site: Site) {
    const origin = typeof window !== "undefined" ? window.location?.origin : undefined;
    const tailscaleUrl = buildSiteTailscaleUrl(site.slug, remoteAccess, origin);
    if (!tailscaleUrl) {
      setNotice({
        text: "Turn on sharing in Settings › Access from other devices to get a private Tailscale link for your phone.",
        tone: "info",
        openSettings: true,
      });
      return;
    }
    if (typeof navigator === "undefined" || !navigator.clipboard?.writeText) {
      setNotice({ text: `Copy this link: ${tailscaleUrl}`, tone: "warning" });
      return;
    }
    navigator.clipboard.writeText(tailscaleUrl).then(
      () => setNotice({ text: `Copied private link for "${site.title}".`, tone: "success" }),
      () => setNotice({ text: `Copy this link: ${tailscaleUrl}`, tone: "warning" }),
    );
  }

  if (openSite) {
    return (
      <section className="sites-library is-viewing" aria-label={openSite.title}>
        <SiteViewer
          key={openSite.id}
          agentKey={agentKey}
          agentName={agentName}
          site={openSite}
          remoteAccess={remoteAccess}
          onBack={() => setOpenSite(null)}
          onSiteUpdated={handleSiteUpdated}
          onSiteDeleted={handleSiteDeleted}
          onAskAgentToEdit={(target) => onAskAgentToEdit(buildEditSitePrompt(target))}
          onOpenSettings={onOpenSettings}
        />
      </section>
    );
  }

  const firstLoadFailed = !loaded && !loading;
  const rows = filterSites(sites, query);
  const now = new Date();
  const origin = typeof window !== "undefined" ? window.location?.origin : undefined;
  const hasTailscale = Boolean(buildSiteTailscaleUrl("check", remoteAccess, origin));

  return (
    <section className="sites-library" aria-labelledby="sites-title">
      <ScreenHeader
        id="sites-title"
        actions={
          <>
            <label className="search-field sites-search">
              <Search size={16} aria-hidden="true" />
              <span className="sr-only">Search Sites</span>
              <input
                type="search"
                placeholder="Search sites"
                value={query}
                onChange={(event) => setQuery(event.target.value)}
              />
            </label>
            <Button
              variant="primary"
              onClick={() => onAskAgentToEdit(buildCreateSitePrompt())}
            >
              <Plus size={15} aria-hidden="true" />
              New site
            </Button>
          </>
        }
      >
        Sites
      </ScreenHeader>

      <div className="sites-main">
        <div className="sites-inner">
          {sites.length > 0 && (
            <div className="sites-toolbar">
              <p className="sites-count">
                {sites.length === 1 ? "1 site" : `${sites.length} sites`}
              </p>
              <Choice
                label="Layout"
                className="sites-layout-choice"
                options={LAYOUTS}
                value={layout}
                onChange={changeLayout}
              />
            </div>
          )}

          <ProblemMessage
            error={error}
            about={{ item: "sites" }}
            onRetry={isRetryable(error) ? undefined : () => setRevision((n) => n + 1)}
            onDismiss={firstLoadFailed ? undefined : () => setError("")}
          />

          {notice && (
            <Notice
              tone={notice.tone ?? "info"}
              onDismiss={() => setNotice(null)}
              actions={
                notice.openSettings ? (
                  <Button
                    variant="primary"
                    onClick={() => {
                      setNotice(null);
                      onOpenSettings("remote-access");
                    }}
                  >
                    Open Access settings
                  </Button>
                ) : undefined
              }
            >
              {notice.text}
            </Notice>
          )}

          {loading && !sites.length ? (
            <Loading>Loading Sites…</Loading>
          ) : firstLoadFailed ? null : sites.length === 0 ? (
            <div className="sites-empty-card">
              <NavTile hue={336} size={52}>
                <Globe size={26} />
              </NavTile>
              <h2>No sites yet</h2>
              <p>
                Ask {agentName} to build a tracker, dashboard, or mini-app. Your sites appear
                here and can be opened from your phone over Tailscale.
              </p>
              <div className="sites-empty-actions">
                <Button
                  variant="primary"
                  onClick={() => onAskAgentToEdit(buildCreateSitePrompt())}
                >
                  <MessageSquare size={15} aria-hidden="true" />
                  Ask {agentName} to build a site
                </Button>
                {!hasTailscale && (
                  <Button onClick={() => onOpenSettings("remote-access")}>
                    <Smartphone size={15} aria-hidden="true" />
                    Set up phone access
                  </Button>
                )}
              </div>
            </div>
          ) : rows.length === 0 ? (
            <EmptyState>No sites match &ldquo;{query.trim()}&rdquo;.</EmptyState>
          ) : layout === "grid" ? (
            <div className="sites-grid">
              {rows.map((site) => {
                const summary = siteSummaryText(site);
                const openUrl = buildSiteOpenUrl(site.slug);
                return (
                  <div key={site.id} className="site-card">
                    <button
                      type="button"
                      className="site-card-open"
                      onClick={() => setOpenSite(site)}
                    >
                      <span className="site-card-head">
                        <NavTile hue={siteHue(site.slug)} size={38}>
                          <AppWindow size={19} />
                        </NavTile>
                        <span className="site-card-titles">
                          <strong>{site.title}</strong>
                          <span className="site-card-slug">/sites/{site.slug}</span>
                        </span>
                      </span>
                      {summary && <p className="site-card-summary">{summary}</p>}
                      <span className="site-card-meta">
                        <span>{siteUpdatedLabel(site.updated_at, now)}</span>
                        <span aria-hidden="true">·</span>
                        <span>{siteVersionLabel(site)}</span>
                      </span>
                    </button>
                    <SiteCardMenu
                      site={site}
                      openUrl={openUrl}
                      onOpen={() => setOpenSite(site)}
                      onCopyLink={() => copySiteLink(site)}
                      onAskEdit={() => onAskAgentToEdit(buildEditSitePrompt(site))}
                      onDelete={() => setDeletingSite(site)}
                    />
                  </div>
                );
              })}
            </div>
          ) : (
            <div className="sites-list">
              {rows.map((site) => {
                const summary = siteSummaryText(site);
                const openUrl = buildSiteOpenUrl(site.slug);
                return (
                  <div key={site.id} className="site-row">
                    <button
                      type="button"
                      className="site-row-open"
                      onClick={() => setOpenSite(site)}
                    >
                      <NavTile hue={siteHue(site.slug)} size={32}>
                        <AppWindow size={16} />
                      </NavTile>
                      <span className="site-row-text">
                        <strong>{site.title}</strong>
                        {summary && <span className="site-row-summary">{summary}</span>}
                        <span className="site-row-meta">
                          {siteUpdatedLabel(site.updated_at, now)} · {siteVersionLabel(site)} ·
                          {" /sites/"}
                          {site.slug}
                        </span>
                      </span>
                    </button>
                    <SiteCardMenu
                      site={site}
                      openUrl={openUrl}
                      onOpen={() => setOpenSite(site)}
                      onCopyLink={() => copySiteLink(site)}
                      onAskEdit={() => onAskAgentToEdit(buildEditSitePrompt(site))}
                      onDelete={() => setDeletingSite(site)}
                    />
                  </div>
                );
              })}
            </div>
          )}
        </div>
      </div>

      {deletingSite && (
        <ConfirmDialog
          title={`Delete "${deletingSite.title}"?`}
          message="This deletes the site, its past versions, and its saved data. This can't be undone."
          confirm="Delete"
          tone="danger"
          onConfirm={async () => {
            try {
              await deleteAgentSite(agentKey, deletingSite.id);
              handleSiteDeleted(deletingSite);
            } catch (err) {
              throw retryable(err, () => void deleteAgentSite(agentKey, deletingSite.id));
            }
          }}
          onClose={() => setDeletingSite(null)}
        />
      )}
    </section>
  );
}
