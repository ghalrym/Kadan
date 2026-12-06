import { useEffect, useRef, useState } from "react";
import {
  Files,
  ChevronDown,
  ChevronRight,
  Download,
  ExternalLink,
  FileText,
  Folder,
  FolderInput,
  FolderPlus,
  LayoutGrid,
  List,
  MoreHorizontal,
  Pencil,
  Pin,
  PinOff,
  Plus,
  Search,
  Trash2,
  Upload,
  User,
} from "lucide-react";
import { agentPath, api } from "./api";
import { randomUuid } from "./uuid";
import {
  SPACE_FILTERS,
  childrenOf,
  folderTrail,
  isFlat,
  itemMeta,
  itemPlace,
  moveTargets,
  spaceEmptyText,
  spaceHeading,
  subtreeOf,
  trashRows,
  visibleItems,
  type SpaceFilter,
  type SpaceSection,
} from "./spaceItems";
import SpaceItemView from "./SpaceItemView";
import Dialog from "./Dialog";
import { ItemIcon, contentUrl } from "./SpaceIcon";
import { isRetryable, retryable } from "./problem";
import ProblemMessage from "./ProblemMessage";
import { Button, Choice, EmptyState, Loading, Notice, ScreenHeader } from "./ui";
import type { SpaceItem } from "./types";

interface Props {
  agentKey: string;
  /** A saved item to open as soon as Space has loaded, such as a reply just saved from chat. */
  openId?: string;
}

type Layout = "list" | "grid";

/** What the notice says, and the items to bring back when it offers Undo. */
interface SpaceNotice {
  text: string;
  undo?: SpaceItem[];
}

const LAYOUT_KEY = "kadan.space.layout";
/** Changes made by the agent show up on their own; this is how often Space looks while it is open. */
const REFRESH_MS = 15000;

const LAYOUTS = [
  { value: "list", label: <><List size={15} aria-hidden="true" />List</> },
  { value: "grid", label: <><LayoutGrid size={15} aria-hidden="true" />Grid</> },
] as const;

function readLayout(): Layout {
  try {
    return localStorage.getItem(LAYOUT_KEY) === "grid" ? "grid" : "list";
  } catch {
    return "list";
  }
}

/** A small dialog asking for one name, used for new folders and renaming. */
function NameDialog({ title, initial, onSave, onClose }: {
  title: string;
  initial: string;
  onSave: (name: string) => Promise<void>;
  onClose: () => void;
}) {
  const [name, setName] = useState(initial);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<unknown>("");
  async function save(event?: React.FormEvent) {
    event?.preventDefault();
    if (!name.trim() || busy) return;
    setBusy(true);
    setError("");
    try {
      await onSave(name.trim());
      onClose();
    } catch (e) {
      setError(e);
      setBusy(false);
    }
  }
  return (
    <Dialog title={title} onClose={onClose} busy={busy}>
      <form onSubmit={save}>
        <label>
          Name
          <input autoFocus required maxLength={500} value={name} disabled={busy}
            onFocus={(event) => event.currentTarget.select()}
            onChange={(event) => setName(event.target.value)} />
        </label>
        <ProblemMessage error={error} onRetry={() => void save()} retrying={busy} />
        <div className="form-actions">
          <Button disabled={busy} onClick={onClose}>Cancel</Button>
          <Button variant="primary" type="submit" busy={busy} disabled={!name.trim()}>Save</Button>
        </div>
      </form>
    </Dialog>
  );
}

/** Close a popover on outside click or Escape. */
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
  }, [open]);
}

function ItemMenu({ agentKey, item, items, onOpen, onRename, onPin, onMove, onTrash }: {
  agentKey: string;
  item: SpaceItem;
  items: SpaceItem[];
  onOpen: () => void;
  onRename: () => void;
  onPin: () => void;
  onMove: (parentId: string | null) => void;
  onTrash: () => void;
}) {
  const [open, setOpen] = useState(false);
  const [moving, setMoving] = useState(false);
  const box = useRef<HTMLDivElement>(null);
  useDismiss(open, box, () => { setOpen(false); setMoving(false); });
  const targets = moving ? moveTargets(items, item).filter((folder) => folder.id !== item.parent_id) : [];
  const run = (action: () => void) => () => { setOpen(false); setMoving(false); action(); };
  return (
    <div className="item-menu" ref={box}>
      <button className="icon item-more" aria-label={`More options for ${item.title}`} title="More options"
        aria-haspopup="menu" aria-expanded={open}
        onClick={(event) => { event.stopPropagation(); setOpen(!open); setMoving(false); }}>
        <MoreHorizontal size={16} />
      </button>
      {open && (
        <div className="menu" role="menu" onClick={(event) => event.stopPropagation()}>
          {moving ? (
            <>
              <p className="menu-label">Move to</p>
              {item.parent_id && (
                <button role="menuitem" onClick={run(() => onMove(null))}><User size={14} />Your items</button>
              )}
              {targets.map((folder) => (
                <button role="menuitem" key={folder.id} onClick={run(() => onMove(folder.id))}>
                  <Folder size={14} /><span className="menu-text">{folder.title}</span>
                </button>
              ))}
              {!item.parent_id && targets.length === 0 && <p className="menu-label">No folders yet.</p>}
            </>
          ) : (
            <>
              <button role="menuitem" onClick={run(onOpen)}><ExternalLink size={14} />Open</button>
              <button role="menuitem" onClick={run(onRename)}><Pencil size={14} />Rename</button>
              <button role="menuitem" onClick={run(onPin)}>
                {item.pinned ? <PinOff size={14} /> : <Pin size={14} />}{item.pinned ? "Unpin" : "Pin"}
              </button>
              <button role="menuitem" onClick={() => setMoving(true)}><FolderInput size={14} />Move to…</button>
              {(item.type === "image" || item.type === "file") && (
                <a role="menuitem" className="menu-link" href={contentUrl(agentKey, item.id, true)} onClick={() => setOpen(false)}>
                  <Download size={14} />Download
                </a>
              )}
              <hr />
              <button role="menuitem" className="danger" onClick={run(onTrash)}><Trash2 size={14} />Move to Trash</button>
            </>
          )}
        </div>
      )}
    </div>
  );
}

export default function SpaceLibrary({ agentKey, openId }: Props) {
  const base = `${agentPath(agentKey)}/space`;
  const [items, setItems] = useState<SpaceItem[]>([]);
  const [trashed, setTrashed] = useState<SpaceItem[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<unknown>("");
  const [notice, setNotice] = useState<SpaceNotice | null>(null);
  const [revision, setRevision] = useState(0);
  const [section, setSection] = useState<SpaceSection>("items");
  const [folderId, setFolderId] = useState<string | null>(null);
  const [filter, setFilter] = useState<SpaceFilter>("all");
  const [query, setQuery] = useState("");
  const [layout, setLayout] = useState<Layout>(readLayout);
  const [expanded, setExpanded] = useState<Set<string>>(new Set());
  const [openItem, setOpenItem] = useState<SpaceItem | null>(null);
  const [editOnOpen, setEditOnOpen] = useState(false);
  const [naming, setNaming] = useState<{ kind: "folder" } | { kind: "rename"; item: SpaceItem } | null>(null);
  const [newOpen, setNewOpen] = useState(false);
  const [uploading, setUploading] = useState(0);
  const [restoring, setRestoring] = useState<string | null>(null);
  const [undoing, setUndoing] = useState(false);
  /** A load has succeeded; until then a failed load shows only the problem, never an empty Space. */
  const [loaded, setLoaded] = useState(false);
  const newBox = useRef<HTMLDivElement>(null);
  const fileInput = useRef<HTMLInputElement>(null);
  const pendingOpen = useRef(openId);
  useDismiss(newOpen, newBox, () => setNewOpen(false));

  useEffect(() => {
    let current = true;
    setLoading(true);
    Promise.all([api<SpaceItem[]>(`${base}/items`), api<SpaceItem[]>(`${base}/trash`)])
      .then(([active, trash]) => {
        if (!current) return;
        setItems(active);
        setTrashed(trash);
        setLoaded(true);
        setError("");
        const wanted = pendingOpen.current && active.find((item) => item.id === pendingOpen.current);
        pendingOpen.current = undefined;
        if (wanted) {
          setEditOnOpen(false);
          setOpenItem(wanted);
        }
      })
      .catch((e) => { if (current) setError(e); })
      .finally(() => { if (current) setLoading(false); });
    return () => { current = false; };
  }, [base, revision]);

  // Pick up what the agent saved without a refresh button: look again on focus and every few seconds.
  useEffect(() => {
    let current = true;
    const refresh = () => {
      if (document.visibilityState === "hidden") return;
      Promise.all([api<SpaceItem[]>(`${base}/items`), api<SpaceItem[]>(`${base}/trash`)])
        .then(([active, trash]) => {
          if (!current) return;
          setItems(active);
          setTrashed(trash);
          setLoaded(true);
        })
        // A quiet check that fails leaves the last list in place; the next one tries again.
        .catch(() => {});
    };
    const timer = setInterval(refresh, REFRESH_MS);
    window.addEventListener("focus", refresh);
    document.addEventListener("visibilitychange", refresh);
    return () => {
      current = false;
      clearInterval(timer);
      window.removeEventListener("focus", refresh);
      document.removeEventListener("visibilitychange", refresh);
    };
  }, [base]);

  // A folder that disappears (trashed elsewhere) drops back to the top level.
  useEffect(() => {
    if (folderId && !loading && !items.some((item) => item.id === folderId)) setFolderId(null);
  }, [items, folderId, loading]);

  function changeLayout(next: Layout) {
    setLayout(next);
    try { localStorage.setItem(LAYOUT_KEY, next); } catch { /* per-browser preference only */ }
  }
  function replace(item: SpaceItem) {
    setItems((rows) => rows.some((row) => row.id === item.id)
      ? rows.map((row) => row.id === item.id ? item : row) : [item, ...rows]);
    setOpenItem((current) => current?.id === item.id ? item : current);
  }
  async function act(action: () => Promise<void>) {
    setError("");
    setNotice(null);
    try {
      await action();
    } catch (e) {
      setError(retryable(e, () => void act(action)));
    }
  }
  const update = (item: SpaceItem, change: Record<string, unknown>) =>
    api<SpaceItem>(`${base}/items/${encodeURIComponent(item.id)}`, change, "PUT").then(replace);
  const restore = (item: SpaceItem) =>
    api<SpaceItem>(`${base}/items/${encodeURIComponent(item.id)}/restore`, {}, "POST");

  function showSection(next: SpaceSection) {
    setSection(next);
    setOpenItem(null);
    if (next === "items") setFolderId(null);
  }
  function open(item: SpaceItem) {
    if (item.type === "folder") {
      setSection("items");
      setFilter("all");
      setQuery("");
      setFolderId(item.id);
      setOpenItem(null);
      return;
    }
    setEditOnOpen(false);
    setOpenItem(item);
  }
  async function newPage() {
    setNewOpen(false);
    await act(async () => {
      const page = await api<SpaceItem>(`${base}/pages`, { title: "Untitled page", markdown: "", parent_id: folderId }, "POST");
      replace(page);
      setEditOnOpen(true);
      setOpenItem(page);
    });
  }
  async function upload(files: FileList | null) {
    if (!files?.length) return;
    const list = [...files];
    setUploading((n) => n + list.length);
    await act(async () => {
      for (const file of list) {
        try {
          const body = new FormData();
          body.append("asset_id", randomUuid());
          body.append("file", file);
          if (folderId) body.append("folder_id", folderId);
          await api<{ id: string }>(`${agentPath(agentKey)}/assets`, body, "POST");
        } finally {
          setUploading((n) => n - 1);
        }
      }
      setNotice({ text: list.length === 1 ? `Uploaded "${list[0].name}".` : `Uploaded ${list.length} files.` });
      setRevision((n) => n + 1);
    });
  }
  async function moveToTrash(item: SpaceItem) {
    // Remember the whole folder now: restoring a folder alone doesn't bring back what was inside it.
    const inside = subtreeOf(items, item);
    await act(async () => {
      await api<void>(`${base}/items/${encodeURIComponent(item.id)}`, undefined, "DELETE");
      if (openItem && inside.some((entry) => entry.id === openItem.id)) setOpenItem(null);
      setNotice({ text: "Moved to Trash.", undo: inside });
      setRevision((n) => n + 1);
    });
  }
  async function undoTrash(inside: SpaceItem[]) {
    setUndoing(true);
    setError("");
    try {
      // Parents first, so each item has somewhere to go back to.
      for (const entry of inside) {
        const back = await restore(entry);
        if (back.parent_id !== entry.parent_id) {
          await api<SpaceItem>(`${base}/items/${encodeURIComponent(entry.id)}`, { parent_id: entry.parent_id }, "PUT");
        }
      }
      setNotice(null);
      setRevision((n) => n + 1);
    } catch (e) {
      setNotice(null);
      setError(retryable(e, () => void undoTrash(inside)));
      setRevision((n) => n + 1);
    } finally {
      setUndoing(false);
    }
  }
  async function restoreRow(item: SpaceItem) {
    setRestoring(item.id);
    await act(async () => {
      await restore(item);
      setNotice({ text: `Restored "${item.title}".` });
      setRevision((n) => n + 1);
    });
    setRestoring(null);
  }

  const trail = folderTrail(items, folderId);
  const folder = trail.at(-1) ?? null;
  const firstLoadFailed = !loaded && !loading;
  const inTrash = section === "trash";
  const flat = isFlat(section, filter, query);
  const rows = inTrash ? trashRows(trashed, query) : visibleItems(items, section, filter, query, folderId);
  const pinnedCount = items.filter((item) => item.pinned).length;
  const heading = spaceHeading(section, filter, query, folder);
  const now = new Date();
  const meta = (item: SpaceItem) => itemMeta(item, now, flat && !inTrash ? itemPlace(items, item) : undefined);

  function menuFor(item: SpaceItem) {
    return (
      <ItemMenu agentKey={agentKey} item={item} items={items}
        onOpen={() => open(item)}
        onRename={() => setNaming({ kind: "rename", item })}
        onPin={() => void act(() => update(item, { pinned: !item.pinned }))}
        onMove={(parentId) => void act(async () => {
          await update(item, { parent_id: parentId });
          setNotice({ text: `Moved "${item.title}".` });
        })}
        onTrash={() => void moveToTrash(item)} />
    );
  }

  function renderRow(item: SpaceItem, depth = 0): React.ReactNode {
    const kids = !flat && item.type === "page" ? childrenOf(items, item.id) : [];
    const isOpen = expanded.has(item.id);
    return (
      <div key={item.id} className="item-group">
        <div className={`item-row ${inTrash ? "is-trashed" : ""}`} style={{ paddingLeft: depth * 24 }}>
          <span className="item-expander">
            {kids.length > 0 && (
              <button className="icon" aria-label={isOpen ? `Hide pages inside ${item.title}` : `Show pages inside ${item.title}`}
                aria-expanded={isOpen}
                onClick={() => setExpanded((current) => {
                  const next = new Set(current);
                  if (isOpen) next.delete(item.id); else next.add(item.id);
                  return next;
                })}>
                {isOpen ? <ChevronDown size={15} /> : <ChevronRight size={15} />}
              </button>
            )}
          </span>
          <button className="item-open" disabled={inTrash} onClick={() => open(item)}>
            <span className={`item-icon is-${item.type}`}><ItemIcon agentKey={agentKey} item={item} /></span>
            <span className="item-text">
              <strong>{item.title}</strong>
              <span>{meta(item)}</span>
            </span>
          </button>
          {item.pinned && !inTrash && <Pin size={14} className="item-pin" aria-label="Pinned" />}
          {inTrash ? (
            <Button className="item-restore" busy={restoring === item.id} disabled={restoring !== null && restoring !== item.id}
              aria-label={`Restore ${item.title}`} onClick={() => void restoreRow(item)}>Restore</Button>
          ) : menuFor(item)}
        </div>
        {isOpen && kids.map((child) => renderRow(child, depth + 1))}
      </div>
    );
  }

  return (
    <section className="space-library" aria-labelledby="space-title">
      <ScreenHeader
        id="space-title"
        actions={openItem ? undefined : (
          <>
            <label className="search-field space-search">
              <Search size={16} />
              <span className="sr-only">Search Space</span>
              <input type="search" placeholder="Search" value={query} onChange={(event) => setQuery(event.target.value)} />
            </label>
            {!inTrash && (
              <div className="space-new" ref={newBox}>
                <button className="primary" aria-haspopup="menu" aria-expanded={newOpen}
                  onClick={() => setNewOpen(!newOpen)}>
                  <Plus size={15} />New
                </button>
                {newOpen && (
                  <div className="menu" role="menu">
                    <button role="menuitem" onClick={() => void newPage()}><FileText size={14} />New page</button>
                    <button role="menuitem" onClick={() => { setNewOpen(false); setNaming({ kind: "folder" }); }}>
                      <FolderPlus size={14} />New folder
                    </button>
                    <hr />
                    <button role="menuitem" onClick={() => { setNewOpen(false); fileInput.current?.click(); }}>
                      <Upload size={14} />Upload files
                    </button>
                  </div>
                )}
                <input ref={fileInput} type="file" multiple hidden
                  onChange={(event) => { void upload(event.target.files); event.target.value = ""; }} />
              </div>
            )}
          </>
        )}
      >
        Space
      </ScreenHeader>
      <aside className="space-panel" aria-label="Space sections">
        <nav className="space-panel-nav">
          <button className={section === "items" && !folderId && !openItem ? "selected" : ""} onClick={() => showSection("items")}>
            <Files size={16} />Your items
          </button>
          <button className={section === "pinned" && !openItem ? "selected" : ""} onClick={() => showSection("pinned")}>
            <Pin size={16} />Pinned{pinnedCount > 0 && <span className="count">{pinnedCount}</span>}
          </button>
        </nav>
        <nav className="space-panel-nav space-panel-foot">
          <button className={inTrash ? "selected" : ""} onClick={() => showSection("trash")}>
            <Trash2 size={16} />Trash{trashed.length > 0 && <span className="count">{trashed.length}</span>}
          </button>
        </nav>
      </aside>
      <div className="space-main">
        {openItem ? (
          <SpaceItemView
            key={openItem.id}
            agentKey={agentKey}
            item={openItem}
            items={items}
            startEditing={editOnOpen}
            onBack={() => setOpenItem(null)}
            onOpen={open}
            onSaved={replace}
          />
        ) : (
          <div className="space-inner">
            <header className="space-head">
              <div className="space-title">
                {trail.length > 0 && !flat && (
                  <nav className="space-crumbs" aria-label="Folder path">
                    <button onClick={() => setFolderId(null)}>Your items</button>
                    {trail.slice(0, -1).map((crumb) => (
                      <span key={crumb.id}><ChevronRight size={13} aria-hidden="true" />
                        <button onClick={() => setFolderId(crumb.id)}>{crumb.title}</button></span>
                    ))}
                  </nav>
                )}
                <h2 className={trail.length > 0 && !flat ? undefined : "sr-only"}>{heading}</h2>
              </div>
            </header>
            {!inTrash && (
              <div className="space-toolbar">
                {section === "items" && (
                  <label className="space-filter">
                    Show
                    <select value={filter} onChange={(event) => setFilter(event.target.value as SpaceFilter)}>
                      {SPACE_FILTERS.map((entry) => <option key={entry.id} value={entry.id}>{entry.label}</option>)}
                    </select>
                  </label>
                )}
                <Choice label="Layout" className="space-layout" options={LAYOUTS} value={layout} onChange={changeLayout} />
              </div>
            )}
            <ProblemMessage error={error}
              onRetry={isRetryable(error) ? undefined : () => setRevision((n) => n + 1)}
              onDismiss={firstLoadFailed ? undefined : () => setError("")} />
            {notice && (
              <Notice tone="success" onDismiss={undoing ? undefined : () => setNotice(null)}
                actions={notice.undo && (
                  <Button busy={undoing} onClick={() => void undoTrash(notice.undo!)}>Undo</Button>
                )}>
                {notice.text}
              </Notice>
            )}
            {uploading > 0 && <Loading>{uploading === 1 ? "Uploading 1 file…" : `Uploading ${uploading} files…`}</Loading>}
            {inTrash && rows.length > 0 && (
              <p className="field-hint">Restore a folder or page before the pages inside it.</p>
            )}
            {loading && !items.length && !trashed.length ? (
              <Loading>Loading Space…</Loading>
            ) : firstLoadFailed ? null : rows.length === 0 ? (
              <EmptyState action={section === "items" && filter === "all" && !query.trim() && (
                <Button variant="primary" onClick={() => void newPage()}><Plus size={15} />New page</Button>
              )}>
                {spaceEmptyText(section, filter, query, folder)}
              </EmptyState>
            ) : layout === "grid" && !inTrash ? (
              <div className="item-grid">
                {rows.map((item) => (
                  <div key={item.id} className="item-card">
                    <button className="item-card-open" onClick={() => open(item)}>
                      <span className={`item-card-art is-${item.type}`}><ItemIcon agentKey={agentKey} item={item} size={30} /></span>
                      <span className="item-text">
                        <strong>{item.title}</strong>
                        <span>{meta(item)}</span>
                      </span>
                    </button>
                    {item.pinned && <Pin size={13} className="item-pin" aria-label="Pinned" />}
                    {menuFor(item)}
                  </div>
                ))}
              </div>
            ) : (
              <div className="item-list">{rows.map((item) => renderRow(item))}</div>
            )}
          </div>
        )}
      </div>
      {naming && <NameDialog
        title={naming.kind === "folder" ? "New folder" : `Rename "${naming.item.title}"`}
        initial={naming.kind === "folder" ? "" : naming.item.title}
        onSave={async (name) => {
          if (naming.kind === "folder") {
            replace(await api<SpaceItem>(`${base}/folders`, { title: name, parent_id: folderId }, "POST"));
          } else {
            await update(naming.item, { title: name });
          }
        }}
        onClose={() => setNaming(null)}
      />}
    </section>
  );
}
