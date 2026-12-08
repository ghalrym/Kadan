import { useEffect, useMemo, useRef, useState } from "react";
import {
  Bookmark,
  CalendarDays,
  FolderKanban,
  History,
  Layers,
  Pin,
  RotateCcw,
  Search,
  ShieldCheck,
  SlidersHorizontal,
  User,
} from "lucide-react";
import ConfirmDialog from "../kadan/ConfirmDialog";
import { busyLabel } from "../kadan/confirmLabels";
import ProblemMessage from "../kadan/ProblemMessage";
import { retryable } from "../kadan/problem";
import { EmptyState, Loading, Notice } from "../kadan/ui";
import type { MemoryObservation, MemoryType, ProfileSlot, Resource } from "../kadan/types";
import { formatWhen, getJson, kadanPath, sendJson, storagePath, useAction, type Agent } from "./api";

type MemoryFilter =
  | "all"
  | "always"
  | "about"
  | "preferences"
  | "projects"
  | "rules"
  | "notes"
  | "history";

const MEMORY_TYPE_OPTIONS: { value: MemoryType; label: string }[] = [
  { value: "identity", label: "About you" },
  { value: "person", label: "Person" },
  { value: "preference", label: "Preference" },
  { value: "project", label: "Project or setup" },
  { value: "correction", label: "Rule or correction" },
  { value: "event", label: "Event" },
  { value: "fact", label: "General note" },
];

const FILTERS: { id: MemoryFilter; label: string; icon: typeof Layers }[] = [
  { id: "all", label: "All", icon: Layers },
  { id: "always", label: "Always remembered", icon: Pin },
  { id: "about", label: "About you", icon: User },
  { id: "preferences", label: "Preferences", icon: SlidersHorizontal },
  { id: "projects", label: "Projects", icon: FolderKanban },
  { id: "rules", label: "Rules", icon: ShieldCheck },
  { id: "notes", label: "Notes & events", icon: CalendarDays },
  { id: "history", label: "Past history", icon: History },
];

function isAlwaysRemembered(memory: Resource): boolean {
  if (memory.valid_until) return false;
  return Boolean(
    memory.profile_slot || memory.tags.some((tag) => tag.trim().toLowerCase() === "core"),
  );
}

function defaultSlotForType(memoryType: MemoryType): ProfileSlot {
  if (memoryType === "preference") return "preferences";
  if (memoryType === "project") return "projects";
  if (memoryType === "correction") return "corrections";
  return "identity";
}

function typeMeta(memoryType: MemoryType | undefined): {
  label: string;
  tone: string;
  Icon: typeof Bookmark;
} {
  switch (memoryType) {
    case "identity":
    case "person":
      return { label: memoryType === "person" ? "Person" : "About you", tone: "about", Icon: User };
    case "preference":
      return { label: "Preference", tone: "pref", Icon: SlidersHorizontal };
    case "project":
      return { label: "Project", tone: "project", Icon: FolderKanban };
    case "correction":
      return { label: "Rule", tone: "rule", Icon: ShieldCheck };
    case "event":
      return { label: "Event", tone: "note", Icon: CalendarDays };
    default:
      return { label: "Note", tone: "note", Icon: Bookmark };
  }
}

function matchesFilter(memory: Resource, filter: MemoryFilter): boolean {
  const isSuperseded = Boolean(memory.valid_until);
  if (filter === "history") return isSuperseded;
  if (isSuperseded) return false;
  if (filter === "all") return true;
  if (filter === "always") return isAlwaysRemembered(memory);
  const kind = memory.memory_type ?? "fact";
  if (filter === "about") return kind === "identity" || kind === "person";
  if (filter === "preferences") return kind === "preference";
  if (filter === "projects") return kind === "project";
  if (filter === "rules") return kind === "correction";
  return kind === "fact" || kind === "event";
}

function MemoryEditor({
  agent,
  memory,
  onSaved,
  onForgotten,
  onClose,
}: {
  agent: Agent;
  memory: Resource;
  onSaved: (memory: Resource) => void;
  onForgotten: () => void;
  onClose: () => void;
}) {
  const [title, setTitle] = useState(memory.title);
  const [markdown, setMarkdown] = useState(memory.markdown);
  const [memoryType, setMemoryType] = useState<MemoryType>(memory.memory_type ?? "fact");
  const [alwaysRemember, setAlwaysRemember] = useState(isAlwaysRemembered(memory));
  const [base, setBase] = useState(memory);
  const [confirmForget, setConfirmForget] = useState(false);
  const action = useAction();

  const isSuperseded = Boolean(base.valid_until);
  const changed =
    title.trim() !== base.title ||
    markdown !== base.markdown ||
    memoryType !== (base.memory_type ?? "fact") ||
    alwaysRemember !== isAlwaysRemembered(base);

  // **Try again** saves what is typed now on top of the version loaded now.
  const latest = useRef({
    title,
    markdown,
    memoryType,
    alwaysRemember,
    version: base.version,
  });
  useEffect(() => {
    latest.current = { title, markdown, memoryType, alwaysRemember, version: base.version };
  });

  async function save(restoreCurrent = false) {
    const {
      title: curTitle,
      markdown: curMarkdown,
      memoryType: curType,
      alwaysRemember: curAlways,
      version,
    } = latest.current;
    await action.run(async () => {
      try {
        const payload: Record<string, unknown> = {
          title: curTitle.trim(),
          markdown: curMarkdown,
          expected_version: version,
          memory_type: curType,
          profile_slot: curAlways ? defaultSlotForType(curType) : null,
          pinned: curAlways,
        };
        if (restoreCurrent) {
          payload.valid_until = null;
        }
        const saved = await sendJson<Resource>(
          `${kadanPath(agent.key)}/memories/${memory.id}`,
          "PUT",
          payload,
        );
        setBase(saved);
        onSaved(saved);
      } catch (error) {
        const fresh = await getJson<Resource>(
          `${kadanPath(agent.key)}/memories/${memory.id}`,
        ).catch(() => null);
        if (fresh) setBase(fresh);
        throw retryable(error, () => void save(restoreCurrent));
      }
    });
  }

  return (
    <section className="page-card agent-editor" aria-label={`Memory: ${memory.title}`}>
      {isSuperseded && (
        <div className="memory-superseded-banner" role="status">
          <History size={16} aria-hidden="true" />
          <span>
            Replaced {formatWhen(base.valid_until!)}. {agent.name} no longer treats this as current.
          </span>
          <button
            className="button"
            disabled={action.busy}
            onClick={() => void save(true)}
          >
            <RotateCcw size={14} aria-hidden="true" /> Make current again
          </button>
        </div>
      )}
      <label>
        Title
        <input
          value={title}
          maxLength={500}
          disabled={action.busy}
          onChange={(event) => setTitle(event.target.value)}
        />
      </label>
      <div className="memory-editor-row">
        <label>
          Category
          <select
            value={memoryType}
            disabled={action.busy}
            onChange={(event) => setMemoryType(event.target.value as MemoryType)}
          >
            {MEMORY_TYPE_OPTIONS.map((opt) => (
              <option key={opt.value} value={opt.value}>
                {opt.label}
              </option>
            ))}
          </select>
        </label>
        <label className="memory-toggle">
          <input
            type="checkbox"
            checked={alwaysRemember}
            disabled={action.busy || isSuperseded}
            onChange={(event) => setAlwaysRemember(event.target.checked)}
          />
          <span>
            <strong>Always remember</strong>
            <small>Keep this loaded at the start of every chat and call.</small>
          </span>
        </label>
      </div>
      <label>
        What {agent.name} remembers
        <textarea
          rows={8}
          value={markdown}
          disabled={action.busy}
          onChange={(event) => setMarkdown(event.target.value)}
        />
      </label>
      {base.entities && base.entities.length > 0 && (
        <div className="memory-entities-row" aria-label="Related topics">
          <small>Topics:</small>
          {base.entities.map((entity) => (
            <span key={entity} className="memory-entity-chip">
              {entity}
            </span>
          ))}
        </div>
      )}
      <p className="field-hint">
        Changes take effect on {agent.name}’s next reply.
        {base.valid_from ? ` Recorded ${formatWhen(base.valid_from)}.` : ""} Last saved{" "}
        {formatWhen(base.updated_at)}.
      </p>
      <ProblemMessage
        error={action.error}
        about={{ item: "memory" }}
        retrying={action.busy}
        onDismiss={() => action.setError("")}
      />
      <div className="agent-editor-actions">
        <button
          className="button danger"
          disabled={action.busy}
          onClick={() => setConfirmForget(true)}
        >
          Move to Trash
        </button>
        <span className="agent-spacer" />
        <button disabled={action.busy} onClick={onClose}>
          Close
        </button>
        <button
          className="primary"
          disabled={action.busy || !changed || !title.trim()}
          onClick={() => void save(false)}
        >
          {action.busy ? busyLabel("Save") : "Save"}
        </button>
      </div>
      {confirmForget && (
        <ConfirmDialog
          title={`Move "${base.title}" to Trash?`}
          message={`${agent.name} forgets this memory until you restore it.`}
          confirm="Move to Trash"
          onConfirm={() =>
            action.run(async () => {
              await sendJson(
                `${storagePath(agent.key)}/resources/${memory.id}?expected_version=${base.version}`,
                "DELETE",
              );
              onForgotten();
            })
          }
          onClose={() => setConfirmForget(false)}
        />
      )}
    </section>
  );
}

const MEMORY_PAGE_SIZE = 200;
const MAX_MEMORY_PAGES = 50;

async function loadAllMemories(
  agentKey: string,
  query: string,
  signal: AbortSignal,
): Promise<Resource[]> {
  const base = `${kadanPath(agentKey)}/memories`;
  const encodedQuery = encodeURIComponent(query.trim());
  const rows: Resource[] = [];
  const seen = new Set<string>();
  for (let pageIndex = 0; pageIndex < MAX_MEMORY_PAGES; pageIndex += 1) {
    const offset = pageIndex * MEMORY_PAGE_SIZE;
    const url = `${base}?limit=${MEMORY_PAGE_SIZE}&offset=${offset}&include_superseded=true&q=${encodedQuery}`;
    const page = await getJson<Resource[]>(url, signal);
    let added = 0;
    for (const item of page) {
      if (seen.has(item.id)) continue;
      seen.add(item.id);
      rows.push(item);
      added += 1;
    }
    if (page.length < MEMORY_PAGE_SIZE || added === 0) break;
  }
  return rows;
}

export default function AgentMemories({ agent }: { agent: Agent }) {
  const [query, setQuery] = useState("");
  const [filter, setFilter] = useState<MemoryFilter>("all");
  const [memories, setMemories] = useState<Resource[] | null>(null);
  const [visibleState, setVisibleState] = useState<{ scope: string; limit: number }>({
    scope: "",
    limit: MEMORY_PAGE_SIZE,
  });
  const [observations, setObservations] = useState<MemoryObservation[]>([]);
  const [error, setError] = useState<unknown>("");
  const [open, setOpen] = useState<Resource | null>(null);
  const [notice, setNotice] = useState("");
  const [refresh, setRefresh] = useState(0);

  const listScope = `${agent.key}\0${filter}\0${query}`;
  const visibleLimit =
    visibleState.scope === listScope ? visibleState.limit : MEMORY_PAGE_SIZE;

  useEffect(() => {
    const controller = new AbortController();
    const timer = setTimeout(() => {
      loadAllMemories(agent.key, query, controller.signal)
        .then((rows) => {
          if (!controller.signal.aborted) {
            setMemories(rows);
            setError("");
          }
        })
        .catch((failure) => !controller.signal.aborted && setError(failure));
    }, 200);
    return () => {
      controller.abort();
      clearTimeout(timer);
    };
  }, [agent.key, query, refresh]);

  useEffect(() => {
    const controller = new AbortController();
    getJson<MemoryObservation[]>(
      `${kadanPath(agent.key)}/memory-observations?limit=20`,
      controller.signal,
    )
      .then((rows) => setObservations(Array.isArray(rows) ? rows : []))
      .catch(() => {
        if (!controller.signal.aborted) setObservations([]);
      });
    return () => controller.abort();
  }, [agent.key, refresh]);

  const counts = useMemo(() => {
    const out: Record<MemoryFilter, number> = {
      all: 0,
      always: 0,
      about: 0,
      preferences: 0,
      projects: 0,
      rules: 0,
      notes: 0,
      history: 0,
    };
    if (!memories) return out;
    for (const mem of memories) {
      for (const f of FILTERS) {
        if (matchesFilter(mem, f.id)) out[f.id] += 1;
      }
    }
    return out;
  }, [memories]);

  const visible = useMemo(
    () => (memories ? memories.filter((mem) => matchesFilter(mem, filter)) : null),
    [memories, filter],
  );

  return (
    <div className="agent-data">
      <p className="field-hint">
        {agent.name} learns as you chat, keeps important details loaded automatically, and retires
        outdated facts to Past history. You can read, edit, or move any memory to Trash.
      </p>
      <div className="memory-filters" role="tablist" aria-label="Memory categories">
        {FILTERS.map((item) => {
          const Icon = item.icon;
          const active = filter === item.id;
          return (
            <button
              key={item.id}
              type="button"
              role="tab"
              aria-selected={active}
              className={`memory-pill${active ? " active" : ""}`}
              onClick={() => setFilter(item.id)}
            >
              <Icon size={14} aria-hidden="true" />
              <span>{item.label}</span>
              {memories && counts[item.id] > 0 && (
                <strong className="memory-pill-count">{counts[item.id]}</strong>
              )}
            </button>
          );
        })}
      </div>
      <label className="agent-search">
        <Search size={15} aria-hidden="true" />
        <input
          type="search"
          placeholder="Search memories"
          aria-label="Search memories"
          value={query}
          onChange={(event) => setQuery(event.target.value)}
        />
      </label>
      {notice && (
        <Notice tone="success" onDismiss={() => setNotice("")}>
          {notice}
        </Notice>
      )}
      <ProblemMessage error={error} onRetry={() => setRefresh((value) => value + 1)} />
      {open && (
        <MemoryEditor
          key={open.id}
          agent={agent}
          memory={open}
          onSaved={(saved) => {
            setNotice(`Saved “${saved.title}”.`);
            setMemories((rows) =>
              rows?.map((row) => (row.id === saved.id ? saved : row)) ?? rows,
            );
          }}
          onForgotten={() => {
            setNotice(`Moved “${open.title}” to Trash. You can restore it there.`);
            setOpen(null);
            setRefresh((value) => value + 1);
          }}
          onClose={() => setOpen(null)}
        />
      )}
      {!visible && !error && <Loading>Loading memories…</Loading>}
      {visible && visible.length === 0 && (
        <EmptyState>
          {query
            ? "No memories match that search."
            : filter === "history"
              ? "No outdated memories have been replaced yet."
              : filter === "all"
                ? `${agent.name} hasn’t saved any memories yet.`
                : "No memories in this category yet."}
        </EmptyState>
      )}
      {visible && visible.length > 0 && (
        <>
          <ul className="agent-list">
            {visible.slice(0, visibleLimit).map((memory) => {
              const meta = typeMeta(memory.memory_type);
              const BadgeIcon = meta.Icon;
              const always = isAlwaysRemembered(memory);
              return (
                <li key={memory.id}>
                  <button
                    className={open?.id === memory.id ? "selected" : ""}
                    onClick={() => setOpen(memory)}
                  >
                    <div className="memory-row-head">
                      <strong>{memory.title}</strong>
                      <span className={`memory-badge tone-${meta.tone}`}>
                        <BadgeIcon size={12} aria-hidden="true" />
                        {meta.label}
                      </span>
                      {always && (
                        <span className="memory-badge tone-always">
                          <Pin size={11} aria-hidden="true" />
                          Always remembered
                        </span>
                      )}
                      {memory.valid_until && (
                        <span className="memory-badge tone-history">
                          <History size={11} aria-hidden="true" />
                          Replaced
                        </span>
                      )}
                    </div>
                    <span>{memory.markdown.replace(/\s+/g, " ").slice(0, 160)}</span>
                    <small>
                      {memory.valid_until
                        ? `Replaced ${formatWhen(memory.valid_until)}`
                        : formatWhen(memory.updated_at)}
                    </small>
                  </button>
                </li>
              );
            })}
          </ul>
          {visible.length > visibleLimit && (
            <div className="agent-editor-actions">
              <button
                type="button"
                className="button"
                onClick={() =>
                  setVisibleState((current) => ({
                    scope: listScope,
                    limit:
                      (current.scope === listScope ? current.limit : MEMORY_PAGE_SIZE) +
                      MEMORY_PAGE_SIZE,
                  }))
                }
              >
                Show more memories ({(visible.length - visibleLimit).toLocaleString("en-US")} remaining)
              </button>
            </div>
          )}
        </>
      )}
      {observations.length > 0 && (filter === "all" || filter === "history") && (
        <section className="page-card memory-timeline" aria-label="Recent timeline">
          <div className="memory-timeline-head">
            <CalendarDays size={15} aria-hidden="true" />
            <h3>Recent timeline</h3>
          </div>
          <p className="field-hint">
            Dated highlights {agent.name} keeps in mind across recent conversations.
          </p>
          <ul className="memory-timeline-list">
            {observations.slice(0, 10).map((obs) => (
              <li key={obs.id}>
                <time>{obs.observed_date}</time>
                <span>{obs.content}</span>
              </li>
            ))}
          </ul>
        </section>
      )}
    </div>
  );
}
