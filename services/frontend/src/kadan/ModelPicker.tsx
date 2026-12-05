import { useCallback, useLayoutEffect, useMemo, useRef, useState } from "react";
import { Check, Search, Settings, Star } from "lucide-react";
import { ProblemDetails } from "./ProblemMessage";
import { Notice } from "./ui";
import ProviderIcon from "./ProviderIcon";
import { usePopover } from "./popover";
import {
  dedupeLocalHarnesses,
  describeHarnessUnavailableOnMachine,
  harnessMachineStatus,
  type WorkHarness,
  type WorkHarnessModel,
} from "./work";

const FAVORITES_KEY = "kadan:work:favoriteModels";
const FAVORITES_RAIL = "favorites";

const EFFORT_LABELS: Record<string, string> = {
  minimal: "Minimal",
  low: "Low",
  medium: "Medium",
  high: "High",
  xhigh: "Extra high",
  max: "Max",
  ultra: "Ultra",
};

function effortLabel(level: string): string {
  return EFFORT_LABELS[level] ?? level.charAt(0).toUpperCase() + level.slice(1);
}

/** The model's reasoning setting, e.g. `effort` or `reasoning_effort`. */
function effortKey(model: WorkHarnessModel | null | undefined): string | null {
  if (!model?.options) return null;
  const key = Object.keys(model.options).find((k) => /effort|reasoning/i.test(k));
  return key && (model.options[key]?.length ?? 0) > 0 ? key : null;
}

function defaultEffort(
  levels: string[],
  model?: WorkHarnessModel | null,
  key?: string | null,
): string | null {
  const configured = key ? model?.default_options?.[key] : undefined;
  if (configured && levels.includes(configured)) return configured;
  if (levels.includes("medium")) return "medium";
  return levels[0] ?? null;
}

function harnessModels(harness: WorkHarness): WorkHarnessModel[] {
  if (harness.models.length > 0) return harness.models;
  if (harness.auth.status !== "ready") return [];
  return [{ id: harness.default_model ?? "", label: harness.display_name, description: "", options: {} }];
}

function modelKey(harnessId: string, modelId: string | null | undefined): string {
  return `${harnessId}::${modelId ?? ""}`;
}

function readFavorites(): Set<string> {
  try {
    const raw = typeof localStorage !== "undefined" ? localStorage.getItem(FAVORITES_KEY) : null;
    const parsed = raw ? JSON.parse(raw) : [];
    return new Set(Array.isArray(parsed) ? parsed.filter((v) => typeof v === "string") : []);
  } catch {
    return new Set();
  }
}

function writeFavorites(favorites: Set<string>): void {
  try {
    localStorage.setItem(FAVORITES_KEY, JSON.stringify([...favorites]));
  } catch {
    // Favorites are a convenience; ignore storage errors.
  }
}

interface Item {
  key: string;
  harness: WorkHarness;
  model: WorkHarnessModel;
  ready: boolean;
}

interface Props {
  harnesses: WorkHarness[];
  harnessId: string;
  modelId: string | null;
  options: Record<string, unknown>;
  machineName?: string | null;
  disabled?: boolean;
  onChange: (harnessId: string, modelId: string | null, options: Record<string, unknown>) => void;
  onOpenSettings?: () => void;
  /** Lets something else, such as a menu, open the picker as well as its own button. */
  open?: boolean;
  onOpenChange?: (open: boolean) => void;
}

function fallbackModelLabel(modelId: string): string {
  if (modelId.startsWith("qwen4-")) {
    if (modelId.includes("-q2-")) return "Qwen 4 35B (Compact)";
    if (modelId.includes("-q8-")) return "Qwen 4 35B (Higher quality)";
    return "Qwen 4 35B";
  }
  if (modelId.startsWith("inkling-")) {
    return modelId.includes("q8-0") ? "Inkling 2 Mini (Q8)" : "Inkling 2 Mini";
  }
  return modelId;
}

export default function ModelPicker({
  harnesses: rawHarnesses,
  harnessId,
  modelId,
  options,
  machineName,
  disabled,
  onChange,
  onOpenSettings,
  open: openProp,
  onOpenChange,
}: Props) {
  const harnesses = useMemo(() => dedupeLocalHarnesses(rawHarnesses), [rawHarnesses]);
  const [openState, setOpenState] = useState(false);
  const [rail, setRail] = useState(harnessId);
  const [query, setQuery] = useState("");
  const [highlight, setHighlight] = useState(0);
  const [favorites, setFavorites] = useState<Set<string>>(() => readFavorites());
  const [indicatorTop, setIndicatorTop] = useState<number | null>(null);
  const rootRef = useRef<HTMLDivElement>(null);
  const railRef = useRef<HTMLDivElement>(null);
  const searchRef = useRef<HTMLInputElement>(null);

  const controlled = openProp !== undefined;
  const open = controlled ? openProp : openState;
  const setOpen = useCallback(
    (next: boolean) => {
      if (!controlled) setOpenState(next);
      onOpenChange?.(next);
    },
    [controlled, onOpenChange],
  );
  const close = useCallback(() => setOpen(false), [setOpen]);
  const placement = usePopover(open, close, rootRef, 420);

  const currentHarness =
    harnesses.find((h) => h.id === harnessId) ??
    ((harnessId === "inkling" || harnessId === "kadan")
      ? harnesses.find((h) => h.id === "kadan" || h.id === "inkling") ?? null
      : null);
  const matchedModel =
    (currentHarness &&
      (modelId
        ? harnessModels(currentHarness).find((m) => (m.id || null) === modelId)
        : harnessModels(currentHarness)[0])) ||
    null;
  const currentModel: WorkHarnessModel | null =
    matchedModel ??
    (modelId
      ? {
          id: modelId,
          label: fallbackModelLabel(modelId),
          description: "",
          options: {},
          available: false,
          unavailable_reason: "Offline",
        }
      : null);
  const currentKey = currentHarness ? modelKey(currentHarness.id, currentModel?.id || null) : "";
  const currentEffortKey = effortKey(currentModel);
  const currentEffort =
    currentEffortKey && typeof options[currentEffortKey] === "string"
      ? (options[currentEffortKey] as string)
      : null;

  const allItems = useMemo<Item[]>(
    () =>
      harnesses.flatMap((h) =>
        harnessModels(h).map((m) => ({
          key: modelKey(h.id, m.id || null),
          harness: h,
          model: m,
          ready: h.auth.status === "ready" && m.available !== false,
        })),
      ),
    [harnesses],
  );

  const needle = query.trim().toLowerCase();
  const searching = needle.length > 0;
  const items = searching
    ? allItems.filter(
        (item) =>
          item.model.label.toLowerCase().includes(needle) ||
          item.model.id.toLowerCase().includes(needle) ||
          item.harness.display_name.toLowerCase().includes(needle),
      )
    : rail === FAVORITES_RAIL
      ? allItems.filter((item) => favorites.has(item.key))
      : allItems.filter((item) => item.harness.id === rail);

  const railHarness = harnesses.find((h) => h.id === rail) ?? null;
  const activeItem = items[highlight] ?? allItems.find((i) => i.key === currentKey) ?? null;
  const activeEffortKey = effortKey(activeItem?.model);
  const activeLevels = activeEffortKey ? (activeItem?.model.options[activeEffortKey] ?? []) : [];
  const activeDefault = defaultEffort(activeLevels, activeItem?.model, activeEffortKey);
  const activeSelectedEffort =
    activeItem?.key === currentKey && currentEffort ? currentEffort : activeDefault;

  useLayoutEffect(() => {
    if (!open || !railRef.current) return;
    const target = railRef.current.querySelector<HTMLElement>(
      `[data-model-picker-provider="${searching ? "" : rail}"]`,
    );
    setIndicatorTop(target ? target.offsetTop + target.offsetHeight / 2 - 10 : null);
  }, [open, rail, searching, harnesses.length]);

  function openPicker() {
    if (disabled) return;
    const startRail = currentHarness?.id || harnessId || harnesses[0]?.id || FAVORITES_RAIL;
    setRail(startRail);
    setQuery("");
    const startItems = allItems.filter((i) => i.harness.id === startRail);
    setHighlight(Math.max(0, startItems.findIndex((i) => i.key === currentKey)));
    setOpen(true);
  }

  function selectRail(id: string) {
    setRail(id);
    setQuery("");
    const nextItems =
      id === FAVORITES_RAIL
        ? allItems.filter((i) => favorites.has(i.key))
        : allItems.filter((i) => i.harness.id === id);
    setHighlight(Math.max(0, nextItems.findIndex((i) => i.key === currentKey)));
    searchRef.current?.focus();
  }

  function choose(item: Item, effort?: string) {
    if (!item.ready) return;
    const key = effortKey(item.model);
    let nextOptions: Record<string, unknown> = {};
    if (key) {
      const levels = item.model.options[key] ?? [];
      const keep =
        effort ??
        (item.key === currentKey && currentEffort && levels.includes(currentEffort)
          ? currentEffort
          : null);
      if (keep && levels.includes(keep)) nextOptions = { [key]: keep };
    }
    onChange(item.harness.id, item.model.id || null, nextOptions);
    setOpen(false);
  }

  function toggleFavorite(key: string) {
    setFavorites((prev) => {
      const next = new Set(prev);
      if (next.has(key)) next.delete(key);
      else next.add(key);
      writeFavorites(next);
      return next;
    });
  }

  function onSearchKey(event: React.KeyboardEvent<HTMLInputElement>) {
    if (event.key === "ArrowDown") {
      event.preventDefault();
      setHighlight((i) => Math.min(items.length - 1, i + 1));
    } else if (event.key === "ArrowUp") {
      event.preventDefault();
      setHighlight((i) => Math.max(0, i - 1));
    } else if (event.key === "Enter") {
      event.preventDefault();
      const item = items[highlight];
      if (item) choose(item);
    } else if ((event.ctrlKey || event.metaKey) && /^[1-9]$/.test(event.key)) {
      const item = items[Number(event.key) - 1];
      if (item) {
        event.preventDefault();
        choose(item);
      }
    }
  }

  if (harnesses.length === 0) return null;

  const triggerName = currentModel?.label ?? currentHarness?.display_name ?? "Choose an AI model";
  const triggerEffort = currentEffortKey
    ? effortLabel(
        currentEffort ??
          defaultEffort(currentModel?.options[currentEffortKey] ?? [], currentModel, currentEffortKey) ??
          "",
      )
    : "";
  const statusHarness = activeItem?.harness ?? railHarness ?? currentHarness;
  const statusReady = statusHarness?.auth.status === "ready";

  const currentUnavailable = Boolean(
    currentHarness && (currentHarness.auth.status !== "ready" || currentModel?.available === false),
  );
  return (
    <div className="model-picker" ref={rootRef}>
      <button
        type="button"
        className={`model-picker-trigger ${open ? "is-open" : ""} ${currentUnavailable ? "is-unavailable" : ""}`}
        aria-haspopup="dialog"
        aria-expanded={open}
        aria-label={`AI model: ${triggerName}${triggerEffort ? ` ${triggerEffort}` : ""}`}
        title="Change AI model"
        disabled={disabled}
        onClick={() => (open ? setOpen(false) : openPicker())}
      >
        {currentHarness && <ProviderIcon harness={currentHarness.id} size={16} />}
        <span className="model-picker-trigger-name">{triggerName}</span>
        {triggerEffort && !currentUnavailable && (
          <span className="model-picker-trigger-effort">{triggerEffort}</span>
        )}
      </button>

      {open && (
        <div
          className={`model-picker-pop is-${placement}`}
          role="dialog"
          aria-label="Choose an AI model"
          data-model-picker-content="true"
        >
          <div className="model-picker-body">
            <div className="model-picker-rail" ref={railRef} role="toolbar" aria-orientation="vertical" aria-label="Coding tools">
              {indicatorTop !== null && (
                <span className="model-picker-indicator" style={{ top: indicatorTop }} aria-hidden="true" />
              )}
              <div data-model-picker-provider={FAVORITES_RAIL}>
                <button
                  type="button"
                  className="model-picker-rail-btn"
                  aria-label="Favorites"
                  title="Favorites"
                  aria-pressed={!searching && rail === FAVORITES_RAIL}
                  onClick={() => selectRail(FAVORITES_RAIL)}
                >
                  <Star size={18} fill="currentColor" />
                </button>
              </div>
              <span className="model-picker-rail-divider" aria-hidden="true" />
              {harnesses.map((h) => {
                const ready = h.auth.status === "ready";
                const label = ready ? h.display_name : `${h.display_name} · ${harnessMachineStatus(h).label}`;
                return (
                  <div key={h.id} data-model-picker-provider={h.id}>
                    <button
                      type="button"
                      className={`model-picker-rail-btn ${ready ? "" : "is-unavailable"}`}
                      aria-label={label}
                      title={label}
                      aria-pressed={!searching && rail === h.id}
                      onClick={() => selectRail(h.id)}
                    >
                      <ProviderIcon harness={h.id} size={20} />
                    </button>
                  </div>
                );
              })}
            </div>

            <div className="model-picker-main">
              <label className="model-picker-search">
                <Search size={15} aria-hidden="true" />
                <input
                  ref={searchRef}
                  autoFocus
                  type="text"
                  placeholder="Search AI models…"
                  aria-label="Search AI models"
                  value={query}
                  onChange={(event) => {
                    setQuery(event.target.value);
                    setHighlight(0);
                  }}
                  onKeyDown={onSearchKey}
                />
              </label>
              <div className="model-picker-list" role="listbox" aria-label="AI models">
                {!searching && railHarness && railHarness.auth.status !== "ready" && (
                  <Notice
                    tone="warning"
                    className="model-picker-note"
                    actions={onOpenSettings && (
                      <button
                        type="button"
                        className="model-picker-link"
                        onClick={() => {
                          setOpen(false);
                          onOpenSettings();
                        }}
                      >
                        Open Coding tools
                      </button>
                    )}
                  >
                    <span>
                      {describeHarnessUnavailableOnMachine(railHarness, machineName)}
                    </span>
                    <ProblemDetails detail={railHarness.auth.message} />
                  </Notice>
                )}
                {items.length === 0 ? (
                  !searching && railHarness && railHarness.auth.status !== "ready" ? null : (
                    <p className="model-picker-empty">
                      {!searching && rail === FAVORITES_RAIL ? "No favorites yet." : "No AI models found."}
                    </p>
                  )
                ) : (
                  items.map((item, index) => {
                    const selected = item.key === currentKey;
                    const favorite = favorites.has(item.key);
                    const starLabel = favorite ? `Remove ${item.model.label} from favorites` : `Add ${item.model.label} to favorites`;
                    return (
                      <div
                        key={item.key}
                        role="option"
                        aria-selected={selected}
                        aria-disabled={!item.ready}
                        className={`model-picker-item ${index === highlight ? "is-highlighted" : ""} ${
                          item.ready ? "" : "is-disabled"
                        }`}
                        onMouseEnter={() => setHighlight(index)}
                        onClick={() => choose(item)}
                      >
                        <ProviderIcon harness={item.harness.id} size={16} />
                        <span className="model-picker-item-name">{item.model.label}</span>
                        {(searching || rail === FAVORITES_RAIL) && (
                          <span className="model-picker-item-provider">{item.harness.display_name}</span>
                        )}
                        {selected && <Check size={14} className="model-picker-check" aria-label="Selected" />}
                        <span className="model-picker-item-end">
                          <button
                            type="button"
                            className={`model-picker-star ${favorite ? "is-on" : ""}`}
                            aria-label={starLabel} title={starLabel}
                            onClick={(event) => {
                              event.stopPropagation();
                              toggleFavorite(item.key);
                            }}
                          >
                            <Star size={14} fill={favorite ? "currentColor" : "none"} />
                          </button>
                          {item.ready ? (
                            index < 9 && <kbd className="model-picker-kbd">Ctrl+{index + 1}</kbd>
                          ) : (
                            <span className="model-picker-item-provider">
                              {item.model.unavailable_reason || "Offline"}
                            </span>
                          )}
                        </span>
                      </div>
                    );
                  })
                )}
              </div>
            </div>

            <div className="model-picker-effort">
              <div className="model-picker-effort-head">
                <span>Thinking level</span>
                {activeItem && <span className="model-picker-effort-model">{activeItem.model.label}</span>}
              </div>
              {activeLevels.length === 0 ? (
                <p className="model-picker-effort-empty">You can't change this AI model's thinking level.</p>
              ) : (
                <div className="model-picker-effort-list">
                  {activeLevels.map((level) => (
                    <button
                      key={level}
                      type="button"
                      className="model-picker-effort-item"
                      disabled={!activeItem?.ready}
                      aria-pressed={activeSelectedEffort === level}
                      onClick={() => activeItem && choose(activeItem, level)}
                    >
                      <span>{effortLabel(level)}</span>
                      {level === activeDefault && <span className="model-picker-default">Default</span>}
                      {activeSelectedEffort === level && <Check size={15} className="model-picker-check" />}
                    </button>
                  ))}
                </div>
              )}
            </div>
          </div>

          <div className="model-picker-foot">
            <span className="model-picker-status">
              <span className={`dot ${statusReady ? "ready" : "warn"}`} aria-hidden="true" />
              {statusHarness
                ? `${statusHarness.display_name} · ${harnessMachineStatus(statusHarness).label}`
                : ""}
              {statusHarness?.auth.account_label && (
                <span className="model-picker-account">{statusHarness.auth.account_label}</span>
              )}
            </span>
            {onOpenSettings && (
              <button
                type="button"
                className="model-picker-link"
                onClick={() => {
                  setOpen(false);
                  onOpenSettings();
                }}
              >
                <Settings size={13} />
                Manage coding tools
              </button>
            )}
          </div>
        </div>
      )}
    </div>
  );
}
