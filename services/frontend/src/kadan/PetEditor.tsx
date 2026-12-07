import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { FileArchive, FolderOpen, Plus, Sparkles, Upload, Wrench, X } from "lucide-react";
import { agentPath, api, ApiError, resolveKadanApiUrl, upgradePet } from "./api";
import { retryable } from "./problem";
import ProblemMessage from "./ProblemMessage";
import Dialog from "./Dialog";
import { Button, Notice, StatusPill, type StatusTone } from "./ui";
import Pet, { agentPet } from "./Pet.tsx";
import { petSheet, usePetImage } from "./PetContext";
import PetStage from "./PetStage";
import { isConnectionHiccup, partLabel, PET_STATUS } from "./petLabels";
import { agentHue, cellPosition, COLUMNS, ROWS, sheetRows, type PetSheet, type PetState, type PetVersion } from "./pet";
import { atlasVersion, NOT_A_PET_FILE, resolvePetPackage, type PetPackage, type PickedFile } from "./petImport";
import type { PetJob } from "./types";
import { randomUuid } from "./uuid";
import { canUpgradePet, creationRequest, parsePendingCreation, type CreationRequest } from "./petCreation";

const statusTones: Record<PetJob["status"], StatusTone> = {
  queued: "busy", running: "busy", cancelling: "busy", cancelled: "muted",
  interrupted: "warn", failed: "problem", ready: "ok",
};
const active = (job: PetJob) => ["queued", "running", "cancelling"].includes(job.status);
const NEW = "new";
const DEFAULT_PET_VIEW = "default";
const ideas = [
  "A small copper fox, illustrated in watercolor",
  "A round moss golem with glowing eyes, soft clay style",
  "A tiny teal robot with a cracked antenna, crisp pixel art",
  "A sleepy ink-drop octopus, flat vector style",
];

interface RevisionRequest {
  parentId: string;
  id: string;
  expected_version: number;
  frame_names: string[];
  reason: string;
}
interface ImportPreview { url: string; version: PetVersion }
const CONNECTION_TROUBLE = "Having trouble connecting. Trying again…";

function readPendingRevision(key: string): RevisionRequest | null {
  try {
    const value = JSON.parse(sessionStorage.getItem(key) ?? "null");
    return value && typeof value.parentId === "string" && typeof value.id === "string"
      && Number.isInteger(value.expected_version) && typeof value.reason === "string"
      && Array.isArray(value.frame_names) && value.frame_names.length <= 1
      && value.frame_names.every((name: unknown) => typeof name === "string") ? value : null;
  } catch { return null; }
}

function readPendingCreation(key: string): CreationRequest | null {
  try {
    return parsePendingCreation(sessionStorage.getItem(key));
  } catch { return null; }
}

/** Generated prompts are one description; imports store the name then the description. */
function petTitle(job: PetJob) {
  const [first, ...rest] = job.prompt.split("\n");
  return job.origin === "imported"
    ? { title: first, detail: rest.join("\n").trim() }
    : first.length > 60 || rest.length
      ? { title: `${first.slice(0, 60).trimEnd()}…`, detail: job.prompt }
      : { title: first, detail: "" };
}

/** Collect files from a drop, walking dropped folders like a folder picker would. */
async function droppedFiles(transfer: DataTransfer): Promise<PickedFile[]> {
  // Entries must be taken synchronously, before the drop event finishes.
  const entries = Array.from(transfer.items, (item) => item.webkitGetAsEntry?.() ?? null);
  if (!entries.some(Boolean)) return Array.from(transfer.files, (file) => ({ file, path: file.name }));
  const picked: PickedFile[] = [];
  const walk = async (entry: FileSystemEntry, depth: number): Promise<void> => {
    if (picked.length >= 200) return;
    if (entry.isFile) {
      const file = await new Promise<File>((resolve, reject) => (entry as FileSystemFileEntry).file(resolve, reject));
      picked.push({ file, path: entry.fullPath.replace(/^\//, "") });
    } else if (entry.isDirectory && depth < 4) {
      const reader = (entry as FileSystemDirectoryEntry).createReader();
      for (;;) {
        const batch = await new Promise<FileSystemEntry[]>((resolve, reject) => reader.readEntries(resolve, reject));
        if (!batch.length) break;
        for (const child of batch) await walk(child, depth + 1);
      }
    }
  };
  for (const entry of entries) if (entry) await walk(entry, 0);
  return picked;
}

function SheetThumb({ sheet }: { sheet: PetSheet }) {
  return <span className={`pet-thumb-art ${sheet.pixelated ? "pixelated" : ""}`} style={{
    backgroundImage: `url("${sheet.url}")`,
    backgroundSize: `${COLUMNS * 100}% ${sheetRows(sheet.version) * 100}%`,
    backgroundPosition: cellPosition(0, 0, sheet.version),
  }} />;
}

function PetThumb({ job, agentKey }: { job: PetJob; agentKey: string }) {
  const sheet = petSheet(job);
  if (sheet) return <SheetThumb sheet={sheet} />;
  const base = job.steps.find((step) => step.name === "base");
  if (base) return <img className="pet-thumb-art" alt=""
    src={resolveKadanApiUrl(`${agentPath(agentKey)}/assets/${encodeURIComponent(base.output_asset_id)}/content`)} />;
  return <Sparkles size={18} aria-hidden="true" />;
}

interface Props {
  agentKey: string;
  agentName: string;
  /** Heading for the dialog or inline section; defaults to the agent's pet (or "Pet" when inline). */
  title?: string;
  /** Render inline inside Settings › Your agent instead of in a modal dialog. */
  inline?: boolean;
  /** Picking the person's own pet: without one they show their initial instead of Kadan's pet. */
  forPerson?: boolean;
  selected: PetJob | null;
  onSelect: (id: string | null) => Promise<void>;
  onRefreshSelection: () => Promise<void>;
  onClose?: () => void;
}

export default function PetEditor({ agentKey, agentName, title, inline = false, forPerson = false, selected, onSelect, onRefreshSelection, onClose }: Props) {
  const alive = useRef(true);
  const refreshRevision = useRef(0);
  const userPickedView = useRef(false);
  const viewMatchedSelected = useRef(!!selected?.id);
  const creationKey = `kadan.pet-creation.${agentKey}`;
  const [initialCreation] = useState(() => readPendingCreation(creationKey));
  const pendingCreation = useRef<CreationRequest | null>(initialCreation);
  const revisionKey = `kadan.pet-revision.${agentKey}`;
  const [initialRevision] = useState(() => readPendingRevision(revisionKey));
  const pendingRevision = useRef<RevisionRequest | null>(initialRevision);
  const [revisionPending, setRevisionPending] = useState(!!initialRevision);
  const [repairFrame, setRepairFrame] = useState(initialRevision?.frame_names[0] ?? "");
  const [repairReason, setRepairReason] = useState(initialRevision?.reason ?? "");
  const [jobs, setJobs] = useState<PetJob[]>([]);
  // A job id, NEW for the creation panel, or HATCHLING for the default pet.
  const [view, setView] = useState(initialRevision?.parentId ?? (initialCreation ? NEW : selected?.id ?? ""));
  const [newTab, setNewTab] = useState<"describe" | "import">("describe");
  const [prompt, setPrompt] = useState(initialCreation?.prompt ?? "");
  const [referenceMode, setReferenceMode] = useState<PetJob["reference_mode"]>(initialCreation?.reference_mode ?? "template_strips");
  const [loading, setLoading] = useState(true);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<unknown>("");
  const [pollError, setPollError] = useState<unknown>("");
  const [selectionError, setSelectionError] = useState<unknown>("");
  const [importPackage, setImportPackage] = useState<PetPackage | null>(null);
  const [importPreview, setImportPreview] = useState<ImportPreview | null>(null);
  const [importName, setImportName] = useState("");
  const [dragging, setDragging] = useState(false);
  // An unconfirmed repair whose last attempt failed; it is retried quietly.
  const [revisionTrouble, setRevisionTrouble] = useState(!!initialRevision);
  const importSelection = useRef<{ package: PetPackage | null; url: string | null; ready: boolean } | null>(null);
  const pendingImport = useRef<{ id: string; signature: string } | null>(null);
  const fileInput = useRef<HTMLInputElement>(null);
  const folderInput = useRef<HTMLInputElement>(null);
  const resendRevision = useRef(() => {});
  const candidate = jobs.find((job) => job.id === view) ?? null;
  const characterSheet = candidate?.steps.find((step) => step.name === "character-sheet");
  const isStripMode = candidate?.reference_mode === "template_strips";
  const savedFrames = candidate?.steps.filter((step) =>
    isStripMode
      ? step.name !== "base" && step.name !== "character-sheet"
      : step.name.includes("/") && step.method !== "canonical",
  ) ?? [];
  const repairFrames = candidate?.preserved_atlas_id && candidate.status === "ready"
    ? [...Object.entries(ROWS).filter(([, animation]) => animation.row < 9).map(([name]) => name),
      "look-0", "look-1", ...Object.entries(ROWS).filter(([, animation]) => animation.row >= 11).map(([name]) => name)]
      .map((name) => savedFrames.find((step) => step.name === name) ?? { name, output_asset_id: null })
    : savedFrames;
  const frame = repairFrames.find((step) => step.name === repairFrame) ?? repairFrames[0];
  const sheet = petSheet(candidate);
  const image = usePetImage(sheet);
  const defaultPet = useMemo(() => agentPet(agentKey), [agentKey]);
  const path = `${agentPath(agentKey)}/pets`;
  const hasActive = jobs.some(active);

  const refresh = useCallback(async () => {
    const revision = ++refreshRevision.current;
    try {
      const rows = await api<PetJob[]>(path);
      if (!alive.current || revision !== refreshRevision.current) return;
      setJobs((current) => rows.map((job) => {
        const previous = current.find((item) => item.id === job.id);
        return previous && previous.version >= job.version ? previous : job;
      }));
      if (rows.some((job) => job.id === pendingCreation.current?.id)) {
        pendingCreation.current = null;
        sessionStorage.removeItem(creationKey);
      }
      const completedRevision = pendingRevision.current;
      if (completedRevision && rows.some((job) => job.id === completedRevision.id)) {
        pendingRevision.current = null;
        sessionStorage.removeItem(revisionKey);
        setRevisionPending(false);
        setRevisionTrouble(false);
        setRepairReason("");
        setView(completedRevision.id);
        setError("");
      } else {
        setView((current) => current || (rows[0]?.id ?? NEW));
      }
      setPollError("");
    } catch (e) {
      if (alive.current && revision === refreshRevision.current) setPollError(e);
    } finally {
      if (alive.current && revision === refreshRevision.current) setLoading(false);
    }
  }, [path, creationKey, revisionKey]);

  const refreshSelection = useCallback(async () => {
    try {
      await onRefreshSelection();
      if (alive.current) setSelectionError("");
    } catch (error) {
      if (alive.current) setSelectionError(error);
    }
  }, [onRefreshSelection]);

  useEffect(() => {
    alive.current = true;
    let stopped = false;
    let timer = 0;
    // Serial requests discover agent-created jobs without overlapping slow responses.
    const poll = async () => {
      await Promise.all([refresh(), refreshSelection()]);
      if (!stopped) timer = window.setTimeout(() => void poll(), 3000);
    };
    void poll();
    return () => {
      alive.current = false;
      stopped = true;
      clearTimeout(timer);
    };
  }, [refresh, refreshSelection]);

  useEffect(() => {
    if (!userPickedView.current && !viewMatchedSelected.current && !initialRevision && !initialCreation && selected?.id) {
      viewMatchedSelected.current = true;
      setView(selected.id);
    }
  }, [initialCreation, initialRevision, selected?.id]);
  useEffect(() => () => releaseImportSelection(), []);
  // Resend an unconfirmed repair with the same id until it is confirmed or refused.
  useEffect(() => { resendRevision.current = () => void submitRevision(); });
  useEffect(() => {
    if (!revisionPending || busy) return;
    const timer = window.setTimeout(() => resendRevision.current(), 5000);
    return () => clearTimeout(timer);
  }, [revisionPending, busy]);
  useEffect(() => {
    folderInput.current?.setAttribute("webkitdirectory", "");
  }, [view, newTab]);

  function show(next: string) {
    userPickedView.current = true;
    setView(next);
    setError("");
    if (!revisionPending) setRepairReason("");
  }

  function update(job: PetJob) {
    if (!alive.current) return;
    userPickedView.current = true;
    ++refreshRevision.current;
    setJobs((rows) => {
      const previous = rows.find((row) => row.id === job.id);
      return [previous && previous.version > job.version ? previous : job, ...rows.filter((row) => row.id !== job.id)];
    });
    setView(job.id);
  }

  async function create(event?: React.FormEvent) {
    event?.preventDefault();
    if (busy || !prompt.trim() || hasActive || revisionPending) return;
    setBusy(true);
    setError("");
    pendingCreation.current = creationRequest(pendingCreation.current, prompt, referenceMode, randomUuid);
    sessionStorage.setItem(creationKey, JSON.stringify(pendingCreation.current));
    try {
      update(await api<PetJob>(path, pendingCreation.current));
      pendingCreation.current = null;
      sessionStorage.removeItem(creationKey);
      if (alive.current) { setPrompt(""); setReferenceMode("template_strips"); }
    } catch (e) {
      if (alive.current) setError(retryable(e, () => void create()));
    } finally {
      if (alive.current) setBusy(false);
    }
  }

  function releaseImportSelection() {
    if (importSelection.current?.url) URL.revokeObjectURL(importSelection.current.url);
    importSelection.current = null;
  }

  async function choosePackage(picked: PickedFile[] | Promise<PickedFile[]>) {
    if (busy) return;
    clearImport();
    const selection = { package: null as PetPackage | null, url: null as string | null, ready: false };
    importSelection.current = selection;
    const current = () => alive.current && importSelection.current === selection;
    try {
      const files = await picked;
      if (!current() || !files.length) return;
      const result = await resolvePetPackage(files, (file) => file.text());
      if (!current()) return;
      selection.package = result;
      setImportPackage(result);
      if (result.kind === "error") return;
      const fallback = result.kind === "files" ? result.sheet.name.replace(/\.(webp|png)$/i, "") : result.zip.name.replace(/\.zip$/i, "");
      setImportName(result.kind === "files" && result.info?.displayName
        ? result.info.displayName
        : /^spritesheet$/i.test(fallback) ? "" : fallback);
      if (result.kind === "zip") { selection.ready = true; return; }
      const url = selection.url = URL.createObjectURL(result.sheet);
      const probe = new Image();
      probe.onload = () => {
        if (!current()) return;
        const version = atlasVersion(probe.naturalWidth, probe.naturalHeight);
        if (version === null) {
          releaseImportSelection();
          setImportPackage({
            kind: "error",
            detail: `This image is ${probe.naturalWidth} × ${probe.naturalHeight} pixels. Choose an image that is 1536 × 1872, 1536 × 2288, or 1536 × 6032 pixels.`,
          });
          return;
        }
        selection.ready = true;
        setImportPreview({ url, version });
      };
      probe.onerror = () => {
        if (!current()) return;
        releaseImportSelection();
        setImportPreview(null);
        setImportPackage({ kind: "error", detail: "Can't open this image." });
      };
      probe.src = url;
    } catch (e) {
      if (!current()) return;
      releaseImportSelection();
      setImportPackage({ kind: "error", detail: (e as Error).message || "Can't read these files." });
    }
  }

  function clearImport() {
    releaseImportSelection();
    setImportPackage(null);
    setImportPreview(null);
    setImportName("");
    setError("");
    if (fileInput.current) fileInput.current.value = "";
    if (folderInput.current) folderInput.current.value = "";
  }

  async function importPet(event?: React.FormEvent) {
    event?.preventDefault();
    if (busy || !importSelection.current?.ready || !importPackage || importPackage.kind === "error"
      || importSelection.current.package !== importPackage) return;
    // Reuse the id when retrying the same upload so an unconfirmed import is not duplicated.
    const signature = JSON.stringify([importName.trim(), importPackage.files.map((file) => [file.name, file.size, file.lastModified])]);
    if (pendingImport.current?.signature !== signature) pendingImport.current = { id: randomUuid(), signature };
    const form = new FormData();
    form.set("id", pendingImport.current.id);
    form.set("name", importName.trim());
    for (const file of importPackage.files) form.append("files", file, file.name);
    setBusy(true);
    setError("");
    try {
      const job = await api<PetJob>(`${path}/imports`, form);
      pendingImport.current = null;
      if (!alive.current) return;
      clearImport();
      update(job);
    } catch (e) {
      if (e instanceof ApiError && e.status < 500) pendingImport.current = null;
      if (alive.current) setError(retryable(e, () => void importPet()));
    } finally {
      if (alive.current) setBusy(false);
    }
  }

  async function changeJob(action: "cancel" | "resume") {
    if (!candidate || busy || revisionPending) return;
    setBusy(true);
    setError("");
    try {
      update(await api<PetJob>(`${path}/${encodeURIComponent(candidate.id)}/${action}`, {}));
    } catch (e) {
      if (alive.current) setError(retryable(e, () => void changeJob(action)));
    } finally {
      if (alive.current) setBusy(false);
    }
  }

  async function submitRevision(upgrade = false) {
    if (busy) return;
    let request = pendingRevision.current;
    if (!request) {
      if (!candidate || active(candidate) || hasActive) return;
      if (upgrade ? !canUpgradePet(candidate) : !frame || !repairReason.trim()) return;
      request = {
        parentId: candidate.id, id: randomUuid(), expected_version: candidate.version,
        frame_names: upgrade || !frame ? [] : [frame.name], reason: upgrade ? "" : repairReason.trim(),
      };
      pendingRevision.current = request;
      sessionStorage.setItem(revisionKey, JSON.stringify(request));
      setRevisionPending(true);
    }
    setBusy(true);
    setError("");
    const { parentId, ...body } = request;
    try {
      update(body.frame_names.length
        ? await api<PetJob>(`${path}/${encodeURIComponent(parentId)}/revisions`, body)
        : await upgradePet(agentKey, parentId, { id: body.id, expected_version: body.expected_version }));
      pendingRevision.current = null;
      sessionStorage.removeItem(revisionKey);
      if (alive.current) {
        setRevisionPending(false);
        setRevisionTrouble(false);
        setRepairReason("");
      }
    } catch (e) {
      // A poll can confirm the revision before a lost POST response settles.
      if (pendingRevision.current?.id !== request.id) return;
      if (e instanceof ApiError && [400, 401, 403, 404, 409, 422].includes(e.status)) {
        pendingRevision.current = null;
        sessionStorage.removeItem(revisionKey);
        if (alive.current) { setRevisionPending(false); setRevisionTrouble(false); }
        await refresh();
        if (alive.current) setError(e);
      } else if (alive.current) {
        // Still unconfirmed: the effect above resends it.
        setRevisionTrouble(true);
        setError(isConnectionHiccup(e) ? "" : e);
      }
    } finally {
      if (alive.current) setBusy(false);
    }
  }

  async function select(id: string | null) {
    if (busy) return;
    setBusy(true);
    setError("");
    try {
      // App owns the request so reconciliation survives closing this editor.
      await onSelect(id);
    } catch (e) {
      if (alive.current) setError(retryable(e, () => void select(id)));
    } finally {
      if (alive.current) setBusy(false);
    }
  }

  const importSheet: PetSheet | null = importPreview ? { url: importPreview.url, version: importPreview.version } : null;
  const importReady = !!importPackage && importPackage.kind !== "error"
    && (importPackage.kind === "zip" || !!importSheet);

  const showsNewPanel = view === NEW || (view !== DEFAULT_PET_VIEW && !candidate && !loading);
  // The import form shows its own problem beside the button, where a failed upload is noticed.
  const importErrorInline = showsNewPanel && newTab === "import";
  const connectionTrouble = (revisionPending && revisionTrouble) || isConnectionHiccup(pollError) || isConnectionHiccup(selectionError);
  const switchTo = (tab: "describe" | "import") => { setNewTab(tab); setError(""); };
  const newPanel = (
    <section className="pet-panel" aria-labelledby="pet-new-title">
      <h3 id="pet-new-title">New pet</h3>
      {newTab === "describe" ? <>
        <form className="pet-form" onSubmit={create}>
          <label htmlFor="pet-prompt">Describe your pet</label>
          <textarea id="pet-prompt" value={prompt} rows={4} maxLength={4000} required
            placeholder="Who is it, and how should it look?"
            onChange={(event) => setPrompt(event.target.value)} />
          <div className="pet-ideas" aria-label="Pet ideas">
            {ideas.map((idea) => <button key={idea} type="button" className="button" onClick={() => setPrompt(idea)}>{idea}</button>)}
          </div>
          <p className="field-hint">
            {hasActive ? "Another pet is being drawn. Wait for it to finish, or stop it." : "Your current pet stays in use until you switch."}
          </p>
          <div className="form-actions pet-form-actions">
            <button type="button" className="text-link pet-switch" onClick={() => switchTo("import")}>Use a pet you saved</button>
            <Button variant="primary" type="submit" busy={busy}
              disabled={loading || hasActive || revisionPending || !prompt.trim()}>Draw pet</Button>
          </div>
        </form>
      </> : <>
        <form className="pet-form pet-import" onSubmit={importPet}>
          <p className="field-hint">Use a pet made for ChatGPT or Codex.</p>
          <div className={`pet-drop ${dragging ? "dragging" : ""}`} hidden={!!importPackage && importPackage.kind !== "error"}
            onDragOver={(event) => { event.preventDefault(); if (!busy) setDragging(true); }}
            onDragLeave={() => setDragging(false)}
            onDrop={(event) => {
              event.preventDefault();
              setDragging(false);
              if (busy) return;
              void choosePackage(droppedFiles(event.dataTransfer));
            }}>
            <Upload size={22} aria-hidden="true" />
            <p>Drop your pet file or folder here</p>
            <div className="pet-drop-actions">
              <button type="button" disabled={busy} onClick={() => fileInput.current?.click()}><FileArchive size={16} /> Choose file</button>
              {!(typeof window !== "undefined" && typeof window.matchMedia === "function" && window.matchMedia("(pointer: coarse)").matches) && (
                <button type="button" disabled={busy} onClick={() => folderInput.current?.click()}><FolderOpen size={16} /> Choose folder</button>
              )}
            </div>
            <input ref={fileInput} type="file" multiple hidden disabled={busy}
              accept=".zip,.json,.webp,.png,application/zip,application/json,image/webp,image/png"
              onChange={(event) => void choosePackage(Array.from(event.target.files ?? [], (file) => ({ file, path: file.name })))} />
            <input ref={folderInput} type="file" multiple hidden disabled={busy}
              onChange={(event) => void choosePackage(Array.from(event.target.files ?? [], (file) => ({ file, path: file.webkitRelativePath || file.name })))} />
          </div>
          {importPackage?.kind === "error" && <ProblemMessage error={{ message: NOT_A_PET_FILE, detail: importPackage.detail }} />}
          {importPackage && importPackage.kind !== "error" && <>
            <div className="pet-import-files">
              <span>{importPackage.files.map((file) => file.name).join(" + ")}</span>
              <button type="button" className="icon" aria-label="Remove selected file or folder" title="Remove selected file or folder" disabled={busy} onClick={clearImport}><X size={16} /></button>
            </div>
            {importPackage.kind === "files" && importPackage.info?.description && <p className="pet-description">{importPackage.info.description}</p>}
            <label htmlFor="pet-import-name">Name</label>
            <input id="pet-import-name" value={importName} maxLength={200} disabled={busy}
              placeholder={importPackage.kind === "zip" ? "Name from the pet file" : "Imported pet"}
              onChange={(event) => setImportName(event.target.value)} />
            {importPackage.kind === "zip"
              ? <p className="field-hint">You can preview your pet before using it.</p>
              : importSheet && <PetStage key={importSheet.url} sheet={importSheet} />}
          </>}
          <ProblemMessage error={error} retrying={busy} />
          <div className="form-actions">
            <button className="primary" disabled={busy || loading || !importReady}>{busy ? "Importing…" : "Import pet"}</button>
          </div>
        </form>
        <button type="button" className="text-link pet-switch" disabled={busy} onClick={() => { clearImport(); switchTo("describe"); }}>Describe a pet instead</button>
      </>}
    </section>
  );

  const initial = Array.from(agentName.trim())[0]?.toUpperCase() ?? "";
  const monogram = (size: number) => (
    <span className="pet-avatar user-monogram" aria-hidden="true"
      style={{ "--avatar-h": agentHue("kadan:user"), "--avatar-size": `${size}px` } as React.CSSProperties}>{initial}</span>
  );
  const defaultPetPanel = (
    <section className="pet-panel" aria-labelledby="pet-default-title">
      <div className="pet-panel-head">
        <h3 id="pet-default-title">{forPerson ? "Your initial" : "Default pet"}</h3>
        {!selected && <StatusPill tone="ok">In use</StatusPill>}
      </div>
      <p className="pet-description">
        {forPerson ? "Show the first letter of your name instead of a pet." : "The pet that comes with Kadan."}
      </p>
      {forPerson ? <div className="pet-monogram-stage">{monogram(120)}</div> : <PetStage sheet={defaultPet} />}
      {selected && <div className="form-actions">
        <button className="primary" disabled={busy} onClick={() => void select(null)}>
          {forPerson ? "Use your initial" : "Use default pet"}
        </button>
      </div>}
    </section>
  );

  const candidatePanel = candidate && (() => {
    const { title, detail } = petTitle(candidate);
    const inUse = selected?.id === candidate.id;
    const pill = inUse ? "In use" : candidate.status === "running" ? "" : PET_STATUS[candidate.status];
    return (
      <section className="pet-panel" aria-labelledby="pet-candidate-title">
        <div className="pet-panel-head">
          <h3 id="pet-candidate-title">{title}</h3>
          <span role="status">
            {pill && <StatusPill tone={inUse ? "ok" : statusTones[candidate.status]}>{pill}</StatusPill>}
          </span>
        </div>
        {detail && <p className="pet-description">{detail}</p>}
        {(candidate.origin === "imported" || candidate.parent_pet_id || characterSheet) && <p className="field-hint">
          {candidate.origin === "imported" ? "Imported" : candidate.parent_pet_id ? "Edited version" : ""}
          {candidate.origin !== "imported" && candidate.parent_pet_id && characterSheet && " · "}
          {characterSheet && <a
            href={resolveKadanApiUrl(`${agentPath(agentKey)}/assets/${encodeURIComponent(characterSheet.output_asset_id)}/content`)}
            target="_blank" rel="noreferrer">See original drawing</a>}
        </p>}
        {active(candidate) && <div className="pet-progress">
          <p className="pet-progress-title">Drawing your pet…</p>
          <progress value={candidate.completed_steps} max={candidate.total_steps} aria-label="Drawing your pet" />
          <p className="field-hint">
            {inline
              ? "This takes a few minutes. You can leave this page while it draws."
              : "This takes a few minutes. You can close this window."}
          </p>
        </div>}
        {candidate.error && <ProblemMessage error={{ message: "Kadan couldn't finish drawing this pet.", detail: candidate.error }} />}
        {candidate.status === "interrupted" && !hasActive && <p className="field-hint">Continue from where you left off.</p>}
        {!active(candidate) && candidate.status !== "ready" && hasActive && <p className="field-hint">
          Another pet is being drawn. You can continue this one when it's done.
        </p>}
        {sheet && <PetStage key={candidate.id} sheet={sheet} ready={image.ready} failed={image.failed} />}
        <div className="form-actions">
          {active(candidate) && <Button busy={candidate.status === "cancelling"} busyLabel="Stopping…" disabled={busy || revisionPending}
            onClick={() => void changeJob("cancel")}>Stop drawing</Button>}
          {["failed", "interrupted", "cancelled"].includes(candidate.status) && <button disabled={busy || hasActive || revisionPending} onClick={() => void changeJob("resume")}>Continue drawing</button>}
          {canUpgradePet(candidate) && <button type="button" disabled={busy || hasActive || revisionPending}
            onClick={() => void submitRevision(true)}>Add feelings</button>}
          {sheet && !inUse && <button className="primary" disabled={busy || !image.ready}
            onClick={() => void select(candidate.id)}>Use pet</button>}
        </div>
        {!active(candidate) && frame && <details className="pet-repair" open={revisionPending || undefined}>
          <summary><Wrench size={14} aria-hidden="true" /> Fix something</summary>
          <div className="pet-repair-body">
            {frame.output_asset_id ? <img className="pet-repair-image" width={isStripMode ? 240 : 144} height={isStripMode ? 80 : 156}
              src={resolveKadanApiUrl(`${agentPath(agentKey)}/assets/${encodeURIComponent(frame.output_asset_id)}/content`)}
              alt={partLabel(frame.name)} />
              : sheet && <Pet sheet={sheet} size={72}
                state={frame.name.startsWith("look-") ? "idle" : frame.name as PetState}
                lookDirection={frame.name === "look-0" ? 0 : frame.name === "look-1" ? 180 : undefined} />}
            <div className="pet-form">
              <label htmlFor="pet-repair-frame">Part to redraw</label>
              <select id="pet-repair-frame" value={frame.name} disabled={busy || revisionPending}
                onChange={(event) => setRepairFrame(event.target.value)}>
                {repairFrames.map((step) => <option key={step.name} value={step.name}>{partLabel(step.name)}</option>)}
              </select>
              {!isStripMode && ["idle/0", "idle/5"].includes(frame.name) && <p className="field-hint">
                Kadan uses the original drawing to keep the same standing pose.
              </p>}
              <label htmlFor="pet-repair-reason">What needs fixing?</label>
              <textarea id="pet-repair-reason" rows={2} maxLength={1000} value={repairReason}
                disabled={busy || revisionPending} placeholder="Its feet float above the ground when it blinks."
                onChange={(event) => setRepairReason(event.target.value)} />
            </div>
          </div>
          <p className="field-hint">Kadan redraws only this part. You can preview the edited version before using it.</p>
          <div className="form-actions">
            <button disabled={busy || hasActive || revisionPending || !repairReason.trim()}
              onClick={() => void submitRevision()}>Redraw</button>
          </div>
        </details>}
      </section>
    );
  })();

  const body = (
    <div className="pet-editor-body">
      <nav className="pet-gallery" aria-label="Pets">
        <button className={`pet-card new ${view === NEW ? "current" : ""}`} aria-current={view === NEW || undefined}
          onClick={() => show(NEW)}>
          <span className="pet-thumb"><Plus size={18} aria-hidden="true" /></span>
          <span className="pet-card-text"><span className="pet-card-title">New pet</span></span>
        </button>
        <button className={`pet-card ${view === DEFAULT_PET_VIEW ? "current" : ""}`} aria-current={view === DEFAULT_PET_VIEW || undefined}
          onClick={() => show(DEFAULT_PET_VIEW)}>
          <span className="pet-thumb">{forPerson ? monogram(44) : <SheetThumb sheet={defaultPet} />}</span>
          <span className="pet-card-text"><span className="pet-card-title">{forPerson ? "Your initial" : "Default pet"}</span>
            {!selected && <span className="pet-card-meta in-use">In use</span>}</span>
        </button>
        {loading && <p className="quiet" role="status">Loading pets…</p>}
        {jobs.map((job) => {
          const inUse = selected?.id === job.id;
          return <button key={job.id} className={`pet-card ${view === job.id ? "current" : ""}`}
            aria-current={view === job.id || undefined} onClick={() => show(job.id)}>
            <span className="pet-thumb"><PetThumb job={job} agentKey={agentKey} />
              {active(job) && <span className="pet-thumb-progress" style={{ width: `${Math.max(6, (job.completed_steps / job.total_steps) * 100)}%` }} />}
            </span>
            <span className="pet-card-text">
              <span className="pet-card-title">{petTitle(job).title}</span>
              <span className={`pet-card-meta ${inUse ? "in-use" : job.status}`}>
                {inUse ? "In use" : job.status === "ready" && job.origin === "imported" ? "Imported" : PET_STATUS[job.status]}
              </span>
            </span>
          </button>;
        })}
      </nav>
      <div className="pet-main">
        {!importErrorInline && <ProblemMessage error={error} retrying={busy} />}
        {connectionTrouble && <Notice tone="warning">{CONNECTION_TROUBLE}</Notice>}
        {!isConnectionHiccup(selectionError) && <ProblemMessage error={selectionError} onRetry={() => void refreshSelection()} retrying={busy} />}
        {!isConnectionHiccup(pollError) && <ProblemMessage error={pollError} onRetry={() => void refresh()} />}
        {view === NEW ? newPanel
          : view === DEFAULT_PET_VIEW ? defaultPetPanel
          : candidatePanel ?? (loading ? <p className="quiet" role="status">Loading pets…</p> : newPanel)}
      </div>
    </div>
  );

  if (inline) {
    return (
      <section
        className="page-card settings-card pet-editor pet-editor-inline"
        id="agent-settings-pet"
        aria-labelledby="agent-settings-pet-title"
        style={{ "--agent-h": agentHue(agentKey) } as React.CSSProperties}
      >
        <header>
          <h2 id="agent-settings-pet-title">{title ?? "Pet"}</h2>
          <p>Choose, draw, or import how {agentName} looks.</p>
        </header>
        {body}
      </section>
    );
  }

  return (
    <Dialog title={title ?? `${agentName}’s pet`} onClose={onClose ?? (() => {})} size="large" className="pet-editor"
      style={{ "--agent-h": agentHue(agentKey) } as React.CSSProperties}>
      {body}
    </Dialog>
  );
}
