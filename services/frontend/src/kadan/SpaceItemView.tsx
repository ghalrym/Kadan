import { useEffect, useRef, useState } from "react";
import { ArrowLeft, Bold, ChevronLeft, ChevronRight, Download, Heading, Link, List, Pencil } from "lucide-react";
import { agentPath, api } from "./api";
import ConfirmDialog from "./ConfirmDialog";
import Dialog from "./Dialog";
import Markdown from "./Markdown";
import { retryable } from "./problem";
import ProblemMessage from "./ProblemMessage";
import { Button, EmptyState, Loading } from "./ui";
import { applyFormat, insertLink, normalizeLink, type Edit, type PageFormat } from "./pageFormat";
import { childrenOf, editedLabel, fileKind, folderTrail, formatSize, itemDate, TYPE_LABEL } from "./spaceItems";
import { ItemIcon, contentUrl } from "./SpaceIcon";
import type { SpaceItem, SpacePageContent, SpaceSlides } from "./types";

interface Props {
  agentKey: string;
  item: SpaceItem;
  items: SpaceItem[];
  startEditing: boolean;
  onBack: () => void;
  onOpen: (item: SpaceItem) => void;
  onSaved: (item: SpaceItem) => void;
}

const FORMATS: { format: PageFormat; label: string; shortcut?: string; Icon: typeof Bold }[] = [
  { format: "bold", label: "Bold", shortcut: "Ctrl+B", Icon: Bold },
  { format: "heading", label: "Heading", Icon: Heading },
  { format: "list", label: "List", Icon: List },
];

/** Asks for a web address, and the words to show when nothing was selected. */
function LinkDialog({ needsWords, onAdd, onClose }: {
  needsWords: boolean;
  onAdd: (address: string, words: string) => void;
  onClose: () => void;
}) {
  const [address, setAddress] = useState("");
  const [words, setWords] = useState("");
  function add(event: React.FormEvent) {
    event.preventDefault();
    event.stopPropagation();
    if (!normalizeLink(address)) return;
    onAdd(address, words);
  }
  return (
    <Dialog title="Insert link" onClose={onClose}>
      <form onSubmit={add}>
        <label>
          Web address
          <input autoFocus required type="text" inputMode="url" placeholder="example.com" value={address}
            onChange={(event) => setAddress(event.target.value)} />
        </label>
        {needsWords && (
          <label>
            Link text
            <input value={words} placeholder="Optional" onChange={(event) => setWords(event.target.value)} />
          </label>
        )}
        <div className="form-actions">
          <Button onClick={onClose}>Cancel</Button>
          <Button variant="primary" type="submit" disabled={!address.trim()}>Insert link</Button>
        </div>
      </form>
    </Dialog>
  );
}

function PageView({ agentKey, item, items, startEditing, onOpen, onSaved }: Omit<Props, "onBack">) {
  const path = `${agentPath(agentKey)}/space/pages/${encodeURIComponent(item.id)}`;
  const [page, setPage] = useState<SpacePageContent | null>(null);
  const [error, setError] = useState<unknown>("");
  const [editing, setEditing] = useState(startEditing);
  const [title, setTitle] = useState("");
  const [markdown, setMarkdown] = useState("");
  const [saving, setSaving] = useState(false);
  const [attempt, setAttempt] = useState(0);
  const [confirmDiscard, setConfirmDiscard] = useState(false);
  const [linkAt, setLinkAt] = useState<{ start: number; end: number } | null>(null);
  const textArea = useRef<HTMLTextAreaElement>(null);
  useEffect(() => {
    let current = true;
    setError("");
    api<SpacePageContent>(path)
      .then((value) => {
        if (!current) return;
        setPage(value);
        setTitle(value.title);
        setMarkdown(value.markdown);
      })
      .catch((e) => { if (current) setError(e); });
    return () => { current = false; };
  }, [path, attempt]);
  function save(event: React.FormEvent) {
    event.preventDefault();
    void persist();
  }
  async function persist() {
    if (!page || saving || !title.trim()) return;
    setSaving(true);
    setError("");
    try {
      const saved = await api<SpacePageContent>(path, { title: title.trim(), markdown, expected_version: page.version }, "PUT");
      setPage(saved);
      setEditing(false);
      onSaved(saved);
    } catch (e) {
      setError(retryable(e, () => void persist()));
    } finally {
      setSaving(false);
    }
  }
  /** Puts the change into the text and keeps the selection where the person expects it. */
  function applyEdit(edit: Edit) {
    setMarkdown(edit.text);
    requestAnimationFrame(() => {
      const node = textArea.current;
      if (!node) return;
      node.focus();
      node.setSelectionRange(edit.start, edit.end);
    });
  }
  function format(kind: PageFormat) {
    const node = textArea.current;
    if (!node) return;
    applyEdit(applyFormat(markdown, node.selectionStart, node.selectionEnd, kind));
  }
  function askForLink() {
    const node = textArea.current;
    if (node) setLinkAt({ start: node.selectionStart, end: node.selectionEnd });
  }
  function shortcuts(event: React.KeyboardEvent<HTMLTextAreaElement>) {
    if (!(event.ctrlKey || event.metaKey) || event.altKey || event.shiftKey) return;
    const key = event.key.toLowerCase();
    if (key === "b") { event.preventDefault(); format("bold"); }
    if (key === "k") { event.preventDefault(); askForLink(); }
  }
  const subpages = childrenOf(items, item.id);
  if (!page) {
    return error ? (
      <ProblemMessage error={error} about={{ item: "page" }} onRetry={() => setAttempt((n) => n + 1)} />
    ) : <Loading>Opening page…</Loading>;
  }
  if (editing) {
    const dirty = title !== page.title || markdown !== page.markdown;
    const stopEditing = () => {
      setTitle(page.title);
      setMarkdown(page.markdown);
      setError("");
      setEditing(false);
    };
    return (
      <>
        <form className="page-editor" onSubmit={save}>
          <input className="page-editor-title" aria-label="Page title" value={title} maxLength={500} autoFocus={startEditing}
            onFocus={(event) => { if (startEditing && page.title === "Untitled page") event.currentTarget.select(); }}
            onChange={(event) => setTitle(event.target.value)} />
          <div className="page-format" role="toolbar" aria-label="Formatting">
            {FORMATS.map(({ format: kind, label, shortcut, Icon }) => (
              <button key={kind} type="button" className="icon" aria-label={label}
                title={shortcut ? `${label} (${shortcut})` : label} disabled={saving} onClick={() => format(kind)}>
                <Icon size={16} aria-hidden="true" />
              </button>
            ))}
            <button type="button" className="icon" aria-label="Link" title="Link (Ctrl+K)" disabled={saving} onClick={askForLink}>
              <Link size={16} aria-hidden="true" />
            </button>
          </div>
          <textarea ref={textArea} aria-label="Page text" value={markdown} placeholder="Start writing…"
            onKeyDown={shortcuts} onChange={(event) => setMarkdown(event.target.value)} />
          <ProblemMessage error={error} retrying={saving} />
          {Boolean(error) && <p className="field-hint">Your changes are still here.</p>}
          <div className="form-actions">
            <Button disabled={saving} onClick={() => {
              if (dirty) setConfirmDiscard(true);
              else stopEditing();
            }}>Cancel</Button>
            <Button variant="primary" type="submit" busy={saving} disabled={!title.trim() || !dirty}>Save</Button>
          </div>
        </form>
        {linkAt && (
          <LinkDialog
            needsWords={linkAt.start === linkAt.end}
            onAdd={(address, words) => {
              applyEdit(insertLink(markdown, linkAt.start, linkAt.end, address, words));
              setLinkAt(null);
            }}
            onClose={() => {
              setLinkAt(null);
              requestAnimationFrame(() => textArea.current?.focus());
            }}
          />
        )}
        {confirmDiscard && (
          <ConfirmDialog
            title={`Discard changes to "${page.title}"?`}
            message="Your changes won't be saved."
            confirm="Discard"
            onConfirm={stopEditing}
            onClose={() => setConfirmDiscard(false)}
          />
        )}
      </>
    );
  }
  return (
    <article className="page-view">
      <header className="page-view-head">
        <h1>{page.title}</h1>
        <button onClick={() => setEditing(true)}><Pencil size={15} />Edit</button>
      </header>
      <p className="page-view-meta">Page · {editedLabel(page.updated_at)}</p>
      {page.markdown.trim() ? <Markdown>{withoutRepeatedTitle(page.markdown, page.title)}</Markdown> : <p className="quiet">Choose Edit to start writing.</p>}
      {subpages.length > 0 && (
        <section className="page-subpages" aria-label="Pages inside this page">
          <h2 className="page-section-title">Pages inside this page</h2>
          {subpages.map((child) => (
            <button key={child.id} onClick={() => onOpen(child)}>
              <span className={`item-icon small is-${child.type}`}><ItemIcon agentKey={agentKey} item={child} size={15} /></span>
              {child.title}
            </button>
          ))}
        </section>
      )}
    </article>
  );
}

function SlidesView({ agentKey, item }: { agentKey: string; item: SpaceItem }) {
  const [deck, setDeck] = useState<SpaceSlides | null>(null);
  const [error, setError] = useState<unknown>("");
  const [index, setIndex] = useState(0);
  const [attempt, setAttempt] = useState(0);
  useEffect(() => {
    let current = true;
    setError("");
    api<SpaceSlides>(`${agentPath(agentKey)}/space/slides/${encodeURIComponent(item.id)}`)
      .then((value) => { if (current) setDeck(value); })
      .catch((e) => { if (current) setError(e); });
    return () => { current = false; };
  }, [agentKey, item.id, attempt]);
  useEffect(() => {
    const keys = (event: KeyboardEvent) => {
      if (!deck || (event.target as HTMLElement).closest("input, textarea")) return;
      if (event.key === "ArrowRight") setIndex((n) => Math.min(n + 1, deck.slides.length - 1));
      if (event.key === "ArrowLeft") setIndex((n) => Math.max(n - 1, 0));
    };
    document.addEventListener("keydown", keys);
    return () => document.removeEventListener("keydown", keys);
  }, [deck]);
  if (error) return <ProblemMessage error={error} about={{ item: "slide deck" }} onRetry={() => setAttempt((n) => n + 1)} />;
  if (!deck) return <Loading>Opening slides…</Loading>;
  if (!deck.slides.length) return <EmptyState>No slides yet.</EmptyState>;
  const slide = deck.slides[Math.min(index, deck.slides.length - 1)];
  return (
    <div className="slides-view">
      <h1>{deck.title}</h1>
      <div className={`slide slide-${slide.layout}`}>
        {slide.title && <h2>{slide.title}</h2>}
        <div className="slide-content">
          {slide.body && <Markdown>{slide.body}</Markdown>}
          {slide.image_asset_id && <img src={contentUrl(agentKey, slide.image_asset_id)} alt="" />}
        </div>
      </div>
      <div className="slides-controls">
        <button className="icon" aria-label="Previous slide" title="Previous slide" disabled={index === 0} onClick={() => setIndex(index - 1)}>
          <ChevronLeft size={18} />
        </button>
        <span>Slide {index + 1} of {deck.slides.length}</span>
        <button className="icon" aria-label="Next slide" title="Next slide" disabled={index >= deck.slides.length - 1} onClick={() => setIndex(index + 1)}>
          <ChevronRight size={18} />
        </button>
      </div>
      {slide.notes && <p className="slides-notes"><strong>Notes</strong> {slide.notes}</p>}
    </div>
  );
}

function FileView({ agentKey, item }: { agentKey: string; item: SpaceItem }) {
  return (
    <div className="file-view">
      {item.type === "image" ? (
        <a href={contentUrl(agentKey, item.id)} target="_blank" rel="noreferrer" className="file-view-image">
          <img src={contentUrl(agentKey, item.id)} alt={item.title} />
        </a>
      ) : (
        <span className="file-view-icon"><ItemIcon agentKey={agentKey} item={item} size={40} /></span>
      )}
      <h1>{item.title}</h1>
      <dl className="file-view-meta">
        {item.filename && item.filename !== item.title && <><dt>File name</dt><dd>{item.filename}</dd></>}
        <dt>Type</dt><dd>{fileKind(item)}</dd>
        {item.size_bytes !== null && <><dt>Size</dt><dd>{formatSize(item.size_bytes)}</dd></>}
        <dt>Added</dt><dd>{itemDate(item.created_at)}</dd>
      </dl>
      <a className="button" href={contentUrl(agentKey, item.id, true)}><Download size={15} />Download</a>
    </div>
  );
}

/** One open Space item, with a path back to where it lives. */

/** A page that opens with its own title as a heading would show the title twice; drop that heading. */
function withoutRepeatedTitle(markdown: string, title: string): string {
  const match = /^\s*#\s+(.+?)\s*(?:\r?\n|$)/.exec(markdown);
  return match && match[1].trim().toLowerCase() === title.trim().toLowerCase()
    ? markdown.slice(match[0].length)
    : markdown;
}

export default function SpaceItemView(props: Props) {
  const { agentKey, item, items, onBack, onOpen } = props;
  const parent = item.parent_id ? items.find((row) => row.id === item.parent_id) : undefined;
  const trail = parent?.type === "folder" ? folderTrail(items, parent.id) : [];
  return (
    <div className="space-inner space-item">
      <nav className="space-crumbs" aria-label="Item location">
        <button className="page-back" onClick={onBack}><ArrowLeft size={16} />Back</button>
        {trail.map((crumb) => (
          <span key={crumb.id}><ChevronRight size={13} aria-hidden="true" />
            <button onClick={() => onOpen(crumb)}>{crumb.title}</button></span>
        ))}
        {parent?.type === "page" && (
          <span><ChevronRight size={13} aria-hidden="true" /><button onClick={() => onOpen(parent)}>{parent.title}</button></span>
        )}
        {item.type !== "page" && <span className="space-crumb-type">{TYPE_LABEL[item.type]}</span>}
      </nav>
      {item.type === "page" ? <PageView {...props} />
        : item.type === "slides" ? <SlidesView agentKey={agentKey} item={item} />
          : <FileView agentKey={agentKey} item={item} />}
    </div>
  );
}
