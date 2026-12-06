import { useEffect, useRef, useState } from "react";
import { formatWhen, getJson, kadanPath, sendJson, storagePath, useAction } from "../server/api";
import { Pencil } from "lucide-react";
import Markdown from "./Markdown";
import ProblemMessage from "./ProblemMessage";
import { retryable } from "./problem";
import type { Resource } from "./types";
import { Button, Loading, Notice } from "./ui";

interface Version {
  version: number;
  created_at: string;
  snapshot: Resource;
}

interface Props {
  agentKey: string;
  agentName: string;
}

/**
 * A new agent's personality is a template it fills in while getting to know the person. Until then
 * the template is instructions for the agent, not something to show a person.
 */
function isGettingToKnow(markdown: string): boolean {
  return /^#\s*Onboarding\b/m.test(markdown) && /:\*\*\s*TODO\b/.test(markdown);
}

/** The one place to change how the agent acts and talks: the personality, **Edit**, and earlier versions. */
export default function PersonaEditor({ agentKey, agentName }: Props) {
  const [persona, setPersona] = useState<Resource | null | undefined>(undefined);
  const [markdown, setMarkdown] = useState("");
  const [versions, setVersions] = useState<Version[]>([]);
  const [viewing, setViewing] = useState<number | null>(null);
  const [loadError, setLoadError] = useState<unknown>("");
  const [notice, setNotice] = useState("");
  const [refresh, setRefresh] = useState(0);
  /** The text box shows only while editing; otherwise the personality reads as formatted text. */
  const [editing, setEditing] = useState(false);
  const action = useAction();
  /** The text last loaded or saved; null until the first load. */
  const savedText = useRef<string | null>(null);
  const [saved, setSaved] = useState<string | null>(null);
  const remember = (text: string) => {
    savedText.current = text;
    setSaved(text);
  };

  useEffect(() => {
    const controller = new AbortController();
    getJson<Resource | null>(`${kadanPath(agentKey)}/persona`, controller.signal)
      .then(async (value) => {
        if (controller.signal.aborted) return;
        // A reload keeps whatever the person has typed but not saved.
        const text = value?.markdown ?? "";
        const previous = savedText.current;
        setMarkdown((draft) => (previous === null || draft === previous ? text : draft));
        remember(text);
        setPersona(value);
        setLoadError("");
        const rows = value
          ? await getJson<Version[]>(`${storagePath(agentKey)}/resources/${value.id}/versions`, controller.signal)
          : [];
        if (!controller.signal.aborted) setVersions([...rows].sort((a, b) => b.version - a.version));
      })
      .catch((failure) => {
        if (!controller.signal.aborted) setLoadError(failure);
      });
    return () => controller.abort();
  }, [agentKey, refresh]);

  const changed = markdown !== (saved ?? "");
  const reload = () => setRefresh((value) => value + 1);
  // **Try again** saves what is typed now on top of the version loaded now.
  const latest = useRef({ markdown, version: persona?.version ?? null });
  useEffect(() => { latest.current = { markdown, version: persona?.version ?? null }; });

  async function save() {
    const { markdown, version } = latest.current;
    if (!markdown.trim()) return;
    setNotice("");
    await action.run(async () => {
      try {
        await sendJson<Resource>(`${kadanPath(agentKey)}/persona`, "PUT", {
          markdown, expected_version: version,
        });
      } catch (error) {
        // Load the version saved elsewhere quietly, so **Try again** saves on top of it.
        reload();
        throw retryable(error, () => void save());
      }
      setNotice("Saved.");
      remember(markdown);
      setEditing(false);
      reload();
    });
  }

  async function restore(version: Version) {
    if (!persona) return;
    setNotice("");
    await action.run(async () => {
      await sendJson(`${storagePath(agentKey)}/resources/${persona.id}/versions/${version.version}/restore`, "POST", {
        expected_version: persona.version,
      });
      setViewing(null);
      setMarkdown(version.snapshot.markdown);
      remember(version.snapshot.markdown);
      setNotice(`Restored version ${version.version}.`);
      reload();
    });
  }

  if (persona === undefined && !loadError) return <Loading>Loading…</Loading>;
  if (persona === undefined) {
    return <ProblemMessage error={loadError} about={{ item: "personality" }} onRetry={reload} />;
  }

  const open = editing || changed;
  const settling = isGettingToKnow(saved ?? "");
  return (
    <div className="persona-editor">
      <div className="persona-head">
        <span className="persona-label">
          Personality
          <span className="field-hint">How {agentName} acts and talks.</span>
        </span>
        {!open && (
          <Button onClick={() => setEditing(true)}>
            <Pencil size={14} aria-hidden="true" />
            {settling ? "Write it yourself" : "Edit"}
          </Button>
        )}
      </div>
      {open ? (
        <label className="persona-field">
          <span className="sr-only">Personality</span>
          <textarea rows={12} value={markdown} disabled={action.busy}
            onChange={(event) => { setMarkdown(event.target.value); setNotice(""); }} />
          <span className="field-hint">
            These are the instructions {agentName} follows. Write them the way you would describe a person.
          </span>
        </label>
      ) : settling ? (
        <div className="persona-settling">
          <p>
            <strong>{agentName} is still getting to know you.</strong> As you chat, {agentName} learns what to call
            itself, what to call you, and how you like to talk, then fills in its personality on its own.
          </p>
        </div>
      ) : (
        <div className="persona-preview">
          <Markdown>{saved ?? ""}</Markdown>
        </div>
      )}
      <ProblemMessage error={loadError} about={{ item: "personality" }} onRetry={reload} />
      <ProblemMessage error={action.error} about={{ item: "personality" }} retrying={action.busy}
        onDismiss={() => action.setError("")} />
      {notice && <Notice tone="success" onDismiss={() => setNotice("")}>{notice}</Notice>}
      {open && (
        <div className="persona-actions">
          <Button disabled={action.busy} onClick={() => { setMarkdown(saved ?? ""); setEditing(false); }}>
            {changed ? "Undo changes" : "Cancel"}
          </Button>
          <Button variant="primary" busy={action.busy} disabled={!changed || !markdown.trim()} onClick={() => void save()}>
            Save
          </Button>
        </div>
      )}

      {versions.length > 1 && (
        <details className="persona-versions">
          <summary>Earlier versions</summary>
          <p className="field-hint">Restoring a version makes it the current one.</p>
          <ul>
            {versions.map((version, index) => (
              <li key={version.version}>
                <div className="persona-version-row">
                  <span>
                    <strong>{index === 0 ? "Current version" : `Version ${version.version}`}</strong>
                    <small>{formatWhen(version.created_at)}</small>
                  </span>
                  <Button onClick={() => setViewing(viewing === version.version ? null : version.version)}>
                    {viewing === version.version ? "Hide" : "View"}
                  </Button>
                  {index > 0 && (
                    <Button disabled={action.busy} onClick={() => void restore(version)}>Restore</Button>
                  )}
                </div>
                {viewing === version.version && (
                  <div className="persona-version-preview"><Markdown>{version.snapshot.markdown}</Markdown></div>
                )}
              </li>
            ))}
          </ul>
        </details>
      )}
    </div>
  );
}
