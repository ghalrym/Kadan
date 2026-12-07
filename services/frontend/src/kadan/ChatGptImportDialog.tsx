import { useRef, useState } from "react";
import { FileArchive, Upload, X } from "lucide-react";
import {
  formatExportSize,
  validateChatGptExportZip,
  type ChatGptExportSelection,
} from "./chatgptImport";
import Dialog from "./Dialog";
import ProblemMessage from "./ProblemMessage";
import { Button, Notice } from "./ui";

interface Props {
  agentName: string;
  onClose: () => void;
  /** Optional callback when the user starts an import with a validated .zip file. */
  onStartImport?: (selection: ChatGptExportSelection<File>) => void;
}

async function readZipHeader(file: File): Promise<Uint8Array> {
  const buffer = await file.slice(0, 4).arrayBuffer();
  return new Uint8Array(buffer);
}

/** Popup for choosing a ChatGPT data export .zip file to import into an agent. */
export default function ChatGptImportDialog({ agentName, onClose, onStartImport }: Props) {
  const fileInput = useRef<HTMLInputElement>(null);
  const selectionSeq = useRef(0);
  const [dragging, setDragging] = useState(false);
  const [checking, setChecking] = useState(false);
  const [selection, setSelection] = useState<ChatGptExportSelection<File> | null>(null);
  const [error, setError] = useState<unknown>("");
  const [submitted, setSubmitted] = useState(false);

  function clearSelection() {
    selectionSeq.current += 1;
    setSelection(null);
    setError("");
    setSubmitted(false);
    setChecking(false);
    if (fileInput.current) fileInput.current.value = "";
  }

  async function pickFiles(files: readonly File[]) {
    if (!files.length) return;
    const seq = ++selectionSeq.current;
    setChecking(true);
    setError("");
    setSubmitted(false);
    const result = await validateChatGptExportZip(files, readZipHeader);
    if (selectionSeq.current !== seq) return;
    setChecking(false);
    if (result.kind === "error") {
      setSelection(null);
      setError({ message: result.message, detail: result.detail });
      return;
    }
    setSelection(result.selection);
  }

  function submit(event: React.FormEvent) {
    event.preventDefault();
    if (!selection || checking) return;
    if (onStartImport) {
      onStartImport(selection);
      return;
    }
    setSubmitted(true);
  }

  return (
    <Dialog title="Import from ChatGPT" onClose={onClose} size="medium" className="chatgpt-import-dialog">
      <form className="chatgpt-import-form" onSubmit={submit}>
        <p className="field-hint">
          Choose the <code>.zip</code> file from your ChatGPT data export to bring your chat history
          and memories into {agentName}.
        </p>

        <div
          className={`chatgpt-import-drop ${dragging ? "dragging" : ""}`}
          hidden={!!selection}
          onDragOver={(event) => {
            event.preventDefault();
            setDragging(true);
          }}
          onDragLeave={() => setDragging(false)}
          onDrop={(event) => {
            event.preventDefault();
            setDragging(false);
            void pickFiles(Array.from(event.dataTransfer.files ?? []));
          }}
        >
          <span className="chatgpt-import-drop-icon" aria-hidden="true">
            <Upload size={22} />
          </span>
          <p className="chatgpt-import-drop-title">Drop your ChatGPT export zip here</p>
          <p className="field-hint">Accepts the .zip folder downloaded from ChatGPT’s Data Export.</p>
          <div className="chatgpt-import-drop-actions">
            <Button
              disabled={checking}
              onClick={() => fileInput.current?.click()}
            >
              <FileArchive size={16} aria-hidden="true" />
              {checking ? "Checking…" : "Choose zip file"}
            </Button>
          </div>
          <input
            ref={fileInput}
            type="file"
            hidden
            accept=".zip,application/zip,application/x-zip-compressed"
            onChange={(event) => {
              void pickFiles(Array.from(event.target.files ?? []));
              event.target.value = "";
            }}
          />
        </div>

        {selection && (
          <div className="chatgpt-import-file">
            <span className="chatgpt-import-file-icon" aria-hidden="true">
              <FileArchive size={18} />
            </span>
            <span className="chatgpt-import-file-meta">
              <strong>{selection.name}</strong>
              <span className="field-hint">{formatExportSize(selection.size)}</span>
            </span>
            <button
              type="button"
              className="icon"
              aria-label="Remove selected zip file"
              title="Remove selected zip file"
              onClick={clearSelection}
            >
              <X size={16} aria-hidden="true" />
            </button>
          </div>
        )}

        <ProblemMessage error={error} />

        {selection && !submitted && (
          <Notice tone="info">
            Ready to import into {agentName}. Your current chats and memories won’t change until the
            import starts.
          </Notice>
        )}

        {selection && submitted && (
          <Notice tone="success">
            “{selection.name}” ({formatExportSize(selection.size)}) is checked and ready. Running the
            import into {agentName} is coming next on this branch.
          </Notice>
        )}

        <div className="form-actions">
          <Button onClick={onClose}>Cancel</Button>
          <Button variant="primary" type="submit" disabled={!selection || checking}>
            Start import
          </Button>
        </div>
      </form>
    </Dialog>
  );
}
