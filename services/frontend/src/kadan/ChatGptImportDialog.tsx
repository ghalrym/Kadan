import { useRef, useState } from "react";
import { FileArchive, Upload, X } from "lucide-react";
import {
  CHATGPT_IMPORT_CATEGORIES,
  defaultSelectedCategories,
  formatExportSize,
  validateChatGptExportZip,
  type ChatGptExportSelection,
  type ChatGptImportCategoryId,
} from "./chatgptImport";
import Dialog from "./Dialog";
import ProblemMessage from "./ProblemMessage";
import { Button, Notice } from "./ui";

export interface ChatGptImportRequest {
  selection: ChatGptExportSelection<File>;
  categories: ChatGptImportCategoryId[];
}

interface Props {
  agentName: string;
  onClose: () => void;
  /** Optional callback when the user starts an import with a validated .zip and chosen sections. */
  onStartImport?: (request: ChatGptImportRequest) => void;
}

async function readZipSlice(file: File, start: number, end: number): Promise<Uint8Array> {
  const buffer = await file.slice(start, end).arrayBuffer();
  return new Uint8Array(buffer);
}

/** Popup for choosing a ChatGPT data export .zip file and picking what to import into an agent. */
export default function ChatGptImportDialog({ agentName, onClose, onStartImport }: Props) {
  const fileInput = useRef<HTMLInputElement>(null);
  const selectionSeq = useRef(0);
  const [dragging, setDragging] = useState(false);
  const [checking, setChecking] = useState(false);
  const [selection, setSelection] = useState<ChatGptExportSelection<File> | null>(null);
  const [selectedCategories, setSelectedCategories] = useState<ChatGptImportCategoryId[]>([]);
  const [error, setError] = useState<unknown>("");
  const [submitted, setSubmitted] = useState(false);

  function clearSelection() {
    selectionSeq.current += 1;
    setSelection(null);
    setSelectedCategories([]);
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
    const result = await validateChatGptExportZip(
      files,
      (file) => readZipSlice(file, 0, 4),
      readZipSlice,
    );
    if (selectionSeq.current !== seq) return;
    setChecking(false);
    if (result.kind === "error") {
      setSelection(null);
      setSelectedCategories([]);
      setError({ message: result.message, detail: result.detail });
      return;
    }
    setSelection(result.selection);
    setSelectedCategories(defaultSelectedCategories(result.selection.summary));
  }

  function toggleCategory(id: ChatGptImportCategoryId) {
    setSubmitted(false);
    setSelectedCategories((current) =>
      current.includes(id)
        ? current.filter((item) => item !== id)
        : CHATGPT_IMPORT_CATEGORIES.map((cat) => cat.id).filter(
            (catId) => catId === id || current.includes(catId),
          ),
    );
  }

  function submit(event: React.FormEvent) {
    event.preventDefault();
    if (!selection || checking || !selectedCategories.length) return;
    if (onStartImport) {
      onStartImport({ selection, categories: selectedCategories });
      return;
    }
    setSubmitted(true);
  }

  const chosenLabels = CHATGPT_IMPORT_CATEGORIES
    .filter((cat) => selectedCategories.includes(cat.id))
    .map((cat) => cat.label);

  return (
    <Dialog title="Import from ChatGPT" onClose={onClose} size="medium" className="chatgpt-import-dialog">
      <form className="chatgpt-import-form" onSubmit={submit}>
        <p className="field-hint">
          Choose the <code>.zip</code> file from your ChatGPT data export, then pick what you want
          to bring into {agentName}.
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
          <>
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

            <fieldset className="chatgpt-import-options">
              <legend>What to import</legend>
              <ul className="chatgpt-import-checklist">
                {CHATGPT_IMPORT_CATEGORIES.map((category) => {
                  const checked = selectedCategories.includes(category.id);
                  const detected = selection.summary[category.id];
                  const badge =
                    detected.present === false
                      ? "Not in this export"
                      : detected.summary;
                  return (
                    <li key={category.id}>
                      <label
                        className={`chatgpt-import-option${checked ? " selected" : ""}${detected.present === false ? " missing" : ""}`}
                      >
                        <input
                          type="checkbox"
                          checked={checked}
                          onChange={() => toggleCategory(category.id)}
                        />
                        <span className="chatgpt-import-option-text">
                          <span className="chatgpt-import-option-head">
                            <strong>{category.label}</strong>
                            {badge && (
                              <span className={`chatgpt-import-badge${detected.present === false ? " muted" : ""}`}>
                                {badge}
                              </span>
                            )}
                          </span>
                          <span className="field-hint">{category.description}</span>
                        </span>
                      </label>
                    </li>
                  );
                })}
              </ul>
            </fieldset>
          </>
        )}

        <ProblemMessage error={error} />

        {selection && !selectedCategories.length && (
          <Notice tone="warning">Choose at least one item above to import.</Notice>
        )}

        {selection && submitted && (
          <Notice tone="success">
            Ready to import {chosenLabels.join(", ")} from “{selection.name}” into {agentName}.
            Running the full import pipeline is tracked in the ChatGPT Import plan.
          </Notice>
        )}

        <div className="form-actions">
          <Button onClick={onClose}>Cancel</Button>
          <Button
            variant="primary"
            type="submit"
            disabled={!selection || checking || !selectedCategories.length}
          >
            Start import
          </Button>
        </div>
      </form>
    </Dialog>
  );
}
