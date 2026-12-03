import { useEffect, useId, useRef, useState, type ReactNode } from "react";
import {
  downloadModels,
  licenseNotices,
  llmModelId,
  llmVariantParts,
  modelsCanDownload,
  modelsComplete,
  modelsDownloading,
  modelsProgress,
  updateLlmModel,
  type CapabilityModel,
  type LlmQuant,
} from "../../hikari/api/settings";
import { modelName, modelSize, modelsSummary, STATE_LABEL, STATE_TONE, toAbility } from "../../server/abilities";
import { formatBytes } from "../../server/api";
import { useModels } from "../../server/useModels";
import ProblemMessage from "../ProblemMessage";
import { useServerConnection } from "../serverConnection";
import { Button, Choice, Loading, Notice, StatusPill } from "../ui";
import type { SettingsSectionProps } from "./types";

type Filter = "standard" | "unfiltered";

const SIZE_HINT: Record<LlmQuant, string> = {
  q4: "Replies faster and needs less memory and disk space.",
  q8: "Slightly better replies. Needs more memory and disk space.",
};

const FILTER_HINT: Record<Filter, string> = {
  standard: "The AI model may turn down some requests.",
  unfiltered: "The AI model replies more freely. You're responsible for how it's used.",
};

/** Asks before downloading: what, how big, and each license the person must accept. */
export function DownloadDialog({ pending, submitting, blocked, problem, onDownload, onClose }: {
  pending: CapabilityModel[];
  submitting: boolean;
  blocked: boolean;
  problem: ReactNode;
  onDownload: () => void;
  onClose: () => void;
}) {
  const dialog = useRef<HTMLDialogElement>(null);
  const titleId = useId();
  const [accepted, setAccepted] = useState(false);
  const notices = licenseNotices(pending);
  const bytes = pending.reduce((sum, row) => sum + modelSize(row.model), 0);

  useEffect(() => {
    const element = dialog.current;
    element?.showModal();
    return () => element?.close();
  }, []);

  return (
    <dialog ref={dialog} className="form-dialog models-dialog" aria-labelledby={titleId}
      onCancel={(event) => { event.preventDefault(); if (!submitting) onClose(); }}>
      <form onSubmit={(event) => { event.preventDefault(); onDownload(); }}>
        <h2 id={titleId}>{pending.length === 1 ? `Download ${toAbility(pending[0]).name}?` : "Download AI models?"}</h2>
        <p className="field-hint">
          This downloads {pending.length} {pending.length === 1 ? "AI model" : "AI models"} and uses about{" "}
          {formatBytes(bytes)} of disk space. You can keep using Kadan.
        </p>
        {notices.map((model) => (
          <p key={model.id} className="models-license">
            <strong>{modelName(model)}:</strong> {model.license_notice}{" "}
            {model.license_url && <a href={model.license_url} target="_blank" rel="noreferrer">Read the license</a>}
          </p>
        ))}
        {notices.length > 0 && (
          <label className="models-accept">
            <input type="checkbox" checked={accepted} disabled={submitting}
              onChange={(event) => setAccepted(event.target.checked)} />
            I’ve read and accept each license shown.
          </label>
        )}
        {problem}
        <div className="form-actions">
          <button type="button" autoFocus disabled={submitting} onClick={onClose}>Cancel</button>
          <Button variant="primary" type="submit" busy={submitting} busyLabel="Starting download…"
            disabled={blocked || pending.length === 0 || (notices.length > 0 && !accepted)}>
            {notices.length ? "Accept and download" : "Download"}
          </Button>
        </div>
      </form>
    </dialog>
  );
}

/** AI models: what the agent can do, the downloads behind it, and the chat model's size and filter. */
export default function AiModelsSection({ desktopMode, onOpenSection }: SettingsSectionProps) {
  const serverConnection = useServerConnection();
  const models = useModels();
  const [confirm, setConfirm] = useState<CapabilityModel[] | null>(null);
  const rows = models.rows;

  if (!rows && serverConnection.state !== "connected") {
    return (
      <Notice
        actions={
          <>
            {serverConnection.state === "auth_required" ? (
              <Button variant="primary" onClick={serverConnection.openSignIn}>
                Sign in
              </Button>
            ) : (
              <Button onClick={serverConnection.retry}>Try again</Button>
            )}
            {desktopMode && serverConnection.mode === "host" && (
              <Button onClick={() => onOpenSection("advanced")}>Open Advanced</Button>
            )}
          </>
        }
      >
        AI models aren't connected right now.
      </Notice>
    );
  }
  const abilities = rows?.map(toAbility) ?? [];
  const summary = rows ? modelsSummary(abilities) : null;
  const downloading = !!rows && modelsDownloading(rows);
  const canDownload = !!rows && modelsCanDownload(rows);
  const complete = !!rows && modelsComplete(rows);
  const totalBytes = abilities.reduce((sum, ability) => sum + ability.sizeBytes, 0);
  const blocked = models.submitting || models.needsRefresh;

  function ask(selection: CapabilityModel[]) {
    setConfirm(selection.filter((row) => modelsCanDownload([row])));
  }

  const language = rows?.find((row) => row.capability.id === "inkling-2-mini")?.model ?? null;
  const variant = language ? llmVariantParts(language.id) : null;
  const languageAbility = abilities.find((ability) => ability.id === "inkling-2-mini");
  const languageBusy = languageAbility?.state === "downloading" || languageAbility?.state === "waiting";
  function switchLanguage(quant: LlmQuant, abliterated: boolean) {
    const next = llmModelId(quant, abliterated);
    if (!language || next === language.id) return;
    void models.run((signal) => updateLlmModel(next, signal), "Couldn't change the chat AI model.");
  }

  const failure = models.actionError || models.error;
  const problem = (
    <>
      <ProblemMessage error={failure} onRetry={models.reload} retrying={models.submitting} />
      {Boolean(failure) && models.needsRefresh && (
        <p className="field-hint">Some downloads may have started.</p>
      )}
    </>
  );

  return (
    <>
      {!confirm && problem}
      {!rows && !models.error && <Loading>Loading AI models…</Loading>}

      {rows && summary && (
        <section className="page-card settings-card" aria-labelledby="models-summary-title">
          <div className="settings-row models-summary">
            <div className="settings-setting-text">
              <h3 id="models-summary-title" className="models-summary-title" aria-live="polite">
                <StatusPill tone={summary.tone}>{summary.title}</StatusPill>
              </h3>
              <span className="field-hint">
                {summary.detail} All AI models need {formatBytes(totalBytes)} of disk space.
              </span>
            </div>
            {!complete && (
              <Button variant="primary" disabled={blocked || !canDownload} onClick={() => ask(rows)}>
                {downloading ? `Downloading… ${modelsProgress(rows)}%` : canDownload ? "Download everything" : "Nothing to download"}
              </Button>
            )}
          </div>

          <ul className="settings-list models-list">
            {abilities.map((ability, index) => {
              const row = rows[index];
              return (
                <li key={ability.id} className="settings-list-item">
                  <div className="settings-row">
                    <div className="settings-setting-text">
                      <strong>{ability.name}</strong>
                      <span className="field-hint">{ability.description}</span>
                      {ability.modelName && (
                        <small className="models-name"
                          title={ability.model?.license ? `License: ${ability.model.license}` : undefined}>
                          {ability.modelName} · {formatBytes(ability.sizeBytes)}
                        </small>
                      )}
                    </div>
                    <div className="settings-row-actions">
                      {ability.state === "needs_download" || ability.state === "failed" ? (
                        <Button disabled={blocked} onClick={() => ask([row])}>
                          {ability.state === "failed" ? "Try again" : "Download"}
                        </Button>
                      ) : (
                        <StatusPill tone={STATE_TONE[ability.state]}>
                          {ability.state === "downloading" ? `${ability.progress}%` : STATE_LABEL[ability.state]}
                        </StatusPill>
                      )}
                    </div>
                  </div>
                  {(ability.state === "downloading" || ability.state === "waiting") && (
                    <progress className="models-progress" aria-label={`${ability.name} download progress`}
                      max={100} value={ability.state === "waiting" ? undefined : ability.progress} />
                  )}
                  {ability.state === "not_running" && (
                    <div className="settings-row models-note">
                      <p className="field-hint settings-row-note">Restart Kadan to see if this ability is ready.</p>
                      <Button onClick={() => onOpenSection("advanced")}>Open Advanced</Button>
                    </div>
                  )}
                  {ability.error && (
                    <ProblemMessage error={{ message: "The download didn't finish.", detail: ability.error }} />
                  )}
                </li>
              );
            })}
          </ul>
        </section>
      )}

      {variant && (
        <details className="page-card settings-card models-more">
          <summary>More options</summary>
          <div className="settings-row models-option">
            <div className="settings-setting-text">
              <strong>Chat AI model size</strong>
              <span className="field-hint">{SIZE_HINT[variant.quant]}</span>
            </div>
            <Choice<LlmQuant>
              label="Chat AI model size"
              value={variant.quant}
              disabled={blocked || languageBusy}
              options={[{ value: "q4", label: "Smaller" }, { value: "q8", label: "Higher quality" }]}
              onChange={(quant) => switchLanguage(quant, variant.abliterated)}
            />
          </div>
          <div className="settings-row models-option">
            <div className="settings-setting-text">
              <strong>Content filter</strong>
              <span className="field-hint">{FILTER_HINT[variant.abliterated ? "unfiltered" : "standard"]}</span>
            </div>
            <Choice<Filter>
              label="Content filter"
              value={variant.abliterated ? "unfiltered" : "standard"}
              disabled={blocked || languageBusy}
              options={[{ value: "standard", label: "Standard" }, { value: "unfiltered", label: "Unfiltered" }]}
              onChange={(filter) => switchLanguage(variant.quant, filter === "unfiltered")}
            />
          </div>
          <p className="field-hint settings-row-note">You may need another download if you change these settings.</p>
        </details>
      )}

      {confirm && (
        <DownloadDialog
          pending={confirm}
          submitting={models.submitting}
          blocked={blocked}
          problem={problem}
          onClose={() => !models.submitting && setConfirm(null)}
          onDownload={() => void models.run((signal) => downloadModels(confirm, true, signal), "Couldn't start the download.")
            .then((ok) => ok && setConfirm(null))}
        />
      )}
    </>
  );
}
