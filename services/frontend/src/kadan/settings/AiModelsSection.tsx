import { useEffect, useId, useRef, useState, type ReactNode } from "react";
import {
  downloadModels,
  licenseNotices,
  llmFamily,
  llmModelId,
  llmVariantParts,
  modelsCanDownload,
  modelsComplete,
  modelsDownloading,
  modelsProgress,
  qwen4ModelId,
  qwen4Parts,
  remainingDownloadBytes,
  updateLlmModel,
  type CapabilityModel,
  type LlmFamily,
  type LlmModelId,
  type LlmQuant,
  type Qwen4MemoryDetail,
  type Qwen4Size,
} from "../../hikari/api/settings";
import { modelName, modelSize, modelsSummary, STATE_LABEL, STATE_TONE, toAbility } from "../../server/abilities";
import { formatBytes } from "../../server/api";
import { useModels } from "../../server/useModels";
import ProblemMessage from "../ProblemMessage";
import NetworkAgentSwitcher from "../NetworkAgentSwitcher";
import {
  hikariBaseForMachine,
  listNetworkAgents,
  type NetworkAgentPublic,
} from "../networkAgents";
import { useServerConnection } from "../serverConnection";
import { Button, Choice, Loading, Notice, StatusPill } from "../ui";
import type { SettingsSectionProps } from "./types";

type Filter = "standard" | "unfiltered";

const FAMILY_HINT: Record<LlmFamily, string> = {
  "inkling-2-mini": "Fast everyday model with overnight learning and custom filter options.",
  "qwen4-35b": "Larger reasoning and vision model for deeper answers. Only one chat model is active at a time.",
};

const SIZE_HINT: Record<LlmQuant, string> = {
  q4: "Replies faster and needs less memory and disk space.",
  q8: "Slightly better replies. Needs more memory and disk space.",
};

const QWEN4_SIZE_HINT: Record<Qwen4Size, string> = {
  q2: "Fits 8 GB graphics cards and uses the least memory.",
  q4: "Balanced speed and quality for most computers.",
  q8: "Best detail, needs more memory and disk space.",
};

const QWEN4_MEMORY_HINT: Record<Qwen4MemoryDetail, string> = {
  q4: "Smaller built-in facts table (separate from Kadan Memories). Uses less disk space and system RAM.",
  q8: "More accurate built-in facts table (separate from Kadan Memories). Uses more disk space and system RAM.",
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
  const totalBytes = pending.reduce((sum, row) => sum + modelSize(row.model), 0);
  const downloadBytes = pending.reduce((sum, row) => sum + remainingDownloadBytes(row.model), 0);
  const reusesShared = downloadBytes > 0 && downloadBytes < totalBytes;
  const linkedLicenses = pending
    .map((row) => row.model)
    .filter((model): model is NonNullable<CapabilityModel["model"]> =>
      Boolean(model && model.license_url && !model.license_notice),
    );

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
          {reusesShared
            ? `Shared files already on this computer will be reused, so this only downloads about ${formatBytes(downloadBytes)} (instead of ${formatBytes(totalBytes)}). You can keep using Kadan.`
            : `This downloads ${pending.length} ${pending.length === 1 ? "AI model" : "AI models"} and uses about ${formatBytes(downloadBytes || totalBytes)} of disk space. You can keep using Kadan.`}
        </p>
        {notices.map((model) => (
          <p key={model.id} className="models-license">
            <strong>{modelName(model)}:</strong> {model.license_notice}{" "}
            {model.license_url && <a href={model.license_url} target="_blank" rel="noreferrer">Read the license</a>}
          </p>
        ))}
        {linkedLicenses.map((model) => (
          <p key={model.id} className="models-license">
            <strong>{modelName(model)}:</strong> Apache 2.0 license.{" "}
            <a href={model.license_url!} target="_blank" rel="noreferrer">Read the license</a>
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
  const [networkAgents, setNetworkAgents] = useState<NetworkAgentPublic[]>([]);
  const [selectedMachineId, setSelectedMachineId] = useState<string | null>(
    () => serverConnection.localAgentEnabled ? (serverConnection.machineId ?? null) : null,
  );
  useEffect(() => {
    let active = true;
    void listNetworkAgents()
      .then((list) => {
        if (!active) return;
        setNetworkAgents(list);
        setSelectedMachineId((current) => {
          if (current && list.some((a) => a.machine_id === current)) return current;
          if (
            serverConnection.localAgentEnabled &&
            serverConnection.machineId &&
            list.some((a) => a.machine_id === serverConnection.machineId)
          ) {
            return serverConnection.machineId;
          }
          return list[0]?.machine_id ?? current;
        });
      })
      .catch(() => {
        // Older backend or disconnected server: fall back cleanly to default/local Hikari.
      });
    return () => {
      active = false;
    };
  }, [serverConnection.machineId, serverConnection.localAgentEnabled]);

  const activeNetAgent =
    networkAgents.find((a) => a.machine_id === selectedMachineId) ?? null;
  const targetingOwnLocalOffline =
    desktopMode &&
    serverConnection.mode === "connect" &&
    Boolean(serverConnection.localAgentEnabled) &&
    (!selectedMachineId || selectedMachineId === serverConnection.machineId);
  const selectedRemoteOffline =
    activeNetAgent !== null &&
    !activeNetAgent.online &&
    activeNetAgent.machine_id !== serverConnection.machineId;
  const hikariBase = hikariBaseForMachine({
    targetMachineId: selectedMachineId,
    agents: networkAgents,
    desktopMode,
    desktopRunMode: serverConnection.mode,
    thisMachineId: serverConnection.machineId,
    localAgentEnabled: serverConnection.localAgentEnabled,
  });
  const canPoll =
    !selectedRemoteOffline &&
    (serverConnection.state === "connected" || targetingOwnLocalOffline);
  const models = useModels(hikariBase, canPoll);
  const [confirm, setConfirm] = useState<CapabilityModel[] | null>(null);
  const rows = models.rows;

  if (selectedRemoteOffline && activeNetAgent) {
    return (
      <>
        <NetworkAgentSwitcher
          agents={networkAgents}
          selectedMachineId={selectedMachineId}
          onSelect={setSelectedMachineId}
          label="AI models on"
        />
        <Notice>
          {activeNetAgent.computer_name} is offline. Open Kadan there to view or download its AI models.
        </Notice>
      </>
    );
  }

  if (!rows && serverConnection.state !== "connected" && !targetingOwnLocalOffline) {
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
  const family = language ? llmFamily(language.id) : null;
  const inklingVariant = language && family === "inkling-2-mini" ? llmVariantParts(language.id) : null;
  const qwen4Variant = language && family === "qwen4-35b" ? qwen4Parts(language.id) : null;
  const languageAbility = abilities.find((ability) => ability.id === "inkling-2-mini");
  const languageBusy = languageAbility?.state === "downloading" || languageAbility?.state === "waiting";
  function selectLanguageModel(next: LlmModelId) {
    if (!language || next === language.id) return;
    void models.run(
      (signal) => updateLlmModel(next, signal, hikariBase),
      "Couldn't change the chat AI model.",
    );
  }
  function switchFamily(nextFamily: LlmFamily) {
    if (nextFamily === family) return;
    selectLanguageModel(nextFamily === "qwen4-35b" ? qwen4ModelId("q4", "q4") : llmModelId("q4", false));
  }
  function switchInkling(quant: LlmQuant, abliterated: boolean) {
    selectLanguageModel(llmModelId(quant, abliterated));
  }
  function switchQwen4(size: Qwen4Size, memoryDetail: Qwen4MemoryDetail) {
    selectLanguageModel(qwen4ModelId(size, memoryDetail));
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
      <NetworkAgentSwitcher
        agents={networkAgents}
        selectedMachineId={selectedMachineId}
        onSelect={setSelectedMachineId}
        label="AI models on"
      />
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
                          {ability.state === "needs_download" && ability.remainingBytes > 0 && ability.remainingBytes < ability.sizeBytes
                            ? `${ability.modelName} · ${formatBytes(ability.remainingBytes)} to download (shared files reused)`
                            : `${ability.modelName} · ${formatBytes(ability.sizeBytes)}`}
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

      {family && (
        <details className="page-card settings-card models-more">
          <summary>More options</summary>
          <div className="settings-row models-option">
            <div className="settings-setting-text">
              <strong>Chat AI model</strong>
              <span className="field-hint">{FAMILY_HINT[family]}</span>
            </div>
            <Choice<LlmFamily>
              label="Chat AI model"
              value={family}
              disabled={blocked || languageBusy}
              options={[
                { value: "inkling-2-mini", label: "Inkling 2 Mini" },
                { value: "qwen4-35b", label: "Qwen 4 35B" },
              ]}
              onChange={switchFamily}
            />
          </div>
          {inklingVariant && (
            <>
              <div className="settings-row models-option">
                <div className="settings-setting-text">
                  <strong>Chat AI model size</strong>
                  <span className="field-hint">{SIZE_HINT[inklingVariant.quant]}</span>
                </div>
                <Choice<LlmQuant>
                  label="Chat AI model size"
                  value={inklingVariant.quant}
                  disabled={blocked || languageBusy}
                  options={[{ value: "q4", label: "Smaller" }, { value: "q8", label: "Higher quality" }]}
                  onChange={(quant) => switchInkling(quant, inklingVariant.abliterated)}
                />
              </div>
              <div className="settings-row models-option">
                <div className="settings-setting-text">
                  <strong>Content filter</strong>
                  <span className="field-hint">{FILTER_HINT[inklingVariant.abliterated ? "unfiltered" : "standard"]}</span>
                </div>
                <Choice<Filter>
                  label="Content filter"
                  value={inklingVariant.abliterated ? "unfiltered" : "standard"}
                  disabled={blocked || languageBusy}
                  options={[{ value: "standard", label: "Standard" }, { value: "unfiltered", label: "Unfiltered" }]}
                  onChange={(filter) => switchInkling(inklingVariant.quant, filter === "unfiltered")}
                />
              </div>
            </>
          )}
          {qwen4Variant && (
            <>
              <div className="settings-row models-option">
                <div className="settings-setting-text">
                  <strong>Size &amp; quality</strong>
                  <span className="field-hint">{QWEN4_SIZE_HINT[qwen4Variant.size]}</span>
                </div>
                <Choice<Qwen4Size>
                  label="Size & quality"
                  value={qwen4Variant.size}
                  disabled={blocked || languageBusy}
                  options={[
                    { value: "q2", label: "Compact" },
                    { value: "q4", label: "Standard" },
                    { value: "q8", label: "Higher quality" },
                  ]}
                  onChange={(size) => switchQwen4(size, qwen4Variant.memoryDetail)}
                />
              </div>
              <div className="settings-row models-option">
                <div className="settings-setting-text">
                  <strong>Built-in knowledge</strong>
                  <span className="field-hint">{QWEN4_MEMORY_HINT[qwen4Variant.memoryDetail]}</span>
                </div>
                <Choice<Qwen4MemoryDetail>
                  label="Built-in knowledge"
                  value={qwen4Variant.memoryDetail}
                  disabled={blocked || languageBusy}
                  options={[
                    { value: "q4", label: "Balanced" },
                    { value: "q8", label: "Higher accuracy" },
                  ]}
                  onChange={(detail) => switchQwen4(qwen4Variant.size, detail)}
                />
              </div>
            </>
          )}
          <p className="field-hint settings-row-note">
            {family === "qwen4-35b"
              ? "Shared files are reused automatically when you switch options, so you only download what changed."
              : "You may need another download if you change these settings."}
          </p>
        </details>
      )}

      {confirm && (
        <DownloadDialog
          pending={confirm}
          submitting={models.submitting}
          blocked={blocked}
          problem={problem}
          onClose={() => !models.submitting && setConfirm(null)}
          onDownload={() => void models.run((signal) => downloadModels(confirm, true, signal, hikariBase), "Couldn't start the download.")
            .then((ok) => ok && setConfirm(null))}
        />
      )}
    </>
  );
}
