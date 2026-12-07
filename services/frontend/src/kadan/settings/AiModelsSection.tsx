import { useEffect, useState } from "react";
import {
  DEFAULT_CHAT_BACKEND,
  downloadModels,
  downloadModelsSnapshot,
  llmFamily,
  llmModelId,
  llmVariantParts,
  modelsCanDownload,
  modelsComplete,
  modelsDownloading,
  modelsProgress,
  qwen4ModelId,
  qwen4Parts,
  updateChatBackend,
  updateLlmModel,
  type CapabilityModel,
  type ChatBackendConfig,
  type ChatBackendMode,
  type LlmFamily,
  type LlmModelId,
  type LlmQuant,
  type Qwen4MemoryDetail,
  type Qwen4Size,
  type SubscriptionHarnessInfo,
  type SubscriptionProvider,
} from "../../hikari/api/settings";
import { modelsSummary, STATE_LABEL, STATE_TONE, toAbility } from "../../server/abilities";
import { formatBytes } from "../../server/api";
import { useModels } from "../../server/useModels";
import ProblemMessage, { ProblemDetails } from "../ProblemMessage";
import NetworkAgentSwitcher from "../NetworkAgentSwitcher";
import {
  hikariBaseForMachine,
  listNetworkAgents,
  type NetworkAgentPublic,
} from "../networkAgents";
import { useServerConnection } from "../serverConnection";
import { Button, Choice, Loading, Notice, StatusPill, type StatusTone } from "../ui";
import type { SettingsSectionProps } from "./types";

const SUBSCRIPTION_PROVIDER_ORDER: readonly { id: SubscriptionProvider; label: string }[] = [
  { id: "claude", label: "Claude" },
  { id: "codex", label: "Codex" },
  { id: "antigravity", label: "Antigravity" },
  { id: "grok", label: "Grok" },
];

const EFFORT_LABELS: Record<string, string> = {
  minimal: "Minimal",
  low: "Low",
  medium: "Medium",
  high: "High",
  xhigh: "Extra high",
  max: "Max",
};

function effortLabel(level: string): string {
  return EFFORT_LABELS[level] ?? level.charAt(0).toUpperCase() + level.slice(1);
}

function subscriptionPill(tool: SubscriptionHarnessInfo | null): { tone: StatusTone; label: string } {
  if (!tool) return { tone: "warn", label: "Choose a provider" };
  if (!tool.installed) return { tone: "problem", label: "Not installed" };
  if (tool.ready) return { tone: "ok", label: "Ready" };
  return { tone: "warn", label: "Sign in needed" };
}

const FAMILY_HINT: Record<LlmFamily, string> = {
  "inkling-2-mini": "Fast everyday model for chat, vision, and local Work tasks.",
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

/** AI models: what the agent can do, the downloads behind it, and the chat model's size options. */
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
  const rows = models.rows;
  const decisionRow = models.decisionRow ?? null;
  const chatBackend: ChatBackendConfig = models.chatBackend ?? DEFAULT_CHAT_BACKEND;
  const subscriptionStatus = models.subscriptionStatus ?? null;
  const chatMode: ChatBackendMode = chatBackend.mode === "subscription" ? "subscription" : "local";
  const subscriptionAvailable = subscriptionStatus !== null || chatMode === "subscription";
  const subscriptionConnected = Boolean(subscriptionStatus?.connected);
  const isSubscription = chatMode === "subscription";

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
  const subscriptionTools = subscriptionStatus?.harnesses ?? [];
  const selectedProvider = (
    chatBackend.subscription?.provider ??
    subscriptionStatus?.provider ??
    subscriptionTools.find((item) => item.ready)?.harness_id ??
    subscriptionTools.find((item) => item.installed)?.harness_id ??
    "claude"
  ) as SubscriptionProvider;
  const activeTool =
    subscriptionTools.find((item) => item.harness_id === selectedProvider) ?? null;
  const activeModels = activeTool?.models ?? [];
  const selectedSubModel =
    chatBackend.subscription?.model ??
    activeTool?.default_model ??
    activeModels[0]?.id ??
    "";
  const selectedModelMeta =
    activeModels.find((item) => item.id === selectedSubModel) ?? activeModels[0] ?? null;
  const availableEfforts = selectedModelMeta?.options?.effort ?? [];
  const selectedEffort = chatBackend.subscription?.effort ?? "";
  const subscriptionReady = Boolean(subscriptionStatus?.ready);

  // In Subscription mode, Chat & thinking is handled by the subscription card above,
  // and local downloads lead with Quick decisions (CPU) plus any optional media abilities.
  const mediaRows = rows ? rows.slice(1) : [];
  const subscriptionLocalRows: CapabilityModel[] = isSubscription
    ? [
        ...(decisionRow ? [decisionRow] : []),
        ...mediaRows.filter((row) => row.model !== null),
      ]
    : [];
  const displayRows = isSubscription ? subscriptionLocalRows : (rows ?? []);

  const abilities = displayRows.map(toAbility);
  const decisionAbility = isSubscription
    ? abilities.find((ability) => ability.id === "qwen3.5-2b-q4-k-m") ?? null
    : null;
  const summary = rows
    ? isSubscription
      ? (() => {
          if (!subscriptionReady) {
            return {
              tone: (activeTool?.installed === false ? "problem" : "warn") as StatusTone,
              title: activeTool?.installed === false ? "Coding tool not installed" : "Sign in to start chatting",
              detail:
                subscriptionStatus?.message ||
                "Connect a coding tool in Coding tools to power Chat & thinking.",
            };
          }
          if (decisionAbility && (decisionAbility.state === "downloading" || decisionAbility.state === "waiting")) {
            return {
              tone: "busy" as StatusTone,
              title: "Downloading Quick decisions…",
              detail: "Your agent can chat now. Automatic check-ins and pet moods start once Quick decisions finishes.",
            };
          }
          if (decisionAbility && decisionAbility.state !== "ready") {
            return {
              tone: "ok" as StatusTone,
              title: "Chat is ready",
              detail: "Your agent can chat now. Download Quick decisions for automatic check-ins and pet moods.",
            };
          }
          return {
            tone: "ok" as StatusTone,
            title: "Chat & quick decisions ready",
            detail: "Your agent chats with your subscription and runs quiet checks locally on your CPU.",
          };
        })()
      : modelsSummary(abilities)
    : null;
  const downloading = displayRows.length > 0 && modelsDownloading(displayRows);
  const canDownload = displayRows.length > 0 && modelsCanDownload(displayRows);
  const optionalCanDownload = !isSubscription && !!rows && modelsCanDownload(rows.slice(1));
  const complete = displayRows.length > 0 && modelsComplete(displayRows);
  const totalBytes = abilities.reduce((sum, ability) => sum + ability.sizeBytes, 0);
  const blocked = models.submitting || models.needsRefresh;

  function startDownload(selection: CapabilityModel[]) {
    const pending = selection.filter((row) => modelsCanDownload([row]));
    if (pending.length === 0) return;
    if (models.runSnapshot) {
      void models.runSnapshot(
        (signal) => downloadModelsSnapshot(pending, signal, hikariBase),
        "Couldn't start the download.",
      );
      return;
    }
    void models.run(
      (signal) => downloadModels(pending, signal, hikariBase),
      "Couldn't start the download.",
    );
  }

  function saveChatBackend(next: ChatBackendConfig) {
    if (models.runSnapshot) {
      void models.runSnapshot(
        (signal) => updateChatBackend(next, signal, hikariBase),
        "Couldn't update the Chat & thinking source.",
      );
      return;
    }
    void models.run(
      async (signal) => (await updateChatBackend(next, signal, hikariBase)).rows,
      "Couldn't update the Chat & thinking source.",
    );
  }

  function switchChatMode(nextMode: ChatBackendMode) {
    if (nextMode === chatMode) return;
    if (nextMode === "local") {
      saveChatBackend({
        mode: "local",
        subscription: chatBackend.subscription ?? null,
      });
      return;
    }
    const defaultTool =
      subscriptionTools.find((item) => item.harness_id === chatBackend.subscription?.provider) ??
      subscriptionTools.find((item) => item.ready) ??
      subscriptionTools.find((item) => item.installed) ??
      null;
    const provider = (defaultTool?.harness_id ?? "claude") as SubscriptionProvider;
    saveChatBackend({
      mode: "subscription",
      subscription: {
        provider,
        model:
          provider === chatBackend.subscription?.provider
            ? (chatBackend.subscription?.model ?? defaultTool?.default_model ?? null)
            : (defaultTool?.default_model ?? null),
        effort:
          provider === chatBackend.subscription?.provider
            ? (chatBackend.subscription?.effort ?? null)
            : null,
      },
    });
  }

  function selectSubscriptionProvider(provider: SubscriptionProvider) {
    if (provider === selectedProvider && isSubscription) return;
    const tool = subscriptionTools.find((item) => item.harness_id === provider) ?? null;
    saveChatBackend({
      mode: "subscription",
      subscription: {
        provider,
        model: tool?.default_model ?? tool?.models?.[0]?.id ?? null,
        effort: null,
      },
    });
  }

  function selectSubscriptionModel(modelId: string) {
    saveChatBackend({
      mode: "subscription",
      subscription: {
        provider: selectedProvider,
        model: modelId || null,
        effort: null,
      },
    });
  }

  function selectSubscriptionEffort(effort: string) {
    saveChatBackend({
      mode: "subscription",
      subscription: {
        provider: selectedProvider,
        model: selectedSubModel || null,
        effort: effort || null,
      },
    });
  }

  const languageRow = !isSubscription
    ? (rows?.find((row) => row.capability.id === "inkling-2-mini") ?? null)
    : null;
  const language = languageRow?.model ?? null;
  const family = language ? llmFamily(language.id) : null;
  const inklingVariant = language && family === "inkling-2-mini" ? llmVariantParts(language.id) : null;
  const qwen4Variant = language && family === "qwen4-35b" ? qwen4Parts(language.id) : null;
  const languageAbility = !isSubscription
    ? abilities.find((ability) => ability.id === "inkling-2-mini")
    : undefined;
  const languageBusy = languageAbility?.state === "downloading" || languageAbility?.state === "waiting";
  /** Chat can't be used yet, so the page leads with it and calls the rest optional. */
  const chatPending = Boolean(
    !isSubscription &&
      languageAbility &&
      languageAbility.state !== "ready" &&
      abilities[0]?.id === "inkling-2-mini",
  );
  function selectLanguageModel(next: LlmModelId) {
    if (!language || next === language.id) return;
    void models.run(
      (signal) => updateLlmModel(next, signal, hikariBase),
      "Couldn't change the chat AI model.",
    );
  }
  function switchFamily(nextFamily: LlmFamily) {
    if (nextFamily === family) return;
    selectLanguageModel(nextFamily === "qwen4-35b" ? qwen4ModelId("q4", "q4") : llmModelId("q4"));
  }
  function switchInkling(quant: LlmQuant) {
    selectLanguageModel(llmModelId(quant));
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
      {problem}
      {!rows && !models.error && <Loading>Loading AI models…</Loading>}


      {rows && summary && (
        <section className="page-card settings-card" aria-labelledby="models-summary-title">
          <div className="settings-row models-summary">
            <div className="settings-setting-text">
              <h3 id="models-summary-title" className="models-summary-title" aria-live="polite">
                <StatusPill tone={summary.tone}>
                  {languageAbility?.state === "downloading" || languageAbility?.state === "waiting"
                    ? languageRow && modelsDownloading([languageRow])
                      ? `Getting chat ready · ${modelsProgress([languageRow])}%`
                      : "Getting chat ready"
                    : downloading
                      ? `Downloading… ${modelsProgress(displayRows)}%`
                      : summary.title}
                </StatusPill>
              </h3>
              <span className="field-hint">
                {chatPending
                  ? "Your agent can chat as soon as Chat & thinking finishes. The other abilities are optional."
                  : summary.detail}
                {totalBytes > 0 &&
                  ` ${isSubscription ? "Local downloads here need" : "All AI models need"} ${formatBytes(totalBytes).replace(" ", "\u00a0")} of disk space.`}
              </span>
            </div>
            {!complete && canDownload && !chatPending && !isSubscription && (
              <Button variant="primary" disabled={blocked} onClick={() => startDownload(displayRows)}>
                Download everything
              </Button>
            )}
          </div>

          {subscriptionAvailable && (
            <div className="models-backend-box">
              <div className="settings-row models-option">
                <div className="settings-setting-text">
                  <strong>Chat &amp; thinking source</strong>
                  <span className="field-hint">
                    {isSubscription
                      ? "Sends your chats, saved memories, and preferences to your signed-in provider for replies and tools. No graphics card required."
                      : "Runs privately on this computer, or switch to a subscription (which sends chats, memories, and preferences to your chosen provider)."}
                  </span>
                </div>
                <Choice<ChatBackendMode>
                  label="Chat & thinking source"
                  value={chatMode}
                  disabled={blocked || languageBusy}
                  options={[
                    { value: "local", label: "Local AI" },
                    { value: "subscription", label: "Subscription" },
                  ]}
                  onChange={switchChatMode}
                />
              </div>

              {isSubscription && (
                <div className="models-subscription-panel">
                  <Notice tone="warning">
                    <strong>Privacy notice:</strong> While Subscription is enabled, your chats, saved
                    memories, and preferences are sent to{" "}
                    {activeTool?.display_name ??
                      SUBSCRIPTION_PROVIDER_ORDER.find((item) => item.id === selectedProvider)?.label ??
                      "your selected provider"}{" "}
                    to generate replies and update memories. Quick background memory checks still stay
                    on this computer. Switch back to <strong>Local AI</strong> anytime to keep
                    everything private on this computer.
                  </Notice>
                  {!subscriptionConnected ? (
                    <div className="settings-row models-note">
                      <div className="settings-setting-text">
                        <StatusPill tone="problem">Not connected</StatusPill>
                        <p className="field-hint settings-row-note">
                          The subscription service isn't running on this computer yet. Wait a moment or restart Kadan under Advanced.
                        </p>
                      </div>
                      <Button onClick={() => onOpenSection("advanced")}>
                        Open Advanced
                      </Button>
                    </div>
                  ) : (
                    <>
                      <div className="settings-row models-option">
                        <div className="settings-setting-text">
                          <strong>Subscription provider</strong>
                          <span className="field-hint">
                            Uses the same sign-in as Coding tools.
                          </span>
                        </div>
                        <div className="settings-row-actions">
                          <StatusPill tone={subscriptionPill(activeTool).tone}>
                            {subscriptionPill(activeTool).label}
                          </StatusPill>
                        </div>
                      </div>

                      <div className="models-provider-picker">
                        <Choice<SubscriptionProvider>
                          label="Subscription provider"
                          value={selectedProvider}
                          disabled={blocked}
                          options={SUBSCRIPTION_PROVIDER_ORDER.map(({ id, label }) => {
                            const info = subscriptionTools.find((item) => item.harness_id === id);
                            return { value: id, label: info?.display_name ?? label };
                          })}
                          onChange={selectSubscriptionProvider}
                        />
                      </div>

                      {activeTool && activeTool.ready ? (
                        <>
                          {activeModels.length > 0 && (
                            <div className="settings-row models-option">
                              <div className="settings-setting-text">
                                <label htmlFor="subscription-model-select">
                                  <strong>AI model</strong>
                                </label>
                                <span className="field-hint">
                                  {activeTool.account_label
                                    ? `Signed in as ${activeTool.account_label}.`
                                    : `Connected to ${activeTool.display_name}.`}
                                </span>
                              </div>
                              <select
                                id="subscription-model-select"
                                className="models-select"
                                value={selectedSubModel}
                                disabled={blocked}
                                onChange={(event) => selectSubscriptionModel(event.target.value)}
                              >
                                {activeModels.map((item) => (
                                  <option key={item.id} value={item.id}>
                                    {item.label}
                                  </option>
                                ))}
                              </select>
                            </div>
                          )}

                          {availableEfforts.length > 0 && (
                            <div className="settings-row models-option">
                              <div className="settings-setting-text">
                                <strong>Thinking level</strong>
                                <span className="field-hint">
                                  Higher levels spend more time reasoning before replying.
                                </span>
                              </div>
                              <Choice<string>
                                label="Thinking level"
                                value={selectedEffort || availableEfforts[0]}
                                disabled={blocked}
                                options={availableEfforts.map((level) => ({
                                  value: level,
                                  label: effortLabel(level),
                                }))}
                                onChange={selectSubscriptionEffort}
                              />
                            </div>
                          )}

                          {activeTool.supports_images === false && (
                            <p className="field-hint settings-row-note">
                              Picture attachments in chat aren't supported with {activeTool.display_name} yet.
                            </p>
                          )}
                        </>
                      ) : (
                        <div className="settings-row models-note">
                          <p className="field-hint settings-row-note">
                            {activeTool && !activeTool.installed
                              ? `${activeTool.display_name} is not installed on this computer. Install it and sign in under Coding tools, or switch back to Local AI.`
                              : `Sign in to ${activeTool?.display_name ?? "your coding tool"} in Coding tools to start chatting.`}
                          </p>
                          <Button variant="primary" onClick={() => onOpenSection("coding-tools")}>
                            Open Coding tools
                          </Button>
                        </div>
                      )}
                    </>
                  )}

                  <p className="field-hint settings-row-note">
                    Messages, replies and scheduled routines use your subscription. Automatic check-ins and pet moods stay local with Quick decisions below.
                  </p>
                </div>
              )}
            </div>
          )}

          <ul className="settings-list models-list">
            {abilities.map((ability, index) => {
              const row = displayRows[index];
              const isPrimaryDownload =
                ability.id === "inkling-2-mini" || ability.id === "qwen3.5-2b-q4-k-m";
              return (
                <li key={ability.id} className="settings-list-item">
                  {chatPending && index === 1 && (
                    <div className="models-optional-heading">
                      <span>Optional abilities</span>
                      {optionalCanDownload && (
                        <Button disabled={blocked} onClick={() => startDownload(displayRows.slice(1))}>
                          Download all optional
                        </Button>
                      )}
                    </div>
                  )}
                  {isSubscription && index === 1 && decisionAbility && (
                    <div className="models-optional-heading">
                      <span>Optional local abilities</span>
                    </div>
                  )}
                  <div className="settings-row">
                    <div className="settings-setting-text">
                      <strong>{ability.name}</strong>
                      <span className="field-hint">{ability.description}</span>
                      {ability.sizeBytes > 0 && (
                        <small className="models-name" title={ability.modelName || undefined}>
                          {ability.state === "needs_download" && ability.remainingBytes > 0 && ability.remainingBytes < ability.sizeBytes
                            ? `${formatBytes(ability.remainingBytes)} to download (shared files reused)`
                            : ability.state === "ready"
                              ? `Uses ${formatBytes(ability.sizeBytes)} of disk space`
                              : ability.state === "downloading"
                                ? `${formatBytes(Math.round((ability.sizeBytes * ability.progress) / 100))} of ${formatBytes(ability.sizeBytes)}`
                                : `${formatBytes(ability.sizeBytes)} download`}
                        </small>
                      )}
                    </div>
                    <div className="settings-row-actions">
                      {ability.state === "needs_download" ? (
                        <Button
                          variant={isPrimaryDownload ? "primary" : "secondary"}
                          disabled={blocked}
                          onClick={() => startDownload([row])}
                        >
                          Download
                        </Button>
                      ) : ability.state === "failed" ? (
                        // A stopped download keeps its status and the way forward in the row itself.
                        <>
                          <StatusPill tone="problem">Didn't finish</StatusPill>
                          <Button disabled={blocked} onClick={() => startDownload([row])}>Try again</Button>
                        </>
                      ) : ability.state === "downloading" ? (
                        <span className="models-percent">{ability.progress}%</span>
                      ) : (
                        <StatusPill tone={STATE_TONE[ability.state]}>{STATE_LABEL[ability.state]}</StatusPill>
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
                  {ability.state === "failed" && ability.error && (
                    <div className="models-failed-details">
                      <ProblemDetails detail={ability.error} />
                    </div>
                  )}
                  {ability.error && ability.state !== "failed" && (
                    <ProblemMessage
                      className={chatPending && index > 0 ? "is-minor" : undefined}
                      error={{ message: "The download didn't finish.", detail: ability.error }}
                      retrying={blocked}
                    />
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
                onChange={(quant) => switchInkling(quant)}
              />
            </div>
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
    </>
  );
}
