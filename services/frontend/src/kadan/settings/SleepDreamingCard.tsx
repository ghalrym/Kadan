import { useCallback, useEffect, useState } from "react";
import { BookOpen, ChevronRight, Moon, Sun } from "lucide-react";
import {
  dreamDomainLabel,
  formatClock24To12,
  getDreamingSettings,
  getDreamingStatus,
  resetDreamingHabits,
  rollbackDreamingDomain,
  sleepPresenceLabel,
  summarizeDeepDreamingProgress,
  updateDreamingSettings,
  validateSleepSchedule,
  wakeAgentEarly,
  type AdapterResetScope,
  type DreamDomain,
  type DreamingSettings,
  type DreamingStatus,
} from "../dreaming";
import ProblemMessage from "../ProblemMessage";
import { retryable } from "../problem";
import { Button, Loading, Notice, StatusPill } from "../ui";

interface Props {
  agentKey: string;
  agentName: string;
  disabled?: boolean;
  supportsDeepDreaming?: boolean;
  onOpenJournal?: () => void;
}

type PendingRecoveryAction =
  | { kind: "rollback"; domain: DreamDomain; label: string }
  | { kind: "reset"; scope: AdapterResetScope; label: string };

const RECOVERY_DOMAINS: { domain: DreamDomain; title: string; hint: string }[] = [
  {
    domain: "cognitive",
    title: "Thinking & learning",
    hint: "Stays untouched when you forget personal memories.",
  },
  {
    domain: "chat",
    title: "Chat habits & learned topics",
    hint: "Tone, style, and everyday topics learned overnight.",
  },
  {
    domain: "harness",
    title: "Coding habits & technical topics",
    hint: "Coding style and technical topics learned overnight.",
  },
];

/** Settings › Your agent › Sleep & Dreaming: plain-language overnight sleep schedule, Deep Dreaming, and tucked-away Recovery. */
export default function SleepDreamingCard({
  agentKey,
  agentName,
  disabled = false,
  supportsDeepDreaming = true,
  onOpenJournal,
}: Props) {
  const [settings, setSettings] = useState<DreamingSettings | null>(null);
  const [status, setStatus] = useState<DreamingStatus | null>(null);
  const [enabled, setEnabled] = useState(false);
  const [sleepTime, setSleepTime] = useState("23:00");
  const [wakeTime, setWakeTime] = useState("07:00");
  const [webCuriosity, setWebCuriosity] = useState(true);
  const [deepDreaming, setDeepDreaming] = useState(false);
  const [onlyWhenIdleAndPluggedIn, setOnlyWhenIdleAndPluggedIn] = useState(false);
  const [loading, setLoading] = useState(true);
  const [saving, setSaving] = useState(false);
  const [waking, setWaking] = useState(false);
  const [recoveryOpen, setRecoveryOpen] = useState(false);
  const [pendingRecovery, setPendingRecovery] = useState<PendingRecoveryAction | null>(null);
  const [recoveryBusy, setRecoveryBusy] = useState(false);
  const [savedNotice, setSavedNotice] = useState("");
  const [error, setError] = useState<unknown>("");

  const load = useCallback(async () => {
    setLoading(true);
    setError("");
    try {
      const [loadedSettings, loadedStatus] = await Promise.all([
        getDreamingSettings(agentKey),
        getDreamingStatus(agentKey).catch(() => null),
      ]);
      setSettings(loadedSettings);
      setStatus(loadedStatus);
      setEnabled(loadedSettings.enabled);
      setSleepTime(loadedSettings.sleep_time);
      setWakeTime(loadedSettings.wake_time);
      setWebCuriosity(loadedSettings.web_curiosity_enabled);
      setDeepDreaming(Boolean(loadedSettings.deep_dreaming_enabled));
      setOnlyWhenIdleAndPluggedIn(Boolean(loadedSettings.only_when_idle_and_plugged_in));
    } catch (failure) {
      setError(retryable(failure, () => void load()));
    } finally {
      setLoading(false);
    }
  }, [agentKey]);

  useEffect(() => {
    void load();
  }, [load]);

  const scheduleError = enabled ? validateSleepSchedule(sleepTime, wakeTime) : null;
  const dirty = Boolean(
    settings && (
      enabled !== settings.enabled ||
      sleepTime !== settings.sleep_time ||
      wakeTime !== settings.wake_time ||
      webCuriosity !== settings.web_curiosity_enabled ||
      deepDreaming !== Boolean(settings.deep_dreaming_enabled) ||
      onlyWhenIdleAndPluggedIn !== Boolean(settings.only_when_idle_and_plugged_in)
    ),
  );

  async function save(event?: React.FormEvent) {
    event?.preventDefault();
    if (!settings || saving || disabled) return;
    if (scheduleError) {
      setError(scheduleError);
      return;
    }
    setSaving(true);
    setError("");
    setSavedNotice("");
    try {
      const updated = await updateDreamingSettings(agentKey, {
        enabled,
        sleep_time: sleepTime,
        wake_time: wakeTime,
        web_curiosity_enabled: webCuriosity,
        deep_dreaming_enabled: deepDreaming,
        only_when_idle_and_plugged_in: onlyWhenIdleAndPluggedIn,
        expected_version: settings.version,
      });
      setSettings(updated);
      setEnabled(updated.enabled);
      setSleepTime(updated.sleep_time);
      setWakeTime(updated.wake_time);
      setWebCuriosity(updated.web_curiosity_enabled);
      setDeepDreaming(Boolean(updated.deep_dreaming_enabled));
      setOnlyWhenIdleAndPluggedIn(Boolean(updated.only_when_idle_and_plugged_in));
      setSavedNotice(
        updated.enabled
          ? `${agentName} will sleep from ${formatClock24To12(updated.sleep_time)} to ${formatClock24To12(updated.wake_time)}.`
          : `Sleep & Dreaming is turned off for ${agentName}.`,
      );
      const nextStatus = await getDreamingStatus(agentKey).catch(() => null);
      if (nextStatus) setStatus(nextStatus);
    } catch (failure) {
      setError(retryable(failure, () => void load()));
    } finally {
      setSaving(false);
    }
  }

  async function handleWakeEarly() {
    if (waking || disabled) return;
    setWaking(true);
    setError("");
    try {
      const result = await wakeAgentEarly(agentKey);
      setStatus(result.status);
      setSavedNotice(`${agentName} is waking up now.`);
    } catch (failure) {
      setError(retryable(failure, () => void handleWakeEarly()));
    } finally {
      setWaking(false);
    }
  }

  async function runPendingRecovery() {
    if (!pendingRecovery || recoveryBusy || disabled) return;
    setRecoveryBusy(true);
    setError("");
    setSavedNotice("");
    try {
      if (pendingRecovery.kind === "rollback") {
        const result = await rollbackDreamingDomain(agentKey, pendingRecovery.domain);
        setSavedNotice(result.message || `Undid the last update for ${pendingRecovery.label}.`);
      } else {
        const result = await resetDreamingHabits(agentKey, pendingRecovery.scope);
        setSavedNotice(
          result.message ||
            `Reset learned habits for ${pendingRecovery.label}. Your saved memories and chats were kept.`,
        );
      }
      setPendingRecovery(null);
      const nextStatus = await getDreamingStatus(agentKey).catch(() => null);
      if (nextStatus) setStatus(nextStatus);
    } catch (failure) {
      setError(retryable(failure, () => void runPendingRecovery()));
    } finally {
      setRecoveryBusy(false);
    }
  }

  const sleepPresence = sleepPresenceLabel(
    status?.phase,
    status?.next_wake_local,
    status?.active_stage,
  );
  const timezoneLabel = settings?.effective_timezone || status?.timezone || "";
  const suitability = status?.suitability ?? null;
  const showLightRecommendation = Boolean(
    suitability && (!suitability.supported || suitability.recommend_light_dreaming),
  );
  const deepProgressNote = enabled && deepDreaming ? summarizeDeepDreamingProgress(status) : null;
  const domainStatusMap = new Map(
    (status?.domains ?? []).map((item) => [item.domain, item]),
  );

  return (
    <section className="page-card settings-card sleep-settings-card" aria-labelledby="sleep-dreaming-heading">
      <header className="sleep-settings-header">
        <div>
          <h2 id="sleep-dreaming-heading">Sleep &amp; Dreaming</h2>
          <p>
            Give {agentName} a quiet overnight schedule to tidy memories, review the day, and catch up on public reading.
          </p>
        </div>
        {sleepPresence && (
          <StatusPill tone={status?.phase === "sleeping" ? "busy" : "muted"}>
            {sleepPresence}
          </StatusPill>
        )}
      </header>

      {loading && !settings ? (
        <Loading>Loading sleep schedule…</Loading>
      ) : (
        <form className="sleep-settings-form" onSubmit={(event) => void save(event)}>
          <div className="sleep-switch-group">
            <label className="switch-row">
              <span className="settings-setting-text">
                <strong>Let your agent sleep and dream</strong>
                <span className="field-hint">
                  Messages sent while {agentName} is asleep wait until morning. Scheduled routines still run.
                </span>
              </span>
              <input
                type="checkbox"
                role="switch"
                aria-checked={enabled}
                checked={enabled}
                disabled={disabled || saving}
                onChange={(event) => {
                  setEnabled(event.target.checked);
                  setSavedNotice("");
                  setError("");
                }}
              />
            </label>

            {enabled && (
              <label className="switch-row">
                <span className="settings-setting-text">
                  <strong>Overnight web reading</strong>
                  <span className="field-hint">
                    Let {agentName} look up public topics overnight while keeping your private chats and notes off the web.
                  </span>
                </span>
                <input
                  type="checkbox"
                  role="switch"
                  aria-checked={webCuriosity}
                  checked={webCuriosity}
                  disabled={disabled || saving}
                  onChange={(event) => {
                    setWebCuriosity(event.target.checked);
                    setSavedNotice("");
                  }}
                />
              </label>
            )}

            {enabled && supportsDeepDreaming && (
              <label className="switch-row">
                <span className="settings-setting-text">
                  <strong>Deep Dreaming — adapt overnight to how you chat and work</strong>
                  <span className="field-hint">
                    Uses your graphics card overnight so {agentName} gradually adapts to how you chat and work. You can turn this off anytime without losing your saved memories.
                  </span>
                </span>
                <input
                  type="checkbox"
                  role="switch"
                  aria-checked={deepDreaming}
                  checked={deepDreaming}
                  disabled={disabled || saving}
                  onChange={(event) => {
                    setDeepDreaming(event.target.checked);
                    setSavedNotice("");
                  }}
                />
              </label>
            )}

            {enabled && supportsDeepDreaming && deepDreaming && (
              <label className="switch-row">
                <span className="settings-setting-text">
                  <strong>Only run while computer is idle and plugged in</strong>
                  <span className="field-hint">
                    Pauses deeper overnight learning when this computer is running on battery or in active use.
                  </span>
                </span>
                <input
                  type="checkbox"
                  role="switch"
                  aria-checked={onlyWhenIdleAndPluggedIn}
                  checked={onlyWhenIdleAndPluggedIn}
                  disabled={disabled || saving}
                  onChange={(event) => {
                    setOnlyWhenIdleAndPluggedIn(event.target.checked);
                    setSavedNotice("");
                  }}
                />
              </label>
            )}
          </div>

          {enabled && supportsDeepDreaming && showLightRecommendation && (
            <Notice tone="info">
              {suitability?.summary?.trim() ||
                "Light Dreaming is recommended on this computer's graphics card. Your memories and morning summaries work great with Light Dreaming."}
            </Notice>
          )}

          {supportsDeepDreaming && deepProgressNote && (
            <p className="field-hint sleep-deep-status">{deepProgressNote}</p>
          )}

          {enabled && (
            <div className="sleep-schedule-panel">
              <div className="sleep-schedule-row">
                <label className="sleep-time-field">
                  <span className="sleep-time-label">
                    <Moon size={14} aria-hidden="true" />
                    Bedtime
                  </span>
                  <input
                    type="time"
                    value={sleepTime}
                    disabled={disabled || saving}
                    onChange={(event) => {
                      setSleepTime(event.target.value);
                      setSavedNotice("");
                      setError("");
                    }}
                  />
                </label>
                <label className="sleep-time-field">
                  <span className="sleep-time-label">
                    <Sun size={14} aria-hidden="true" />
                    Wake time
                  </span>
                  <input
                    type="time"
                    value={wakeTime}
                    disabled={disabled || saving}
                    onChange={(event) => {
                      setWakeTime(event.target.value);
                      setSavedNotice("");
                      setError("");
                    }}
                  />
                </label>
              </div>
              <p className="field-hint sleep-tz-hint">
                {timezoneLabel
                  ? `Uses this computer's local time (${timezoneLabel}).`
                  : "Uses this computer's local time."}
              </p>
              {scheduleError && <p className="sleep-validation-error" role="alert">{scheduleError}</p>}
            </div>
          )}

          {savedNotice && <Notice tone="success">{savedNotice}</Notice>}
          <ProblemMessage error={error} retrying={saving || loading || recoveryBusy} onDismiss={() => setError("")} />

          <div className="sleep-settings-actions">
            {/* Nothing to save while sleep stays off; turning it off is a change that shows the button. */}
            {(enabled || dirty) && (
              <Button
                variant="primary"
                type="submit"
                busy={saving}
                busyLabel="Saving…"
                disabled={disabled || !dirty || Boolean(scheduleError)}
              >
                Save schedule
              </Button>
            )}
            {status?.phase === "sleeping" && (
              <Button
                type="button"
                busy={waking}
                busyLabel="Waking up…"
                disabled={disabled}
                onClick={() => void handleWakeEarly()}
              >
                Wake up early
              </Button>
            )}
            {onOpenJournal && (
              <Button type="button" onClick={onOpenJournal}>
                <BookOpen size={14} aria-hidden="true" />
                Dream journal
              </Button>
            )}
          </div>

          {supportsDeepDreaming && (
            <div className="sleep-recovery">
            <div className="sleep-recovery-row">
            <button
              type="button"
              className="sleep-recovery-toggle"
              aria-expanded={recoveryOpen}
              onClick={() => {
                setRecoveryOpen((open) => !open);
                setPendingRecovery(null);
              }}
            >
              <ChevronRight
                size={14}
                className={`dream-journal-chevron ${recoveryOpen ? "is-open" : ""}`}
                aria-hidden="true"
              />
              <span>Recovery</span>
            </button>
            {!recoveryOpen && <span className="sleep-recovery-hint">Undo last night's changes to its memory and habits</span>}
            </div>

            {recoveryOpen && (
              <div className="sleep-recovery-panel">
                <p className="field-hint sleep-recovery-intro">
                  If something feels off after an overnight update, undo the last update or reset learned habits for one area. Your saved memories and chats are always kept.
                </p>

                <div className="sleep-recovery-list">
                  {RECOVERY_DOMAINS.map((item) => {
                    const domStatus = domainStatusMap.get(item.domain);
                    const hasActive = Boolean(domStatus?.has_active_adapter);
                    return (
                      <div key={item.domain} className="sleep-recovery-row">
                        <div className="sleep-recovery-meta">
                          <strong>{item.title}</strong>
                          <span className="field-hint">{item.hint}</span>
                        </div>
                        <div className="sleep-recovery-actions">
                          <Button
                            type="button"
                            disabled={disabled || recoveryBusy || (domStatus !== undefined && !hasActive)}
                            onClick={() =>
                              setPendingRecovery({
                                kind: "rollback",
                                domain: item.domain,
                                label: dreamDomainLabel(item.domain),
                              })
                            }
                          >
                            Undo last update
                          </Button>
                          <Button
                            type="button"
                            disabled={disabled || recoveryBusy}
                            onClick={() =>
                              setPendingRecovery({
                                kind: "reset",
                                scope: item.domain,
                                label: dreamDomainLabel(item.domain),
                              })
                            }
                          >
                            Reset learned habits
                          </Button>
                        </div>
                      </div>
                    );
                  })}

                  <div className="sleep-recovery-row sleep-recovery-row-all">
                    <div className="sleep-recovery-meta">
                      <strong>Reset all</strong>
                      <span className="field-hint">
                        Clear all overnight adaptations back to the clean baseline while keeping your saved memories.
                      </span>
                    </div>
                    <div className="sleep-recovery-actions">
                      <Button
                        type="button"
                        disabled={disabled || recoveryBusy}
                        onClick={() =>
                          setPendingRecovery({
                            kind: "reset",
                            scope: "all",
                            label: "all learned areas",
                          })
                        }
                      >
                        Reset all learned habits
                      </Button>
                    </div>
                  </div>
                </div>

                {pendingRecovery && (
                  <div className="sleep-recovery-confirm" role="region" aria-label="Confirm recovery action">
                    <p>
                      {pendingRecovery.kind === "rollback"
                        ? `Undo the last overnight update for ${pendingRecovery.label}? Your saved memories and chats stay untouched.`
                        : `Reset learned habits for ${pendingRecovery.label}? This clears overnight adaptations while keeping your saved memories and chats.`}
                    </p>
                    <div className="sleep-recovery-actions">
                      <Button
                        variant="primary"
                        type="button"
                        busy={recoveryBusy}
                        busyLabel="Applying…"
                        disabled={disabled}
                        onClick={() => void runPendingRecovery()}
                      >
                        Confirm
                      </Button>
                      <Button
                        type="button"
                        disabled={recoveryBusy}
                        onClick={() => setPendingRecovery(null)}
                      >
                        Cancel
                      </Button>
                    </div>
                  </div>
                )}
              </div>
            )}
            </div>
          )}
        </form>
      )}
    </section>
  );
}
