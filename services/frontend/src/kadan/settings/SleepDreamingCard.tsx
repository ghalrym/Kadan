import { useCallback, useEffect, useState } from "react";
import { BookOpen, Moon, Sun } from "lucide-react";
import {
  formatClock24To12,
  getDreamingSettings,
  getDreamingStatus,
  sleepPresenceLabel,
  updateDreamingSettings,
  validateSleepSchedule,
  wakeAgentEarly,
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
  onOpenJournal?: () => void;
}

/** Settings › Your agent › Sleep & Dreaming: plain-language overnight sleep schedule and web reading toggle. */
export default function SleepDreamingCard({ agentKey, agentName, disabled = false, onOpenJournal }: Props) {
  const [settings, setSettings] = useState<DreamingSettings | null>(null);
  const [status, setStatus] = useState<DreamingStatus | null>(null);
  const [enabled, setEnabled] = useState(false);
  const [sleepTime, setSleepTime] = useState("23:00");
  const [wakeTime, setWakeTime] = useState("07:00");
  const [webCuriosity, setWebCuriosity] = useState(true);
  const [loading, setLoading] = useState(true);
  const [saving, setSaving] = useState(false);
  const [waking, setWaking] = useState(false);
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
      webCuriosity !== settings.web_curiosity_enabled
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
        expected_version: settings.version,
      });
      setSettings(updated);
      setEnabled(updated.enabled);
      setSleepTime(updated.sleep_time);
      setWakeTime(updated.wake_time);
      setWebCuriosity(updated.web_curiosity_enabled);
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

  const sleepPresence = sleepPresenceLabel(
    status?.phase,
    status?.next_wake_local,
    status?.active_stage,
  );
  const timezoneLabel = settings?.effective_timezone || status?.timezone || "";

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
          </div>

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
          <ProblemMessage error={error} retrying={saving || loading} onDismiss={() => setError("")} />

          <div className="sleep-settings-actions">
            <Button
              variant="primary"
              type="submit"
              busy={saving}
              busyLabel="Saving…"
              disabled={disabled || !dirty || Boolean(scheduleError)}
            >
              Save schedule
            </Button>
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
        </form>
      )}
    </section>
  );
}
