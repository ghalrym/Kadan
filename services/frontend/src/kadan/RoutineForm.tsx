import { useState } from "react";
import { CalendarClock } from "lucide-react";
import ProblemMessage from "./ProblemMessage";
import { Button } from "./ui";
import {
  ROUTINE_WHEN_OPTIONS,
  WEEKDAY_CHIPS,
  buildSchedulePayload,
  defaultScheduleFormState,
  formatPlainScheduleSummary,
  routineWhen,
  withRoutineWhen,
  type IntervalUnit,
  type RoutineSchedule,
  type RoutineScheduleFormState,
  type RoutineWhen,
  type TimerUnit,
} from "./routines";

export interface RoutineFormSubmitPayload {
  title: string | null;
  instructions: string;
  schedule: RoutineSchedule;
  only_when_idle: boolean;
}

interface Props {
  initialTitle?: string;
  initialInstructions?: string;
  initialSchedule?: RoutineScheduleFormState;
  initialOnlyWhenIdle?: boolean;
  hostTimezone?: string | null;
  submitLabel: string;
  busy?: boolean;
  /** A problem from saving, shown with `ProblemMessage`. */
  externalError?: unknown;
  onCancel?: () => void;
  onSubmit: (payload: RoutineFormSubmitPayload) => Promise<void> | void;
}

type NumericField = "timerAmount" | "intervalAmount" | "dayOfMonth" | "jitterMinutes";

function parseStrictPositiveInt(raw: string): number {
  const trimmed = raw.trim();
  if (!/^\d+$/.test(trimmed)) return Number.NaN;
  return Number.parseInt(trimmed, 10);
}

export default function RoutineForm({
  initialTitle = "",
  initialInstructions = "",
  initialSchedule,
  initialOnlyWhenIdle = false,
  hostTimezone,
  submitLabel,
  busy = false,
  externalError = "",
  onCancel,
  onSubmit,
}: Props) {
  const [title, setTitle] = useState(initialTitle);
  const [instructions, setInstructions] = useState(initialInstructions);
  const [schedule, setSchedule] = useState<RoutineScheduleFormState>(
    () => initialSchedule ?? defaultScheduleFormState(),
  );
  const [numericInputs, setNumericInputs] = useState<Record<NumericField, string>>(() => {
    const start = initialSchedule ?? defaultScheduleFormState();
    return {
      timerAmount: String(start.timerAmount),
      intervalAmount: String(start.intervalAmount),
      dayOfMonth: String(start.dayOfMonth),
      jitterMinutes: String(start.jitterMinutes),
    };
  });
  const [onlyWhenIdle, setOnlyWhenIdle] = useState(initialOnlyWhenIdle);
  const [validationError, setValidationError] = useState("");

  const when = routineWhen(schedule);
  const isOnce = schedule.mode !== "recurring";
  const needsTime = when !== "interval" && when !== "once_timer";
  const built = buildSchedulePayload(schedule, hostTimezone);
  const schedulePreview = built.schedule ? formatPlainScheduleSummary(built.schedule) : null;
  // Open More options when editing a routine that already uses one of them.
  const moreOpen = initialOnlyWhenIdle || Boolean(initialSchedule?.fuzzy);

  function patchSchedule(patch: Partial<RoutineScheduleFormState>) {
    setSchedule((prev) => ({ ...prev, ...patch }));
    if (validationError) setValidationError("");
  }

  function chooseWhen(next: RoutineWhen) {
    setSchedule((prev) => withRoutineWhen(prev, next));
    if (validationError) setValidationError("");
  }

  function handleNumericChange(field: NumericField, raw: string) {
    setNumericInputs((prev) => ({ ...prev, [field]: raw }));
    patchSchedule({ [field]: parseStrictPositiveInt(raw) });
  }

  function toggleWeekday(day: number) {
    setSchedule((prev) => {
      const exists = prev.weekdays.includes(day);
      const next = exists
        ? prev.weekdays.filter((d) => d !== day)
        : [...prev.weekdays, day].sort((a, b) => a - b);
      return { ...prev, weekdays: next };
    });
    if (validationError) setValidationError("");
  }

  async function handleSubmit(event: React.FormEvent) {
    event.preventDefault();
    if (busy) return;
    if (!instructions.trim()) {
      setValidationError("Enter instructions.");
      return;
    }
    const result = buildSchedulePayload(schedule, hostTimezone);
    if (!result.schedule) {
      setValidationError(result.error ?? "Check when it should run.");
      return;
    }
    setValidationError("");
    const trimmedTitle = title.trim();
    await onSubmit({
      title: trimmedTitle ? trimmedTitle : null,
      instructions: instructions.trim(),
      schedule: result.schedule,
      only_when_idle: onlyWhenIdle,
    });
  }

  const shownError = validationError || externalError;

  return (
    <form className="routine-form" onSubmit={(event) => void handleSubmit(event)}>
      <ProblemMessage error={shownError} />

      <div className="routine-field">
        <label htmlFor="routine-instructions">Instructions</label>
        <textarea
          id="routine-instructions"
          rows={4}
          value={instructions}
          disabled={busy}
          placeholder="For example: Check my notes each morning and tell me about anything urgent."
          onChange={(event) => {
            setInstructions(event.target.value);
            if (validationError) setValidationError("");
          }}
        />
      </div>

      <fieldset className="routine-schedule-box" disabled={busy}>
        <div className="routine-field">
          <label htmlFor="routine-when">When</label>
          <select
            id="routine-when"
            value={when}
            onChange={(event) => chooseWhen(event.target.value as RoutineWhen)}
          >
            {ROUTINE_WHEN_OPTIONS.map((option) => (
              <option key={option.value} value={option.value}>
                {option.label}
              </option>
            ))}
          </select>
        </div>

        <div className="routine-inline-row">
          {when === "once_exact" && (
            <label className="routine-inline-field">
              <span>Date</span>
              <input
                type="date"
                value={schedule.date}
                onChange={(event) => patchSchedule({ date: event.target.value })}
              />
            </label>
          )}
          {when === "monthly" && (
            <label className="routine-inline-field">
              <span>Day of the month</span>
              <input
                type="number"
                min={1}
                max={31}
                step={1}
                value={numericInputs.dayOfMonth}
                onChange={(event) => handleNumericChange("dayOfMonth", event.target.value)}
              />
            </label>
          )}
          {needsTime && (
            <label className="routine-inline-field">
              <span>Time</span>
              <input
                type="time"
                value={schedule.time}
                onChange={(event) => patchSchedule({ time: event.target.value })}
              />
            </label>
          )}
          {when === "interval" && (
            <label className="routine-inline-field">
              <span>Every</span>
              <div className="routine-amount-pair">
                <input
                  type="number"
                  aria-label="Time between runs"
                  min={1}
                  max={schedule.intervalUnit === "hours" ? 720 : 43200}
                  step={1}
                  value={numericInputs.intervalAmount}
                  onChange={(event) => handleNumericChange("intervalAmount", event.target.value)}
                />
                <select
                  aria-label="Hours or minutes"
                  value={schedule.intervalUnit}
                  onChange={(event) =>
                    patchSchedule({ intervalUnit: event.target.value as IntervalUnit })
                  }
                >
                  <option value="hours">hours</option>
                  <option value="minutes">minutes</option>
                </select>
              </div>
            </label>
          )}
          {when === "once_timer" && (
            <label className="routine-inline-field">
              <span>In</span>
              <div className="routine-amount-pair">
                <input
                  type="number"
                  aria-label="How long to wait"
                  min={1}
                  max={schedule.timerUnit === "hours" ? 8760 : 525600}
                  step={1}
                  value={numericInputs.timerAmount}
                  onChange={(event) => handleNumericChange("timerAmount", event.target.value)}
                />
                <select
                  aria-label="Minutes or hours"
                  value={schedule.timerUnit}
                  onChange={(event) => patchSchedule({ timerUnit: event.target.value as TimerUnit })}
                >
                  <option value="minutes">minutes</option>
                  <option value="hours">hours</option>
                </select>
              </div>
            </label>
          )}
        </div>

        {when === "monthly" && schedule.dayOfMonth > 28 && (
          <p className="routine-hint">In shorter months, it runs on the last day.</p>
        )}

        {when === "weekly" && (
          <div className="choice" role="group" aria-label="Days of the week">
            {WEEKDAY_CHIPS.map((chip) => {
              const selected = schedule.weekdays.includes(chip.day);
              return (
                <button
                  key={chip.day}
                  type="button"
                  className={selected ? "selected" : ""}
                  aria-pressed={selected}
                  aria-label={chip.label}
                  onClick={() => toggleWeekday(chip.day)}
                >
                  {chip.short}
                </button>
              );
            })}
          </div>
        )}
      </fieldset>

      {schedulePreview && (
        <div className="routine-preview" role="status">
          <CalendarClock size={15} aria-hidden="true" />
          <span>{schedulePreview}</span>
        </div>
      )}

      <details className="routine-more" open={moreOpen}>
        <summary>More options</summary>
        <div className="routine-more-body">
          <div className="routine-field">
            <label htmlFor="routine-title">Name</label>
            <input
              id="routine-title"
              type="text"
              maxLength={500}
              value={title}
              disabled={busy}
              placeholder="Leave blank to name it automatically"
              onChange={(event) => setTitle(event.target.value)}
            />
          </div>

          {!isOnce && (
            <div className="routine-vary">
              <label className="routine-checkbox">
                <input
                  type="checkbox"
                  checked={schedule.fuzzy}
                  disabled={busy}
                  onChange={(event) => patchSchedule({ fuzzy: event.target.checked })}
                />
                <span>Vary the time a little</span>
              </label>
              {schedule.fuzzy && (
                <label className="routine-vary-amount">
                  <span>By up to</span>
                  <input
                    type="number"
                    aria-label="Minutes to vary by"
                    min={1}
                    max={180}
                    step={1}
                    disabled={busy}
                    value={numericInputs.jitterMinutes}
                    onChange={(event) => handleNumericChange("jitterMinutes", event.target.value)}
                  />
                  <span>minutes</span>
                </label>
              )}
            </div>
          )}

          <label className="routine-checkbox routine-idle-check">
            <input
              type="checkbox"
              checked={onlyWhenIdle}
              disabled={busy}
              onChange={(event) => setOnlyWhenIdle(event.target.checked)}
            />
            <span>
              <strong>Wait until I'm not chatting</strong>
              <small>
                If you're chatting or a task is running, a one-time routine waits. A repeating
                routine skips that run.
              </small>
            </span>
          </label>
        </div>
      </details>

      <div className="routine-form-actions">
        {!instructions.trim() && <span className="form-reason">Add instructions to save</span>}
        {onCancel && (
          <Button disabled={busy} onClick={onCancel}>
            Cancel
          </Button>
        )}
        <Button variant="primary" type="submit" busy={busy} disabled={!instructions.trim()}>
          {submitLabel}
        </Button>
      </div>
    </form>
  );
}
