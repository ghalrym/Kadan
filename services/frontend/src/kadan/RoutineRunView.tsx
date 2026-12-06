import { useEffect, useRef, useState } from "react";
import {
  AlertCircle,
  CalendarClock,
  Check,
  ChevronRight,
  HeartPulse,
  MessageSquare,
  Square,
} from "lucide-react";
import Markdown from "./Markdown";
import { cantFind, describeProblem, isRetryable, retryable } from "./problem";
import ProblemMessage from "./ProblemMessage";
import { Button, EmptyState, Loading, StatusPill } from "./ui";
import { runStatusTone } from "./work";
import {
  acknowledgeRoutineRun,
  formatRunTimestamp,
  getRoutineRun,
  isRoutineRunActive,
  routineEventKindLabel,
  routineRunNotes,
  routineRunStatusLabel,
  routineRunSteps,
  routineSourceLabel,
  showStepsLabel,
  stopRoutineRun,
  type RoutineRunDetail,
  type RoutineRunStep,
  type RoutineRunSummary,
} from "./routines";

interface Props {
  agentKey: string;
  runId: string;
  hostTimezone?: string | null;
  onOpenRoutine: (routineId: string) => void;
  onOpenChat: () => void;
  /** Leaves a run that can't be opened for the routine list. */
  onBackToRoutines?: () => void;
  onChanged: () => void;
  onAcknowledged?: (run: RoutineRunSummary, unreadFailedCount: number) => void;
}

const LIVE_POLL_MS = 1500;
const MAX_ERROR_BACKOFF_MS = 10000;

function StepRow({ step, hostTimezone }: { step: RoutineRunStep; hostTimezone?: string | null }) {
  return (
    <li className={`routine-step ${step.failed ? "is-error" : ""}`}>
      <div className="routine-step-line">
        {step.failed ? (
          <AlertCircle size={13} aria-hidden="true" />
        ) : (
          <Check size={13} aria-hidden="true" />
        )}
        <span className="routine-step-label">
          {step.label}
          {step.failed ? " · Failed" : ""}
        </span>
        <time className="routine-step-time" dateTime={step.at}>
          {formatRunTimestamp(step.at, hostTimezone)}
        </time>
      </div>
      {step.detail && (
        <details className="problem-details">
          <summary>Details</summary>
          <pre className="work-code-block">{step.detail}</pre>
        </details>
      )}
    </li>
  );
}

function WorkingRow({ children }: { children: string }) {
  return (
    <div className="work-working-row" role="status">
      <span className="work-working-dots" aria-hidden="true">
        <i />
        <i />
        <i />
      </span>
      {children}
    </div>
  );
}

export default function RoutineRunView({
  agentKey,
  runId,
  hostTimezone,
  onOpenRoutine,
  onOpenChat,
  onBackToRoutines,
  onChanged,
  onAcknowledged,
}: Props) {
  const [detail, setDetail] = useState<RoutineRunDetail | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<unknown>("");
  const [stopping, setStopping] = useState(false);
  const [reloadCount, setReloadCount] = useState(0);
  const [showSteps, setShowSteps] = useState(false);
  const acknowledgedRef = useRef<string | null>(null);
  const callbacksRef = useRef({ onChanged, onAcknowledged });
  useEffect(() => {
    callbacksRef.current = { onChanged, onAcknowledged };
  }, [onChanged, onAcknowledged]);

  useEffect(() => {
    let cancelled = false;
    let timer: ReturnType<typeof setTimeout> | null = null;
    let wasActive = false;
    let consecutiveErrors = 0;

    async function poll() {
      try {
        const next = await getRoutineRun(agentKey, runId);
        if (cancelled) return;
        consecutiveErrors = 0;
        setDetail(next);
        setError("");
        setLoading(false);

        const activeNow = isRoutineRunActive(next.status);
        if (wasActive && !activeNow) {
          callbacksRef.current.onChanged();
        }
        wasActive = activeNow;

        if (
          next.status === "failed" &&
          !next.error_seen_at &&
          acknowledgedRef.current !== next.id
        ) {
          acknowledgedRef.current = next.id;
          void acknowledgeRoutineRun(agentKey, next.id)
            .then((ack) => {
              if (cancelled) return;
              setDetail((prev) =>
                prev && prev.id === ack.run.id
                  ? { ...prev, error_seen_at: ack.run.error_seen_at }
                  : prev,
              );
              callbacksRef.current.onAcknowledged?.(ack.run, ack.unread_failed_count);
            })
            .catch(() => {
              if (acknowledgedRef.current === next.id) {
                acknowledgedRef.current = null;
              }
            });
        }

        if (activeNow && !cancelled) {
          timer = setTimeout(() => void poll(), LIVE_POLL_MS);
        }
      } catch (err) {
        if (!cancelled) {
          const problem = describeProblem(err, { item: "run" });
          setError(wasActive ? { message: "Live updates paused. Trying again…", detail: problem.detail ?? problem.message } : err);
          setLoading(false);
          if (wasActive) {
            consecutiveErrors += 1;
            const delay = Math.min(
              LIVE_POLL_MS * 2 ** Math.min(consecutiveErrors, 3),
              MAX_ERROR_BACKOFF_MS,
            );
            timer = setTimeout(() => void poll(), delay);
          }
        }
      }
    }

    void poll();
    return () => {
      cancelled = true;
      if (timer) clearTimeout(timer);
    };
  }, [agentKey, runId, reloadCount]);

  async function handleStop() {
    if (!detail || stopping) return;
    setStopping(true);
    try {
      const updated = await stopRoutineRun(agentKey, detail.id);
      setDetail((prev) =>
        prev
          ? {
              ...prev,
              status: updated.status,
              finished_at: updated.finished_at,
              updated_at: updated.updated_at,
            }
          : prev,
      );
      onChanged();
    } catch (err) {
      setError(retryable(err, () => void handleStop()));
    } finally {
      setStopping(false);
    }
  }

  if (loading) {
    return (
      <Loading fill>Loading run…</Loading>
    );
  }

  if (!detail) {
    return (
      <div className="center-stage">
        <h2>Can't open this routine run</h2>
        <ProblemMessage error={error || cantFind("run")} about={{ item: "run" }}
          onRetry={() => {
            setLoading(true);
            setReloadCount((n) => n + 1);
          }} />
        {onBackToRoutines && (
          <Button variant="primary" onClick={onBackToRoutines}>
            Back to routines
          </Button>
        )}
      </div>
    );
  }

  const active = isRoutineRunActive(detail.status);
  const statusLabel = routineRunStatusLabel(detail.status);
  const sourceLabel = routineSourceLabel(detail.source);
  const notes = routineRunNotes(detail.transcript);
  const steps = routineRunSteps(detail.transcript);
  const workingLabel = detail.status === "queued" ? "Waiting to start…" : "Working…";
  const failureDetail = [detail.error, detail.error_details].filter(Boolean).join("\n\n");

  return (
    <div className="routine-view">
      <header className="screen-head work-thread-header routine-header">
        <div className="work-thread-heading">
          <h2 title={detail.routine_title_snapshot}>{detail.routine_title_snapshot}</h2>
          {detail.status !== "completed" && (
            <StatusPill tone={runStatusTone(detail.status)}>{statusLabel}</StatusPill>
          )}
          {detail.source === "routine" && detail.routine_exists && detail.routine_id ? (
            <button
              type="button"
              className="routine-source-link"
              onClick={() => onOpenRoutine(detail.routine_id!)}
            >
              Open routine
              <ChevronRight size={13} aria-hidden="true" />
            </button>
          ) : (
            <span className="routine-source-tag">
              {detail.source === "heartbeat" ? (
                <HeartPulse size={13} aria-hidden="true" />
              ) : (
                <CalendarClock size={13} aria-hidden="true" />
              )}
              {detail.source === "routine" ? "Routine deleted" : sourceLabel}
            </span>
          )}
        </div>

        <div className="work-thread-controls">
          {detail.posted_to_primary_chat && (
            <Button onClick={onOpenChat}>
              <MessageSquare size={14} aria-hidden="true" />
              View in chat
              <ChevronRight size={13} aria-hidden="true" />
            </Button>
          )}
          {active && (
            <Button variant="danger" busy={stopping} onClick={() => void handleStop()}>
              <Square size={12} fill="currentColor" aria-hidden="true" />
              {stopping ? "Stopping…" : "Stop"}
            </Button>
          )}
        </div>
      </header>

      <div className="routine-view-body">
        <div className="routine-view-inner">
          <ProblemMessage error={error} about={{ item: "run" }}
            onRetry={isRetryable(error) ? undefined : () => setReloadCount((n) => n + 1)} />

          {detail.status === "failed" && (
            <ProblemMessage
              error={{ message: "This run didn't finish.", detail: failureDetail || undefined }}
            />
          )}

          <div className="routine-run-meta-bar">
            {detail.finished_at ? (
              <span>Finished: {formatRunTimestamp(detail.finished_at, hostTimezone)}</span>
            ) : null}
            {detail.started_at ? (
              <span>Started: {formatRunTimestamp(detail.started_at, hostTimezone)}</span>
            ) : (
              <span>Waiting since: {formatRunTimestamp(detail.created_at, hostTimezone)}</span>
            )}
            {detail.posted_to_primary_chat && <span>Sent to chat</span>}
          </div>

          <section className="routine-card routine-outcome">
            <h3>What happened</h3>
            {notes.map((note, idx) => (
              <article key={`${note.created_at}-${idx}`} className="routine-audit-message">
                <Markdown>{note.content ?? ""}</Markdown>
                <time className="routine-step-time" dateTime={note.created_at}>
                  {formatRunTimestamp(note.created_at, hostTimezone)}
                </time>
              </article>
            ))}
            {active ? (
              <WorkingRow>{workingLabel}</WorkingRow>
            ) : notes.length === 0 ? (
              <EmptyState>No notes for this run.</EmptyState>
            ) : null}
          </section>

          {detail.events.length > 0 && (
            <section className="routine-card">
              <h3>Updates</h3>
              <div className="routine-events-list">
                {detail.events.map((ev) => (
                  <div key={ev.id} className="routine-event-row">
                    <div className="routine-event-head">
                      <strong>{routineEventKindLabel(ev.kind)}</strong>
                      <time dateTime={ev.created_at}>
                        {formatRunTimestamp(ev.created_at, hostTimezone)}
                      </time>
                    </div>
                    <p className="routine-event-content">{ev.content}</p>
                  </div>
                ))}
              </div>
            </section>
          )}

          {steps.length > 0 && (
            <section className="routine-steps">
              <button
                type="button"
                className="routine-steps-toggle"
                aria-expanded={showSteps}
                onClick={() => setShowSteps((open) => !open)}
              >
                <ChevronRight
                  size={14}
                  className={showSteps ? "is-open" : ""}
                  aria-hidden="true"
                />
                {showSteps ? "Hide steps" : showStepsLabel(steps.length)}
              </button>
              {showSteps && (
                <ol className="routine-step-list">
                  {steps.map((step, idx) => (
                    <StepRow key={`${step.at}-${idx}`} step={step} hostTimezone={hostTimezone} />
                  ))}
                </ol>
              )}
            </section>
          )}

          <details className="routine-card routine-instructions-disclosure">
            <summary>{detail.source === "heartbeat" ? "Why the agent checked in" : "Instructions"}</summary>
            <p className="routine-instructions-body">{detail.instructions_snapshot}</p>
          </details>
        </div>
      </div>
    </div>
  );
}
