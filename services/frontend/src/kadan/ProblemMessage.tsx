import type { ReactNode } from "react";
import { AlertCircle, Check, Copy, LifeBuoy, X } from "lucide-react";
import { describeProblem, hasProblem, helpAvailable, isRetryable, plainServiceText, requestHelp, type ProblemAbout } from "./problem";

interface Props {
  /**
   * What went wrong: a caught error, a `retryable(error, retry)`, a `{ message, detail }`, or a
   * sentence the screen wrote itself. Nothing renders for null, undefined, false or "".
   */
  error: unknown;
  /** Fills in "Can't connect to {destination}." and "Can't find this {item}." */
  about?: ProblemAbout;
  /** Shows **Try again**. A `retryable(...)` error supplies this on its own. */
  onRetry?: () => void;
  /** Shows a close button that clears the problem. */
  onDismiss?: () => void;
  /** Extra buttons for another way out, shown after **Try again** (for example a settings link). */
  actions?: ReactNode;
  /** Disables **Try again** while the retry runs. */
  retrying?: boolean;
  /** The retry button's words when "Try again" would be vague, such as "Run this request again". */
  retryLabel?: string;
  /**
   * For screens used by developers (Work): **Details** starts open so the tool's own error
   * text is visible straight away.
   */
  technical?: boolean;
  /** The words on the Details toggle when "Details" would be vague. */
  detailsLabel?: string;
  /** Extra class for screen-specific spacing. */
  className?: string;
}

/** The one way to show a problem: a plain sentence, **Try again** when it can be retried, and **Details**. */
export default function ProblemMessage({
  error,
  about,
  onRetry,
  onDismiss,
  actions,
  retrying = false,
  retryLabel = "Try again",
  technical = false,
  detailsLabel,
  className,
}: Props) {
  if (!hasProblem(error)) return null;
  const { message, detail } = describeProblem(error, about);
  const retry = onRetry ?? (isRetryable(error) ? error.retry : undefined);
  const detailText = detail ? plainServiceText(detail) : null;
  const showHelpInActions = Boolean(detailText && helpAvailable());
  return (
    <div className={className ? `problem ${className}` : "problem"} role="alert">
      <AlertCircle size={18} className="problem-icon" aria-hidden="true" />
      <p className="problem-message">{message}</p>
      {(retry || actions || showHelpInActions || onDismiss) && (
        <div className="problem-actions">
          {retry && (
            <button type="button" className="problem-retry" disabled={retrying} onClick={retry}>{retryLabel}</button>
          )}
          {actions}
          {showHelpInActions && detailText && (
            <button
              type="button"
              className="problem-help"
              title="Start a task that asks an agent to fix this"
              onClick={() => requestHelp({ message, detail: detailText })}
            >
              <LifeBuoy size={14} aria-hidden="true" />
              Help
            </button>
          )}
          {onDismiss && (
            <button type="button" className="icon problem-dismiss" aria-label="Close" title="Close" onClick={onDismiss}>
              <X size={16} aria-hidden="true" />
            </button>
          )}
        </div>
      )}
      <ProblemDetails detail={detail} message={message} open={technical} label={detailsLabel} hideHelp={showHelpInActions} />
    </div>
  );
}

/**
 * The service's own text behind a collapsed **Details**, for status lines that keep their own plain
 * wording. **Help** beside it starts a task that asks an agent to find and fix the problem.
 */
export function ProblemDetails({ detail, message, open = false, label = "Details", hideHelp = false }: {
  detail?: string | null;
  /** The plain sentence the person saw, quoted in the Help task. */
  message?: string;
  open?: boolean;
  label?: string;
  hideHelp?: boolean;
}) {
  if (!detail) return null;
  const text = plainServiceText(detail);
  const showHelp = !hideHelp && helpAvailable();
  const showCopy = !hideHelp && !helpAvailable();
  return (
    <details className="problem-details" open={open || undefined}>
      <summary>{label}</summary>
      <div className="problem-details-body">
        <p className="problem-details-text">{text}</p>
        {(showHelp || showCopy) && (
          <div className="problem-details-actions">
            {showHelp ? (
              <button
                type="button"
                className="problem-help"
                title="Start a task that asks an agent to fix this"
                onClick={() => requestHelp({ message, detail: text })}
              >
                <LifeBuoy size={14} aria-hidden="true" />
                Help
              </button>
            ) : (
              <CopyText text={text} />
            )}
          </div>
        )}
      </div>
    </details>
  );
}

const copyResetTimers = new WeakMap<HTMLButtonElement, number>();

/** Copies the details so they can be pasted into a message or bug report. */
function CopyText({ text }: { text: string }) {
  if (typeof navigator === "undefined" || !navigator.clipboard) return null;
  return (
    <button
      type="button"
      className="problem-copy"
      aria-label="Copy details"
      title="Copy details"
      onClick={(event) => {
        const button = event.currentTarget;
        void navigator.clipboard.writeText(text).then(() => {
          if (!button.isConnected) return;
          const prev = copyResetTimers.get(button);
          if (prev !== undefined) window.clearTimeout(prev);
          button.dataset.copied = "true";
          const timer = window.setTimeout(() => {
            copyResetTimers.delete(button);
            if (button.isConnected) delete button.dataset.copied;
          }, 1600);
          copyResetTimers.set(button, timer);
        }, () => undefined);
      }}
    >
      <Copy size={14} aria-hidden="true" className="problem-copy-icon" />
      <Check size={14} aria-hidden="true" className="problem-copied-icon" />
    </button>
  );
}
