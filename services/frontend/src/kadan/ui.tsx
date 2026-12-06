import type { ButtonHTMLAttributes, ReactNode } from "react";
import { X } from "lucide-react";
import { busyLabel } from "./confirmLabels";

/* The shared building blocks every screen uses for the same role. Problems use ProblemMessage. */

const join = (...names: (string | false | undefined)[]) => names.filter(Boolean).join(" ");

export type NoticeTone = "info" | "success" | "warning";

interface NoticeProps {
  /** "info" (default) for neutral news, "success" when something finished, "warning" when something needs attention. */
  tone?: NoticeTone;
  children: ReactNode;
  /** Buttons for what to do next. */
  actions?: ReactNode;
  /** Shows a close button. */
  onDismiss?: () => void;
  /** Spacing or placement on your screen. */
  className?: string;
}

/** A short message that is not a problem. Looks like ProblemMessage in a calmer tone. */
export function Notice({ tone = "info", children, actions, onDismiss, className }: NoticeProps) {
  return (
    <div className={join("notice", tone, className)} role="status">
      <i className="notice-dot" aria-hidden="true" />
      <div className="notice-message">{children}</div>
      {(actions || onDismiss) && (
        <div className="notice-actions">
          {actions}
          {onDismiss && (
            <button type="button" className="icon notice-dismiss" aria-label="Close" title="Close" onClick={onDismiss}>
              <X size={14} aria-hidden="true" />
            </button>
          )}
        </div>
      )}
    </div>
  );
}

/**
 * The one header bar every screen starts with: 56px tall, the screen's name top left, its actions
 * on the right. The title is the children so it reads like a heading.
 */
export function ScreenHeader({ children, leading, actions, id, className }: {
  /** The screen's name. */
  children: ReactNode;
  /** A back button or avatar before the title. */
  leading?: ReactNode;
  /** Buttons on the right: at most one main button, then secondary ones, then the "More" menu. */
  actions?: ReactNode;
  /** The title's id, for the screen's aria-labelledby. */
  id?: string;
  className?: string;
}) {
  return (
    <header className={join("screen-head", className)}>
      {leading}
      <h1 id={id} className="screen-title">{children}</h1>
      {actions && <div className="screen-actions">{actions}</div>}
    </header>
  );
}

export type StatusTone = "ok" | "warn" | "busy" | "problem" | "muted";

/** A small dot plus a word or two: "Ready", "Failed", "Starting…". */
export function StatusPill({ tone = "muted", children, title, className }: {
  tone?: StatusTone;
  children: ReactNode;
  title?: string;
  className?: string;
}) {
  return (
    <span className={join("status-pill", tone, className)} title={title}>
      <i aria-hidden="true" />
      {children}
    </span>
  );
}

export type ButtonVariant = "primary" | "secondary" | "danger";

const BUTTON_CLASS: Record<ButtonVariant, string> = {
  primary: "primary",
  secondary: "button",
  danger: "button danger",
};

interface ButtonProps extends ButtonHTMLAttributes<HTMLButtonElement> {
  /** "secondary" (default), "primary" for the one main action on a screen, "danger" for destructive actions. */
  variant?: ButtonVariant;
  /** Disables the button and swaps its text for the busy label while the action runs. */
  busy?: boolean;
  /** The busy text. Defaults from the label's verb ("Save" → "Saving…"). */
  busyLabel?: string;
}

/** The one button look. Pass `type="submit"` inside forms. */
export function Button({ variant = "secondary", busy = false, busyLabel: busyText, className, disabled, type = "button", children, ...rest }: ButtonProps) {
  const label = busy ? busyText ?? (typeof children === "string" ? busyLabel(children) : children) : children;
  return (
    <button {...rest} type={type} className={join(BUTTON_CLASS[variant], className)} disabled={disabled || busy} aria-busy={busy || undefined}>
      {label}
    </button>
  );
}

export interface ChoiceOption<T extends string> {
  value: T;
  label: ReactNode;
  /** Shown on hover and read by screen readers when the label is an icon. */
  title?: string;
  disabled?: boolean;
}

/** A small set of options where exactly one is picked (segmented control). */
export function Choice<T extends string>({ label, options, value, onChange, disabled, className }: {
  /** Names the group for screen readers. */
  label: string;
  options: readonly ChoiceOption<T>[];
  value: T;
  onChange: (value: T) => void;
  disabled?: boolean;
  className?: string;
}) {
  return (
    <div className={join("choice", className)} role="radiogroup" aria-label={label}>
      {options.map(option => (
        <button
          key={option.value}
          type="button"
          role="radio"
          aria-checked={option.value === value}
          className={option.value === value ? "selected" : undefined}
          title={option.title}
          aria-label={option.title}
          disabled={disabled || option.disabled}
          onClick={() => { if (option.value !== value) onChange(option.value); }}
        >
          {option.label}
        </button>
      ))}
    </div>
  );
}

/** One short line saying there is nothing here yet, plus at most one action. */
export function EmptyState({ children, action, fill, className }: {
  children: ReactNode;
  /** The one next step, usually a `Button`. */
  action?: ReactNode;
  /** Centers it in all the space it has, for a whole screen. */
  fill?: boolean;
  className?: string;
}) {
  return (
    <div className={join("empty-state", fill && "fill", className)}>
      <p>{children}</p>
      {action}
    </div>
  );
}

/** Something is on its way. Defaults to "Loading…". */
export function Loading({ children = "Loading…", fill, className }: {
  children?: ReactNode;
  /** Centers it in all the space it has, for a whole screen. */
  fill?: boolean;
  className?: string;
}) {
  return (
    <div className={join("loading-state", fill && "fill", className)} role="status">
      <span className="loader" aria-hidden="true"><i /><i /><i /></span>
      <p>{children}</p>
    </div>
  );
}
