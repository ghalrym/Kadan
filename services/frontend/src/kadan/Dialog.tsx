import { useEffect, useId, useRef, type CSSProperties, type ReactNode } from "react";
import { X } from "lucide-react";

export type DialogSize = "small" | "medium" | "large";

interface Props {
  /** The question or name of the dialog, shown top left. */
  title: ReactNode;
  /** Closes the dialog (the × button and Escape). */
  onClose: () => void;
  /** While true, × and Escape do nothing so a running action can finish. */
  busy?: boolean;
  /** "small" (default) for a question or one field, "medium" for a short form, "large" for a workspace. */
  size?: DialogSize;
  className?: string;
  style?: CSSProperties;
  /** The body. Put the buttons in a `.form-actions` row last: Cancel first, the main action on the right. */
  children: ReactNode;
}

/** The one popup: title top left, × top right, body below, buttons along the bottom right. */
export default function Dialog({ title, onClose, busy = false, size = "small", className, style, children }: Props) {
  const dialog = useRef<HTMLDialogElement>(null);
  const titleId = useId();
  useEffect(() => {
    const element = dialog.current;
    if (element && !element.open) element.showModal();
  }, []);
  return (
    <dialog
      ref={dialog}
      className={["dialog", `dialog-${size}`, className].filter(Boolean).join(" ")}
      style={style}
      aria-labelledby={titleId}
      onCancel={(event) => {
        event.preventDefault();
        // Keep Escape from also closing a dialog this one was opened from.
        event.stopPropagation();
        if (!busy) onClose();
      }}
    >
      <header className="dialog-head">
        <h2 id={titleId}>{title}</h2>
        <button type="button" className="icon dialog-close" aria-label="Close" title="Close" disabled={busy} onClick={onClose}>
          <X size={18} aria-hidden="true" />
        </button>
      </header>
      <div className="dialog-body">{children}</div>
    </dialog>
  );
}
