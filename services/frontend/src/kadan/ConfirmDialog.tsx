import { useEffect, useRef, useState } from "react";
import { confirmBusyLabel } from "./confirmLabels";
import Dialog from "./Dialog";
import ProblemMessage from "./ProblemMessage";

interface Props {
  /** Names the item: `Delete "Weekly report"?` */
  title: string;
  /** One sentence on what happens: "It won't run again. This can't be undone." */
  message: string;
  /** The verb on the confirm button: "Delete", "Remove", "Disconnect", "Move to Trash". */
  confirm: string;
  /** Shown on the confirm button while `onConfirm` runs. Defaults from the verb ("Deleting…"). */
  busyLabel?: string;
  /** "danger" (default) for permanent or destructive actions; "primary" otherwise. */
  tone?: "danger" | "primary";
  /** Runs the action. The dialog closes when it resolves and shows the error when it throws. */
  onConfirm: () => void | Promise<void>;
  /** Closes the dialog without doing anything (Cancel, Escape, or after `onConfirm`). */
  onClose: () => void;
}

/** The one confirmation dialog: the item in the title, one sentence, Cancel and the verb. */
export default function ConfirmDialog({ title, message, confirm, busyLabel, tone = "danger", onConfirm, onClose }: Props) {
  const active = useRef(true);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<unknown>(null);
  useEffect(() => {
    active.current = true;
    return () => { active.current = false; };
  }, []);
  async function run() {
    if (busy) return;
    setBusy(true);
    setError(null);
    try {
      await onConfirm();
      if (active.current) onClose();
    } catch (e) {
      if (active.current) setError(e);
    } finally {
      if (active.current) setBusy(false);
    }
  }
  return (
    <Dialog title={title} onClose={onClose} busy={busy} className="confirm-dialog">
      <form onSubmit={(event) => { event.preventDefault(); event.stopPropagation(); void run(); }}>
        <p>{message}</p>
        <ProblemMessage error={error} />
        <div className="form-actions">
          <button type="button" autoFocus disabled={busy} onClick={onClose}>Cancel</button>
          <button className={tone === "danger" ? "button danger" : "primary"} disabled={busy}>
            {busy ? busyLabel ?? confirmBusyLabel(confirm) : confirm}
          </button>
        </div>
      </form>
    </Dialog>
  );
}
