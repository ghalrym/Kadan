import type { ReactNode } from "react";
import { CHAT_FIX_LABEL, CHAT_FIX_SECTION, type ChatStatus } from "./agentRuns";
import type { SettingsSectionId } from "./settings/sections";
import { ProblemDetails } from "./ProblemMessage";

/** "42% · 4.2 GB of 10 GB". */
function progressText(done: number, total: number): string {
  const gb = (bytes: number) => {
    const value = bytes / 1e9;
    return `${value >= 10 ? Math.round(value) : value.toFixed(1)}\u00a0GB`;
  };
  return `${Math.min(100, Math.floor((done / total) * 100))}% · ${gb(done)} of ${gb(total)}`;
}

/** The chat's one status line, shown in the composer's `status` slot. */
export default function ChatStatusLine({ status, onFix, action }: {
  status: ChatStatus | null | undefined;
  /** Opens the Settings section that fixes `status.fix`. */
  onFix?: (section: SettingsSectionId) => void;
  /** Another button for this status, such as stopping a picture. */
  action?: ReactNode;
}) {
  if (!status) return null;
  return (
    <div className={`composer-status chat-status ${status.tone} ${status.fix && onFix ? "has-fix" : ""}`} role="status">
      <span className={`dot ${status.tone}`} aria-hidden="true" />
      <span>{status.text}</span>
      {status.fix && onFix && <button type="button" onClick={() => onFix(CHAT_FIX_SECTION[status.fix!])}>{CHAT_FIX_LABEL[status.fix]}</button>}
      {action}
      {status.progress && (
        <span className="chat-status-progress">
          <progress max={status.progress.total} value={status.progress.done} aria-label="Download progress" />
          <span>{progressText(status.progress.done, status.progress.total)}</span>
        </span>
      )}
      <ProblemDetails detail={status.detail} />
    </div>
  );
}
