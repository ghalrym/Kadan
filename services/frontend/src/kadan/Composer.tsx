import { useState, type ReactNode, type RefObject } from "react";
import { ATTACH_TITLE, type ChatAttachments } from "./attachments";
import AttachmentPicker from "./AttachmentPicker";
import ChatComposer, { type DiscardedMessage, type UnsentMessage } from "./ChatComposer";
import ProblemMessage from "./ProblemMessage";
import type { Status } from "./types";

export function readiness(status: Status | null) {
  const storage = status?.tsuchi.state === "ready";
  return { storage, chat: storage && status?.hikari.state === "ready" };
}

interface Props {
  agentName: string;
  attachments: ChatAttachments;
  value: string;
  onChange: (value: string) => void;
  onSend: (generate: boolean) => void;
  onStop?: () => void;
  sending: boolean;
  stopping?: boolean;
  blocked: boolean;
  status: Status | null;
  /** The chat's one status line (readiness, reply progress, pictures). */
  statusLine?: ReactNode;
  pet: ReactNode;
  autoFocus?: boolean;
  inputRef?: RefObject<HTMLTextAreaElement | null>;
  onDictating: (active: boolean) => void;
  /** The chat's problem, shown first above the composer. */
  problem?: ReactNode;
  unsent?: UnsentMessage | null;
  discarded?: DiscardedMessage | null;
}

/** Agent chat's composer: the shared ChatComposer with notes, attachments and voice. */
export default function Composer({
  agentName,
  attachments,
  value,
  onChange,
  onSend,
  onStop,
  sending,
  stopping,
  blocked,
  status,
  statusLine,
  pet,
  autoFocus,
  inputRef,
  onDictating,
  problem,
  unsent,
  discarded,
}: Props) {
  const [attachmentError, setAttachmentError] = useState<unknown>("");
  const ready = readiness(status);
  const empty = !value.trim();
  const sendLocked = sending || blocked || !attachments.ready;
  return (
    <ChatComposer
      id="message"
      label={ready.chat ? `Message ${agentName}` : `Leave a note for ${agentName}`}
      placeholder={ready.chat ? `Message ${agentName}` : `Leave a note for ${agentName} to read later`}
      value={value}
      onChange={onChange}
      onSubmit={() => onSend(ready.chat)}
      canSend={!sendLocked && !empty && ready.storage}
      sendLabel={ready.chat ? "Send" : "Save note"}
      sending={sending}
      autoFocus={autoFocus}
      inputRef={inputRef}
      // Keep typing while the agent replies, as in a text conversation.
      disabled={blocked || !ready.storage}
      onStop={onStop}
      stopping={stopping}
      stopHint="Stops this chat's replies, including ones waiting to start. Other tasks keep running."
      attach={{
        label: "Attach files",
        title: ATTACH_TITLE,
        disabled: blocked || !ready.storage,
        onFiles: (files) => {
          try { attachments.add(files); setAttachmentError(""); }
          catch (error) { setAttachmentError(error); }
        },
      }}
      voice={ready.chat}
      onDictating={onDictating}
      more={ready.chat ? [{
        label: "Save as note",
        title: "Save without a reply",
        disabled: sendLocked || empty,
        onSelect: () => onSend(false),
      }] : undefined}
      perch={pet}
      problem={<>
        {problem}
        <ProblemMessage error={attachmentError} onDismiss={() => setAttachmentError("")} />
      </>}
      unsent={unsent}
      discarded={discarded}
      status={statusLine}
      context={<AttachmentPicker attachments={attachments} disabled={blocked} />}
    />
  );
}
