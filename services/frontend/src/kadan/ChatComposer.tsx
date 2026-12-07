import {
  useCallback,
  useEffect,
  useLayoutEffect,
  useRef,
  useState,
  type ClipboardEvent,
  type KeyboardEvent,
  type ReactNode,
  type RefObject,
} from "react";
import { ArrowUp, Check, Ellipsis, Mic, Paperclip, Square, X } from "lucide-react";
import { busyLabel } from "./confirmLabels";
import { readDesktopClipboardPicture } from "./desktop";
import { usePopover } from "./popover";
import ProblemMessage from "./ProblemMessage";
import { PlainError } from "./problem";
import { Notice } from "./ui";
import { microphoneUnavailable, VoiceInput, type VoiceState } from "./voiceInput";

/** The longest message any chat accepts. */
export const MESSAGE_LIMIT = 16000;

/** One choice in the composer's "More options" menu. */
export interface ComposerMenuItem {
  label: string;
  onSelect: () => void;
  disabled?: boolean;
  title?: string;
  /** Makes the item an on/off switch, shown with a check mark while on. */
  checked?: boolean;
}

/** The attach button. The composer owns the button and file chooser; the screen owns the files. */
export interface ComposerAttach {
  /** Accessible name and tooltip, for example "Attach files". */
  label: string;
  title?: string;
  /** File types the chooser offers, for example "image/png,image/jpeg". */
  accept?: string;
  disabled?: boolean;
  onFiles: (files: File[]) => void;
}

/** A message that failed to send. Shown as "This message didn't send." with Try again and Edit. */
export interface UnsentMessage {
  content: string;
  /** Extra lines under the text, such as its attachments. */
  details?: ReactNode;
  onRetry: () => void;
  /** Put the message back in the text box to change it. */
  onEdit: () => void;
  /** Throw the message away. Pair with `useUndoDiscard` so it can be undone. */
  onDiscard: () => void;
  /** Disables Try again, for example while chat can't send. */
  retryDisabled?: boolean;
  /** Disables every button on the banner. */
  disabled?: boolean;
}

/** The "Message discarded." notice with Undo, from `useUndoDiscard`. */
export interface DiscardedMessage {
  onUndo: () => void;
  onDismiss: () => void;
}

export const UNSENT_TITLE = "This message didn't send.";
export const DISCARDED_TITLE = "Message discarded.";

export const VOICE_LABEL = {
  start: "Speak your message",
  stop: "Stop and turn speech into text",
  hint: "Speak your message. Check the text before you send it.",
  discard: "Discard recording",
};
export const VOICE_STATUS: Record<VoiceState, string> = {
  requesting: "Waiting for microphone access…",
  recording: "Listening for up to 20 seconds…",
  transcribing: "Turning speech into text…",
};

/**
 * Keeps one discarded message so it can be brought back.
 * `discard(value)` remembers it, `notice` feeds the composer's `discarded` prop,
 * and `clear()` forgets it (call it when the person sends something new).
 */
export function useUndoDiscard<T>(restore: (value: T) => void) {
  const [discarded, setDiscarded] = useState<{ value: T } | null>(null);
  const discard = useCallback((value: T) => setDiscarded({ value }), []);
  const clear = useCallback(() => setDiscarded(null), []);
  const notice: DiscardedMessage | null = discarded
    ? {
        onUndo: () => {
          setDiscarded(null);
          restore(discarded.value);
        },
        onDismiss: clear,
      }
    : null;
  return { discard, clear, notice };
}

/** Appends dictated text to the draft, or explains why it doesn't fit. */
export function appendDictation(draft: string, text: string): string {
  const next = draft ? `${draft}\n${text}` : text;
  if (next.length > MESSAGE_LIMIT) throw new PlainError("Shorten your draft to make room for what you said.");
  return next;
}

/**
 * The files a paste carries. Copied text wins over a picture of the same text,
 * which is what spreadsheets and documents put on the clipboard together.
 */
export function pastedFiles(data: Pick<DataTransfer, "files" | "getData"> | null): File[] {
  if (!data || data.files.length === 0) return [];
  return data.getData("text/plain") ? [] : Array.from(data.files);
}

/** True on phones/tablets whose primary input is touch (no Shift+Enter hardware key). */
function isTouchPrimary(): boolean {
  return typeof window !== "undefined" && typeof window.matchMedia === "function"
    ? window.matchMedia("(pointer: coarse)").matches
    : false;
}

/** True when the key press should send: Enter without Shift, outside text composition. */
export function isSendKey(event: Pick<KeyboardEvent, "key" | "shiftKey"> & { nativeEvent?: { isComposing?: boolean } }) {
  return event.key === "Enter" && !event.shiftKey && !event.nativeEvent?.isComposing;
}

export interface ChatComposerProps {
  value: string;
  /** New text, with the caret position when the person typed it. */
  onChange: (value: string, caret?: number) => void;
  /** Runs on Send and on Enter, only while `canSend` is true and no recording is in progress. */
  onSubmit: () => void;
  /** Whether Send is available right now. The screen decides (text present, files ready, chat ready…). */
  canSend: boolean;
  /** Accessible name of the text box. */
  label: string;
  placeholder: string;
  id?: string;
  rows?: number;
  autoFocus?: boolean;
  inputRef?: RefObject<HTMLTextAreaElement | null>;
  /** Locks the text box. */
  disabled?: boolean;
  /** Accessible name and tooltip of Send. Defaults to "Send". */
  sendLabel?: string;
  /** A message is on its way: draws the sending outline and pauses voice. */
  sending?: boolean;
  /** Shows Stop next to Send. */
  onStop?: () => void;
  stopping?: boolean;
  /** Disables Stop without changing its label. */
  stopDisabled?: boolean;
  /** Read by screen readers after Stop, saying what Stop ends. */
  stopHint?: string;
  /** Runs before the composer's own key handling. Call `event.preventDefault()` to take over the key. */
  onKeyDown?: (event: KeyboardEvent<HTMLTextAreaElement>) => void;
  /** Shows the attach button, first on the left. */
  attach?: ComposerAttach;
  /** Takes files pasted into the box. Defaults to the attach button's `onFiles` while it is enabled. */
  onFiles?: (files: File[]) => void;
  /** Shows the voice button, right after attach. Dictated text is added to the draft for review. */
  voice?: boolean;
  /** Told when a recording starts and ends. */
  onDictating?: (active: boolean) => void;
  /** More controls on the left of the bar, after attach and voice. */
  tools?: ReactNode;
  /** A short line between the left and right controls. */
  hint?: ReactNode;
  /** Extra buttons on the right, before "More options", Stop and Send. */
  actions?: ReactNode;
  /** Items for the "More options" menu, just before Stop and Send. */
  more?: ComposerMenuItem[];
  /** The screen's problem, always first above the composer. Usually a ProblemMessage. */
  problem?: ReactNode;
  /** A message that failed to send. */
  unsent?: UnsentMessage | null;
  /** The "Message discarded." notice with Undo. */
  discarded?: DiscardedMessage | null;
  /** Notices and panels above the status line. */
  notices?: ReactNode;
  /** One line right above the text box, such as who is replying. */
  status?: ReactNode;
  /** Inside the box, above the text: reply-to, attachment chips. */
  context?: ReactNode;
  /** Below the box: folder, usage. */
  footer?: ReactNode;
  /** Sits on the top edge of the box. */
  perch?: ReactNode;
  className?: string;
}

/** The unsent-message banner. The composer shows it from its `unsent` prop. */
export function UnsentBanner({ message }: { message: UnsentMessage }) {
  return (
    <Notice tone="warning" className="unsent-message" actions={<>
      <button type="button" disabled={message.disabled || message.retryDisabled} onClick={message.onRetry}>Try again</button>
      <button type="button" disabled={message.disabled} onClick={message.onEdit}>Edit</button>
      <button type="button" className="icon notice-dismiss" aria-label="Discard message" title="Discard message"
        disabled={message.disabled} onClick={message.onDiscard}>
        <X size={14} aria-hidden="true" />
      </button>
    </>}>
      <strong>{UNSENT_TITLE}</strong>
      <p className="unsent-text">{message.content}</p>
      {message.details}
    </Notice>
  );
}

/** The "Message discarded." notice with Undo. */
export function DiscardedNotice({ notice }: { notice: DiscardedMessage }) {
  return (
    <Notice className="unsent-message" onDismiss={notice.onDismiss}
      actions={<button type="button" onClick={notice.onUndo}>Undo</button>}>
      {DISCARDED_TITLE}
    </Notice>
  );
}

function MoreMenu({ items }: { items: ComposerMenuItem[] }) {
  const [open, setOpen] = useState(false);
  const root = useRef<HTMLDivElement>(null);
  const close = useCallback(() => setOpen(false), []);
  const placement = usePopover(open, close, root, 200);
  return (
    <div className="composer-more" ref={root}>
      <button type="button" className="icon" aria-label="More options" title="More options"
        aria-haspopup="menu" aria-expanded={open} onClick={() => setOpen(value => !value)}>
        <Ellipsis size={16} aria-hidden="true" />
      </button>
      {open && (
        <div className={`menu composer-menu is-${placement}`} role="menu">
          {items.map(item => (
            <button key={item.label} type="button" role={item.checked === undefined ? "menuitem" : "menuitemcheckbox"}
              aria-checked={item.checked} className={item.checked === undefined ? undefined : "composer-menu-check"}
              disabled={item.disabled} title={item.title}
              onClick={() => { setOpen(false); item.onSelect(); }}>
              {item.checked !== undefined && (
                <Check size={14} aria-hidden="true" className={item.checked ? "" : "is-off"} />
              )}
              {item.label}
            </button>
          ))}
        </div>
      )}
    </div>
  );
}

/**
 * The one composer every chat and Work uses: problems, the unsent-message banner,
 * notices and one status line above; the text box; then attach, voice and tools on
 * the left and actions, "More options", Stop and Send on the right.
 */
export default function ChatComposer({
  value, onChange, onSubmit, canSend, label, placeholder, id, rows = 1, autoFocus, inputRef,
  disabled = false, sendLabel = "Send", sending = false, onStop, stopping = false, stopDisabled = false, stopHint,
  onKeyDown, attach, onFiles, voice = false, onDictating, tools, hint, actions, more,
  problem, unsent, discarded, notices, status, context, footer, perch, className,
}: ChatComposerProps) {
  const ownField = useRef<HTMLTextAreaElement>(null);
  const field = inputRef ?? ownField;
  const filePicker = useRef<HTMLInputElement>(null);
  const microphone = useRef<VoiceInput | null>(null);
  const [recording, setRecording] = useState<VoiceState | null>(null);
  const [voiceError, setVoiceError] = useState<unknown>("");
  const draft = useRef({ value, onChange });
  draft.current = { value, onChange };
  const voiceOff = !voice || disabled || sending;
  const ready = canSend && recording === null;
  const stopHintId = id ? `${id}-stop-help` : "composer-stop-help";
  const takeFiles = disabled ? undefined : (onFiles ?? (attach && !attach.disabled ? attach.onFiles : undefined));
  function paste(event: ClipboardEvent<HTMLTextAreaElement>) {
    if (!takeFiles) return;
    const files = pastedFiles(event.clipboardData);
    if (files.length > 0) {
      event.preventDefault();
      takeFiles(files);
    } else if (!event.clipboardData.getData("text/plain")) {
      // Nothing the page can see was pasted. It may be a picture only the app can read.
      void readDesktopClipboardPicture().then(
        (picture) => { if (picture) takeFiles([picture]); },
        () => undefined,
      );
    }
  }

  useEffect(() => () => microphone.current?.cancel(), []);
  useEffect(() => onDictating?.(recording !== null), [recording, onDictating]);
  useEffect(() => {
    if (!voiceOff) return;
    microphone.current?.cancel();
    microphone.current = null;
    setRecording(null);
  }, [voiceOff]);
  useLayoutEffect(() => {
    const node = field.current;
    if (!node) return;
    node.style.height = "auto";
    node.style.height = `${Math.min(node.scrollHeight, 240)}px`;
  }, [value, field]);

  function record() {
    if (microphone.current) { microphone.current.finish(); return; }
    setVoiceError("");
    const session = new VoiceInput(
      (text) => draft.current.onChange(appendDictation(draft.current.value, text)),
      setRecording,
      (error) => { microphone.current = null; setRecording(null); setVoiceError(error ?? ""); },
    );
    microphone.current = session;
    void session.start();
  }
  function discardRecording() {
    microphone.current?.cancel();
    microphone.current = null;
    setRecording(null);
  }
  function submit() {
    if (ready) onSubmit();
  }

  const touchPrimary = isTouchPrimary();
  const microphoneProblem = voice ? microphoneUnavailable() : null;
  return (
    <div className={`composer-wrap ${className ?? ""}`}>
      {problem}
      <ProblemMessage error={voiceError} onDismiss={() => setVoiceError("")} />
      {unsent ? <UnsentBanner message={unsent} /> : discarded && <DiscardedNotice notice={discarded} />}
      {notices}
      {recording && <p className="composer-status" role="status">{VOICE_STATUS[recording]}</p>}
      {status}
      <form
        className={`composer ${sending ? "is-sending" : ""}`}
        onSubmit={(event) => { event.preventDefault(); submit(); }}
      >
        {perch && <span className="perch">{perch}</span>}
        {context}
        <textarea
          id={id}
          ref={field}
          aria-label={label}
          autoFocus={touchPrimary ? false : autoFocus}
          enterKeyHint={touchPrimary ? "enter" : "send"}
          placeholder={placeholder}
          value={value}
          onChange={(event) => onChange(event.target.value, event.target.selectionStart ?? undefined)}
          maxLength={MESSAGE_LIMIT}
          rows={rows}
          disabled={disabled}
          onPaste={paste}
          onKeyDown={(event) => {
            onKeyDown?.(event);
            if (event.defaultPrevented) return;
            if (!touchPrimary && isSendKey(event)) {
              event.preventDefault();
              submit();
            }
          }}
        />
        {attach && (
          <input ref={filePicker} type="file" multiple hidden accept={attach.accept} aria-label={attach.label}
            onChange={(event) => {
              attach.onFiles(Array.from(event.target.files ?? []));
              event.target.value = "";
            }} />
        )}
        <div className="composer-bar">
          <div className="composer-tools">
            {attach && (
              <button className="icon" type="button" aria-label={attach.label} title={attach.title ?? attach.label}
                disabled={attach.disabled} onClick={() => filePicker.current?.click()}>
                <Paperclip size={16} aria-hidden="true" />
              </button>
            )}
            {voice && (
              <button
                className="icon"
                type="button"
                aria-label={recording === "recording" ? VOICE_LABEL.stop : VOICE_LABEL.start}
                title={microphoneProblem ?? VOICE_LABEL.hint}
                disabled={voiceOff || recording === "requesting" || recording === "transcribing" || !!microphoneProblem}
                onClick={record}
              >
                {recording === "recording" ? <Square size={16} aria-hidden="true" /> : <Mic size={16} aria-hidden="true" />}
              </button>
            )}
            {recording && (
              <button className="icon" type="button" aria-label={VOICE_LABEL.discard} title={VOICE_LABEL.discard} onClick={discardRecording}>
                <X size={16} aria-hidden="true" />
              </button>
            )}
            {tools}
          </div>
          {hint && <span className="composer-hint">{hint}</span>}
          <div className="send-actions">
            {actions}
            {more && more.length > 0 && <MoreMenu items={more} />}
            {onStop && (
              <button className="send stop" type="button" onClick={onStop} disabled={stopping || stopDisabled}
                aria-describedby={stopHint ? stopHintId : undefined}>
                <Square size={13} fill="currentColor" aria-hidden="true" />
                {stopping ? busyLabel("Stop") : "Stop"}
              </button>
            )}
            {onStop && stopHint && <span id={stopHintId} className="sr-only">{stopHint}</span>}
            <button type="submit" className="send" disabled={!ready} aria-label={sendLabel} title={`${sendLabel} · Enter`}>
              <ArrowUp size={18} aria-hidden="true" />
            </button>
          </div>
        </div>
      </form>
      {footer}
    </div>
  );
}
