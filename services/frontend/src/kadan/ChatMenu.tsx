import { useState, type Ref } from "react";
import { Download, Search } from "lucide-react";
import ActionMenu from "./ActionMenu";
import { CHAT_MENU_LABEL, DOWNLOAD_FAILED, DOWNLOAD_LABEL, NOTHING_YET, SEARCH_LABEL } from "./chatActions";
import { chatFileName, conversationMarkdown } from "./chatExport";
import ProblemMessage from "./ProblemMessage";
import { PlainError, retryable } from "./problem";
import type { Resource } from "./types";

/** The chat's one menu: search the chat or download it. */
export default function ChatMenu({ chain, agentName, onSearch, searchDisabled, buttonRef }: {
  chain: Resource;
  agentName: string;
  onSearch: () => void;
  searchDisabled: boolean;
  buttonRef?: Ref<HTMLButtonElement>;
}) {
  const [error, setError] = useState<unknown>("");
  const empty = !chain.messages.some((message) => message.role !== "tool");
  function download() {
    if (empty) return;
    setError("");
    try {
      const blob = new Blob([conversationMarkdown(chain, agentName, window.location.origin)], { type: "text/markdown;charset=utf-8" });
      const link = document.createElement("a");
      const url = URL.createObjectURL(blob);
      try {
        link.href = url;
        link.download = chatFileName(agentName, new Date());
        document.body.appendChild(link);
        link.click();
      } finally {
        link.remove();
        // Give the browser time to start consuming the download before releasing it.
        setTimeout(() => URL.revokeObjectURL(url), 1000);
      }
    } catch {
      setError(retryable(new PlainError(DOWNLOAD_FAILED), download));
    }
  }
  return (
    <div className="chat-menu">
      <ActionMenu label={CHAT_MENU_LABEL} buttonRef={buttonRef} items={[
        { label: SEARCH_LABEL, icon: <Search size={14} aria-hidden="true" />, onSelect: onSearch, disabled: searchDisabled, title: searchDisabled ? NOTHING_YET : undefined },
        { label: DOWNLOAD_LABEL, icon: <Download size={14} aria-hidden="true" />, onSelect: download, disabled: empty, title: empty ? NOTHING_YET : undefined },
      ]} />
      <ProblemMessage error={error} onDismiss={() => setError("")} />
    </div>
  );
}
