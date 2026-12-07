/** 1-on-1 offline/queued chat view for a Kadan agent whose computer is currently offline. */

import { Fragment, useCallback, useEffect, useRef, useState } from "react";
import { Clock, Send } from "lucide-react";
import Markdown from "./Markdown";
import NetworkAgentPet from "./NetworkAgentPet";
import ProblemMessage from "./ProblemMessage";
import {
  getNetworkAgentChat,
  sendNetworkAgentMessage,
  type NetworkAgentChatMessage,
  type NetworkAgentPublic,
  type NetworkAgentQueuedMessage,
} from "./networkAgents";
import { Button, Loading, Notice } from "./ui";
import { randomUuid } from "./uuid";

interface Props {
  agent: NetworkAgentPublic;
  onOpenLiveChat?: () => void;
}

const BREAK_MS = 1000 * 60 * 20;

function formatBreakLabel(iso: string): string {
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) return "";
  return date.toLocaleString([], {
    month: "short",
    day: "numeric",
    hour: "numeric",
    minute: "2-digit",
  });
}

export default function NetworkAgentChat({ agent, onOpenLiveChat }: Props) {
  const [messages, setMessages] = useState<NetworkAgentChatMessage[]>([]);
  const [queued, setQueued] = useState<NetworkAgentQueuedMessage[]>([]);
  const [loaded, setLoaded] = useState(false);
  const [error, setError] = useState<unknown>("");
  const [draft, setDraft] = useState("");
  const [sending, setSending] = useState(false);
  const endRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (agent.online && onOpenLiveChat) {
      onOpenLiveChat();
    }
  }, [agent.online, onOpenLiveChat]);

  const load = useCallback(async () => {
    try {
      const snap = await getNetworkAgentChat(agent.machine_id, 0, 200);
      setMessages(snap.messages);
      setQueued(snap.queued_messages);
      setLoaded(true);
      setError("");
    } catch (err) {
      setError(err);
    }
  }, [agent.machine_id]);

  useEffect(() => {
    setLoaded(false);
    setMessages([]);
    setQueued([]);
    void load();
    const timer = setInterval(() => void load(), 3000);
    return () => clearInterval(timer);
  }, [load]);

  useEffect(() => {
    if (loaded) {
      endRef.current?.scrollIntoView({ behavior: "smooth", block: "end" });
    }
  }, [messages.length, queued.length, loaded]);

  async function handleSend(event: React.FormEvent) {
    event.preventDefault();
    const content = draft.trim();
    if (!content || sending) return;
    setSending(true);
    setError("");
    const clientRequestId = randomUuid();
    try {
      const saved = await sendNetworkAgentMessage(agent.machine_id, {
        client_request_id: clientRequestId,
        content,
        sent_at: new Date().toISOString(),
      });
      setDraft("");
      setQueued((prev) =>
        prev.some((q) => q.id === saved.id) ? prev : [...prev, saved],
      );
      void load();
    } catch (err) {
      setError(err);
    } finally {
      setSending(false);
    }
  }

  const empty = loaded && messages.length === 0 && queued.length === 0;

  return (
    <section
      className="chat network-agent-chat"
      aria-label={`Messages with ${agent.effective_display_name}`}
    >
      <header className="screen-head chat-head">
        <div className="lookout">
          {!empty && (
            <span className="lookout-pet" aria-hidden="true">
              <NetworkAgentPet
                agent={agent}
                state={agent.online ? "idle" : "waiting"}
                size={36}
                className="hero-pet"
              />
            </span>
          )}
          <span className="lookout-ledge screen-title">{agent.effective_display_name}</span>
        </div>
      </header>

      <div className="messages" role="region" aria-label="Chat messages" tabIndex={-1}>
        <div className={`messages-inner ${empty ? "is-empty" : ""}`}>
          {!agent.online && (
            <Notice>
              {agent.computer_name} is offline right now. You can read past messages and send new ones—they’ll wait in line and run as soon as {agent.computer_name} comes back online.
            </Notice>
          )}

          <ProblemMessage error={error} onDismiss={() => setError("")} />

          {!loaded ? (
            <Loading>Loading messages…</Loading>
          ) : empty ? (
            <div className="home-stage">
              <div className="home-pet">
                <NetworkAgentPet
                  agent={agent}
                  state={agent.online ? "idle" : "waiting"}
                  size={192}
                  className="hero-pet"
                />
              </div>
              <p className="field-hint network-chat-empty">
                Send a message to {agent.display_name}. It will run as soon as {agent.computer_name} comes back online.
              </p>
            </div>
          ) : (
            <>
              {messages.map((msg, index) => {
                const previous = messages[index - 1];
                const next = messages[index + 1];
                const gap = (a?: NetworkAgentChatMessage, b?: NetworkAgentChatMessage) =>
                  !a ||
                  !b ||
                  new Date(b.received_at || b.created_at).getTime() -
                    new Date(a.received_at || a.created_at).getTime() >
                    BREAK_MS;
                const split = gap(previous, msg);
                const first = split || previous?.role !== msg.role;
                const last = gap(msg, next) || next?.role !== msg.role;
                const stampIso = msg.received_at || msg.created_at;
                return (
                  <Fragment key={msg.message_id}>
                    {split && (
                      <div className="time-break" role="separator">
                        <time dateTime={stampIso}>{formatBreakLabel(stampIso)}</time>
                      </div>
                    )}
                    <article
                      className={`message ${msg.role} ${first ? "first" : ""} ${last ? "last" : ""}`}
                      title={formatBreakLabel(stampIso)}
                    >
                      <h3 className="sr-only">
                        {msg.role === "assistant" ? agent.display_name : "You"}
                      </h3>
                      <div className="body">
                        <Markdown>{msg.content}</Markdown>
                      </div>
                    </article>
                  </Fragment>
                );
              })}
              {queued.map((item) => (
                <article key={item.id} className="message user first last sending">
                  <h3 className="sr-only">You</h3>
                  <div className="body">
                    <Markdown>{item.content}</Markdown>
                  </div>
                  <p className="receipt network-msg-queued-badge" aria-live="polite">
                    <Clock size={12} aria-hidden="true" />
                    {agent.online
                      ? `Delivering to ${agent.computer_name}…`
                      : `Waiting for ${agent.computer_name} to come back online`}
                  </p>
                </article>
              ))}
            </>
          )}
          <div ref={endRef} />
        </div>
      </div>

      <form className="network-chat-composer" onSubmit={(e) => void handleSend(e)}>
        <div className="network-chat-composer-inner">
          <textarea
            value={draft}
            onChange={(e) => setDraft(e.target.value)}
            onKeyDown={(e) => {
              const touchPrimary =
                typeof window !== "undefined" &&
                typeof window.matchMedia === "function" &&
                window.matchMedia("(pointer: coarse)").matches;
              if (!touchPrimary && e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) {
                e.preventDefault();
                void handleSend(e);
              }
            }}
            placeholder={`Message ${agent.display_name} (queued until ${agent.computer_name} is online)…`}
            rows={2}
            disabled={sending}
          />
          <Button
            variant="primary"
            type="submit"
            busy={sending}
            busyLabel="Sending…"
            disabled={!draft.trim()}
          >
            <Send size={14} aria-hidden="true" />
            Send
          </Button>
        </div>
      </form>
    </section>
  );
}
