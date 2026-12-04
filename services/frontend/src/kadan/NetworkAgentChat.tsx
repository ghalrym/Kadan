/** 1-on-1 chat screen for a Kadan agent running on another computer on the network. */

import { useCallback, useEffect, useRef, useState } from "react";
import { Clock, Cpu, LayoutGrid, Puzzle, Send, Settings } from "lucide-react";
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
import { Button, Loading, Notice, StatusPill } from "./ui";
import { randomUuid } from "./uuid";

interface Props {
  agent: NetworkAgentPublic;
  onOpenSpace: () => void;
  onOpenPlugins: () => void;
  onOpenModels: () => void;
  onOpenAgentSettings: () => void;
}

function formatMessageTime(iso: string | null | undefined): string {
  if (!iso) return "";
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) return "";
  return date.toLocaleTimeString([], { hour: "numeric", minute: "2-digit" });
}

export default function NetworkAgentChat({
  agent,
  onOpenSpace,
  onOpenPlugins,
  onOpenModels,
  onOpenAgentSettings,
}: Props) {
  const [messages, setMessages] = useState<NetworkAgentChatMessage[]>([]);
  const [queued, setQueued] = useState<NetworkAgentQueuedMessage[]>([]);
  const [loaded, setLoaded] = useState(false);
  const [error, setError] = useState<unknown>("");
  const [draft, setDraft] = useState("");
  const [sending, setSending] = useState(false);
  const endRef = useRef<HTMLDivElement>(null);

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
    const timer = setInterval(() => void load(), 2500);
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

  return (
    <section className="chat-view network-agent-chat" aria-label={agent.effective_display_name}>
      <header className="network-chat-header">
        <div className="network-chat-identity">
          <span className="network-chat-pet" aria-hidden="true">
            <NetworkAgentPet
              agent={agent}
              state={agent.online ? "idle" : "waiting"}
              size={36}
            />
          </span>
          <div className="network-chat-titles">
            <h1>{agent.effective_display_name}</h1>
            <div className="network-chat-meta">
              <span>{agent.computer_name}</span>
              <StatusPill tone={agent.online ? "ok" : "muted"}>
                {agent.online ? "Online" : "Offline"}
              </StatusPill>
            </div>
          </div>
        </div>
        <div className="network-chat-actions">
          <Button onClick={onOpenSpace} disabled={!agent.online}>
            <LayoutGrid size={14} aria-hidden="true" />
            Space
          </Button>
          <Button onClick={onOpenPlugins} disabled={!agent.online}>
            <Puzzle size={14} aria-hidden="true" />
            Plugins
          </Button>
          <Button onClick={onOpenModels} disabled={!agent.online}>
            <Cpu size={14} aria-hidden="true" />
            AI models
          </Button>
          <Button onClick={onOpenAgentSettings} disabled={!agent.online}>
            <Settings size={14} aria-hidden="true" />
            Settings
          </Button>
        </div>
      </header>

      {!agent.online && (
        <Notice>
          {agent.computer_name} is offline right now. You can still read past messages and send new ones—they’ll wait in line and run as soon as {agent.computer_name} comes back online.
        </Notice>
      )}

      <ProblemMessage error={error} onDismiss={() => setError("")} />

      <div className="network-chat-messages">
        {!loaded ? (
          <Loading>Loading chat…</Loading>
        ) : messages.length === 0 && queued.length === 0 ? (
          <p className="field-hint network-chat-empty">
            Say hello to {agent.display_name} on {agent.computer_name}.
          </p>
        ) : (
          <>
            {messages.map((msg) => (
              <article
                key={msg.message_id}
                className={`message ${msg.role === "user" ? "user" : "assistant"}`}
              >
                <div className="bubble">
                  <Markdown>{msg.content}</Markdown>
                  <span className="network-msg-time">
                    {formatMessageTime(msg.received_at || msg.created_at)}
                  </span>
                </div>
              </article>
            ))}
            {queued.map((item) => (
              <article key={item.id} className="message user is-queued">
                <div className="bubble">
                  <Markdown>{item.content}</Markdown>
                  <span className="network-msg-queued-badge">
                    <Clock size={12} aria-hidden="true" />
                    {agent.online
                      ? `Delivering to ${agent.computer_name}…`
                      : `Queued — will reply when ${agent.computer_name} is back online`}
                  </span>
                </div>
              </article>
            ))}
          </>
        )}
        <div ref={endRef} />
      </div>

      <form className="network-chat-composer" onSubmit={(e) => void handleSend(e)}>
        <textarea
          value={draft}
          onChange={(e) => setDraft(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === "Enter" && !e.shiftKey) {
              e.preventDefault();
              void handleSend(e);
            }
          }}
          placeholder={
            agent.online
              ? `Message ${agent.display_name} on ${agent.computer_name}…`
              : `Queue a message for ${agent.display_name} (${agent.computer_name} is offline)…`
          }
          rows={2}
          disabled={sending}
        />
        <Button variant="primary" type="submit" busy={sending} busyLabel="Sending…" disabled={!draft.trim()}>
          <Send size={14} aria-hidden="true" />
          {agent.online ? "Send" : "Queue"}
        </Button>
      </form>
    </section>
  );
}
