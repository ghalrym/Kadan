import { useEffect, useRef, useState } from "react";
import { Trash2 } from "lucide-react";
import { deleteConfirmed } from "./agentSettings";
import { agentPath, api } from "./api";
import { busyLabel } from "./confirmLabels";
import Dialog from "./Dialog";
import ProblemMessage from "./ProblemMessage";
import type { Agent } from "./types";

interface Props {
  agent: Agent;
  onDeleted: () => void;
  onClose: () => void;
}

export function clearAgentStorage(agentKey: string) {
  const prefixes = [
    `kadan.draft.${agentKey}`,
    `kadan.memory-draft.${agentKey}.`,
    `kadan.attachments.${agentKey}.`,
  ];
  const keys: string[] = [];
  for (let i = 0; i < sessionStorage.length; i++) {
    const key = sessionStorage.key(i);
    if (key && prefixes.some((prefix) => key === prefix || key.startsWith(prefix))) {
      keys.push(key);
    }
  }
  for (const key of keys) sessionStorage.removeItem(key);
}

/** Asks for the agent's name, in any letter case, before permanently deleting the agent and all its data. */
export default function DeleteAgent({ agent, onDeleted, onClose }: Props) {
  const active = useRef(true);
  const pending = useRef(false);
  const [confirmation, setConfirmation] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<unknown>("");
  const matched = deleteConfirmed(confirmation, agent.name);

  useEffect(() => {
    active.current = true;
    return () => { active.current = false; };
  }, []);

  function close() {
    if (pending.current) return;
    active.current = false;
    onClose();
  }

  async function submit(event: React.FormEvent) {
    event.preventDefault();
    if (pending.current || !matched) return;
    pending.current = true;
    setBusy(true);
    setError("");
    try {
      await api<void>(agentPath(agent.key), undefined, "DELETE");
      clearAgentStorage(agent.key);
      if (!active.current) return;
      onDeleted();
      onClose();
    } catch (e) {
      if (active.current) setError(e);
    } finally {
      pending.current = false;
      if (active.current) setBusy(false);
    }
  }

  return (
    <Dialog title={`Delete “${agent.name}”?`} onClose={close} busy={busy} className="delete-agent">
      <form onSubmit={submit}>
        <p className="field-hint">
          This deletes {agent.name}, along with its memories, chat history, personality, Space
          items and pets. This can't be undone.
        </p>
        <label>
          Type “{agent.name}” to confirm
          <input
            autoFocus
            required
            autoComplete="off"
            spellCheck={false}
            value={confirmation}
            disabled={busy}
            onChange={(event) => setConfirmation(event.target.value)}
          />
        </label>
        <ProblemMessage error={error} />
        <div className="form-actions">
          <button type="button" disabled={busy} onClick={close}>Cancel</button>
          <button className="button danger" disabled={busy || !matched}>
            <Trash2 size={15} />
            {busy ? busyLabel("Delete") : "Delete"}
          </button>
        </div>
      </form>
    </Dialog>
  );
}
