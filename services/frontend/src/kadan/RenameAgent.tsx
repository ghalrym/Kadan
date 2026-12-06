import { useEffect, useRef, useState } from "react";
import { saveAgentName } from "./agentSettings";
import ProblemMessage from "./ProblemMessage";
import { retryable } from "./problem";
import type { Agent } from "./types";
import { Button } from "./ui";

interface Props {
  agent: Agent;
  disabled?: boolean;
  onUpdated: (agent: Agent) => void;
}

/** The agent's name: one field and **Save**. A name changed elsewhere loads quietly and keeps what was typed. */
export default function RenameAgent({ agent, disabled = false, onUpdated }: Props) {
  const active = useRef(true);
  const pending = useRef(false);
  const shown = useRef(agent.name);
  const [name, setName] = useState(agent.name);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<unknown>("");

  useEffect(() => {
    active.current = true;
    return () => { active.current = false; };
  }, []);
  useEffect(() => {
    // Follow a new saved name unless the person has typed their own.
    const previous = shown.current;
    shown.current = agent.name;
    setName((current) => (current.trim() === previous ? agent.name : current));
  }, [agent.name]);

  const trimmed = name.trim();
  // **Try again** saves what is typed now against the name saved now.
  const latest = useRef({ agent, name: trimmed });
  useEffect(() => { latest.current = { agent, name: trimmed }; });

  async function save(event?: React.FormEvent) {
    event?.preventDefault();
    const current = event ? { agent, name: trimmed } : latest.current;
    if (pending.current || !current.name || current.name === current.agent.name) return;
    pending.current = true;
    setBusy(true);
    setError("");
    const result = await saveAgentName(current.agent, current.name);
    pending.current = false;
    if (!active.current) return;
    setBusy(false);
    onUpdated(result.agent);
    if (result.error) setError(retryable(result.error, () => void save()));
  }

  const dirty = Boolean(trimmed && trimmed !== agent.name);

  return (
    <form className="agent-name-form" onSubmit={save}>
      <div className="agent-name-row">
        <label>
          Name
          <input required maxLength={500} value={name} disabled={busy || disabled}
            onChange={(event) => setName(event.target.value)} />
        </label>
        {(busy || dirty) && (
          <Button variant="primary" type="submit" busy={busy} disabled={disabled || !dirty}>
            Save
          </Button>
        )}
      </div>
      <ProblemMessage error={error} about={{ item: "agent" }} retrying={busy} onDismiss={() => setError("")} />
    </form>
  );
}
