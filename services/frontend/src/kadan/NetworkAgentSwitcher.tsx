/** Compact bar to pick which computer's Kadan agent is shown in Space, Plugins, Routines, or Settings. */

import type { NetworkAgentPublic } from "./networkAgents";
import { StatusPill } from "./ui";

interface Props {
  agents: NetworkAgentPublic[];
  selectedMachineId: string | null;
  onSelect: (machineId: string) => void;
  label?: string;
}

export default function NetworkAgentSwitcher({
  agents,
  selectedMachineId,
  onSelect,
  label = "Computer",
}: Props) {
  if (agents.length <= 1) return null;
  const active =
    agents.find((a) => a.machine_id === selectedMachineId) ?? agents[0];

  return (
    <div className="network-agent-switcher" role="region" aria-label={label}>
      <span className="network-agent-switcher-label">{label}:</span>
      <div className="network-agent-switcher-pills" role="tablist" aria-label={label}>
        {agents.map((agent) => {
          const selected = agent.machine_id === active.machine_id;
          return (
            <button
              key={agent.machine_id}
              type="button"
              role="tab"
              aria-selected={selected}
              className={`network-agent-pill ${selected ? "selected" : ""}`}
              onClick={() => onSelect(agent.machine_id)}
            >
              <span>{agent.effective_display_name}</span>
              {!agent.online && (
                <StatusPill tone="muted">Offline</StatusPill>
              )}
            </button>
          );
        })}
      </div>
    </div>
  );
}
