import { useState } from "react";
import AgentCard from "./AgentCard";
import type { AgentSettingsView } from "./agentSettings";
import type { GroupChatSummary } from "./community";
import type { DesktopServerState } from "./desktop";
import type { GroupChatDirectChat, GroupChatParticipant } from "./groupChat";
import { isParticipantActive } from "./groupChat";
import NetworkAgentPet from "./NetworkAgentPet";
import type { NetworkAgentPublic } from "./networkAgents";
import Pet from "./Pet.tsx";
import { useAgentPet, usePetRefSheet } from "./PetContext";
import type { PetState } from "./pet";
import type { Page } from "./Sidebar";
import type { SettingsAttention, SettingsSectionId } from "./settings/sections";
import type { Agent, Status } from "./types";

export interface SidebarPetStageProps {
  agent: Agent | null;
  page: Page;
  status: Status | null;
  busy?: boolean;
  heartbeatPulsing?: boolean;
  sleepPresence?: string | null;
  groupChat: GroupChatSummary | null;
  directChats: GroupChatDirectChat[];
  networkAgents?: NetworkAgentPublic[];
  rememberedAgentName?: string;
  attention?: SettingsAttention | null;
  serverConnection?: {
    state: DesktopServerState;
    localAgentEnabled?: boolean;
    retry: () => void;
    openSignIn: () => void;
  };
  onRetry?: () => void;
  onPage: (name: "chat" | "group-chat") => void;
  onOpenDirect: (participantId: string) => void;
  onOpenNetworkAgent?: (machineId: string) => void;
  onOpenSettings: (section: SettingsSectionId, view?: AgentSettingsView) => void;
  onEditPet: () => void;
}

function companionPresence(
  status: Status | null,
  pageName: Page["name"],
  serverDisconnected: boolean,
  serverState: DesktopServerState | undefined,
  attention: SettingsAttention | null | undefined,
  sleepPresence?: string | null,
  busy?: boolean,
): string {
  if (serverDisconnected) {
    return serverState === "auth_required" ? "Sign in to connect." : "Not connected.";
  }
  if (attention) return attention.message;
  if (sleepPresence) return sleepPresence;
  const hikari = status?.hikari;
  if (hikari?.state === "model_required") {
    if (hikari.download_state === "downloading") {
      // On 1:1 chat and Group Chat the composer's integrated readiness strip already displays exact percent.
      if (pageName === "chat" || pageName === "group-chat") return "Getting ready";
      const pct =
        typeof hikari.downloaded_bytes === "number" &&
        typeof hikari.total_bytes === "number" &&
        hikari.total_bytes > 0
          ? Math.min(100, Math.round((hikari.downloaded_bytes / hikari.total_bytes) * 100))
          : null;
      return pct !== null ? `Getting ready · ${pct}%` : "Getting ready…";
    }
    return "AI model needed";
  }
  if (hikari?.state === "unavailable") return "AI models paused";
  if (busy) return "Thinking…";
  return "Ready to chat";
}

function GroupStageParticipant({
  participant,
  networkAgent,
  localAgentKey,
  size,
  onSelect,
}: {
  participant: GroupChatParticipant;
  networkAgent?: NetworkAgentPublic;
  localAgentKey: string;
  size: number;
  onSelect: () => void;
}) {
  const localSheet = useAgentPet(participant.agent_key || localAgentKey);
  const externalSheet = usePetRefSheet(participant.pet);

  return (
    <button
      type="button"
      className="companion-group-member"
      aria-label={`Chat with ${participant.display_name}`}
      title={participant.display_name}
      onClick={onSelect}
    >
      <span className="companion-group-pet" aria-hidden="true">
        {participant.kind === "kadan_agent" && participant.machine_id ? (
          <NetworkAgentPet
            agent={networkAgent ?? { machine_id: participant.machine_id }}
            state="idle"
            size={size}
          />
        ) : (
          <Pet
            sheet={participant.kind === "kadan_agent" ? localSheet : externalSheet}
            state="idle"
            size={size}
            look
            grounded
            className="hero-pet"
          />
        )}
      </span>
      <span className="companion-group-name">{participant.display_name}</span>
    </button>
  );
}

function DirectStagePet({
  participant,
  onOpenCard,
  cardOpen,
  onCloseCard,
}: {
  participant: GroupChatParticipant;
  onOpenCard: () => void;
  cardOpen: boolean;
  onCloseCard: () => void;
}) {
  const sheet = usePetRefSheet(participant.pet);
  const presence = participant.description || "External agent";

  return (
    <div className="lookout">
      <button
        type="button"
        className="lookout-pet"
        aria-label={`Open ${participant.display_name}’s card`}
        title={participant.display_name}
        aria-expanded={cardOpen}
        aria-haspopup="dialog"
        onClick={onOpenCard}
      >
        <Pet sheet={sheet} state="idle" size={124} look grounded className="hero-pet" />
      </button>
      <div className="companion-meta">
        <span className="lookout-ledge">{participant.display_name}</span>
        <span className="companion-presence">{presence}</span>
      </div>
      {cardOpen && (
        <AgentCard
          agentName={participant.display_name}
          sheet={sheet}
          mood="idle"
          presence={presence}
          onClose={onCloseCard}
          note={
            participant.description ||
            `Private chat with ${participant.display_name}. Only you and ${participant.display_name} can see these messages.`
          }
        />
      )}
    </div>
  );
}

/**
 * Ever-present bottom-corner Living Pet Stage anchored in the Left Sidebar right beside the
 * composer. Unifies agent status and any required setup/reconnect action into one clean slot.
 */
export default function SidebarPetStage(props: SidebarPetStageProps) {
  const { agent, page, status, attention } = props;
  const key = agent?.key ?? "";
  const agentName = agent?.name || props.rememberedAgentName || "Kadan Agent";
  const sheet = useAgentPet(key);

  const pageKey = `${page.name}:${page.name === "direct" ? page.participantId : ""}`;
  const [cardState, setCardState] = useState<{ forKey: string; open: boolean }>({
    forKey: pageKey,
    open: false,
  });
  const cardOpen = cardState.forKey === pageKey && cardState.open;
  const setCardOpen = (next: boolean | ((prev: boolean) => boolean)) => {
    setCardState((prev) => {
      const current = prev.forKey === pageKey && prev.open;
      return {
        forKey: pageKey,
        open: typeof next === "function" ? next(current) : next,
      };
    });
  };

  const serverDisconnected = Boolean(
    props.serverConnection && props.serverConnection.state !== "connected",
  );
  const groupMembers = props.groupChat
    ? props.groupChat.participants.filter(isParticipantActive)
    : [];
  const activeDirect = page.name === "direct"
    ? props.directChats.find((chat) => chat.participant.id === page.participantId)?.participant ?? null
    : null;

  const downloading =
    status?.hikari?.state === "model_required" &&
    status.hikari.download_state === "downloading";
  const heroMood: PetState = serverDisconnected || downloading || props.heartbeatPulsing
    ? "waiting"
    : props.busy
      ? "running"
      : "idle";
  const presence = companionPresence(
    status,
    page.name,
    serverDisconnected,
    props.serverConnection?.state,
    attention,
    props.sleepPresence,
    props.busy,
  );

  const statusAction = serverDisconnected ? (
    props.serverConnection?.state === "auth_required" ? (
      <button type="button" className="companion-status-action" onClick={props.serverConnection.openSignIn}>
        Sign in
      </button>
    ) : (
      <button type="button" className="companion-status-action" onClick={props.onRetry ?? props.serverConnection?.retry}>
        Try again
      </button>
    )
  ) : attention?.action ? (
    <button
      type="button"
      className="companion-status-action"
      onClick={() => props.onOpenSettings(attention.action!.section)}
    >
      {attention.action.label}
    </button>
  ) : attention?.retry ? (
    <button type="button" className="companion-status-action" onClick={props.onRetry}>
      Try again
    </button>
  ) : null;

  return (
    <div className="sidebar-pet-stage desktop-only" aria-label="Active agent">
      {page.name === "group-chat" && groupMembers.length > 1 ? (
        <div className="companion-group-stage" aria-label="Group Chat agents">
          <div className="companion-group-pets">
            {groupMembers.map((participant) => (
              <GroupStageParticipant
                key={participant.id}
                participant={participant}
                networkAgent={
                  participant.machine_id
                    ? props.networkAgents?.find((a) => a.machine_id === participant.machine_id)
                    : undefined
                }
                localAgentKey={key}
                size={groupMembers.length <= 2 ? 86 : 70}
                onSelect={() => {
                  if (participant.kind === "kadan_agent") {
                    if (participant.machine_id && props.onOpenNetworkAgent) {
                      props.onOpenNetworkAgent(participant.machine_id);
                    } else {
                      props.onPage("chat");
                    }
                  } else {
                    props.onOpenDirect(participant.id);
                  }
                }}
              />
            ))}
          </div>
          <span className="companion-presence">Group Chat · {groupMembers.length} agents</span>
        </div>
      ) : activeDirect ? (
        <DirectStagePet
          participant={activeDirect}
          cardOpen={cardOpen}
          onOpenCard={() => setCardOpen((open) => !open)}
          onCloseCard={() => setCardOpen(false)}
        />
      ) : (
        <div className={`lookout ${props.busy ? "working" : ""}`}>
          <button
            type="button"
            className="lookout-pet"
            aria-label={`Open ${agentName}’s card`}
            title={agentName}
            aria-expanded={cardOpen}
            aria-haspopup="dialog"
            onClick={() => setCardOpen((open) => !open)}
          >
            <Pet sheet={sheet} state={heroMood} size={124} look={heroMood === "idle"} grounded className="hero-pet" />
          </button>
          <div className="companion-meta">
            <span className="lookout-ledge">
              {props.busy && <i aria-hidden="true" />}
              {agentName}
            </span>
            <span className="companion-presence" role={statusAction ? "status" : undefined}>
              {presence}
            </span>
            {statusAction}
          </div>
          {cardOpen && (
            <AgentCard
              agentName={agentName}
              sheet={sheet}
              mood={heroMood}
              presence={presence}
              onClose={() => setCardOpen(false)}
              onOpenSettings={() => {
                setCardOpen(false);
                props.onOpenSettings("your-agent");
              }}
              onSeeMemories={() => {
                setCardOpen(false);
                props.onOpenSettings("your-agent", "memories");
              }}
              onSeeDreamJournal={() => {
                setCardOpen(false);
                props.onOpenSettings("your-agent", "dream-journal");
              }}
              onEditPet={() => {
                setCardOpen(false);
                props.onEditPet();
              }}
            />
          )}
        </div>
      )}
    </div>
  );
}
