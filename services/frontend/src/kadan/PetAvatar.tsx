import type { CSSProperties } from "react";
import type { GroupChatParticipant } from "./groupChat";
import NetworkAgentPet from "./NetworkAgentPet";
import Pet from "./Pet.tsx";
import { agentHue, type PetSheet, type PetState } from "./pet";
import { useAgentPet, usePetRefSheet } from "./PetContext";
import { USER_SEED, type PetRef, type UserProfile } from "./profile";

interface Props {
  sheet: PetSheet;
  /** Stable colour seed so people with the default pet still look different. */
  seed: string;
  size?: number;
  state?: PetState;
  className?: string;
}

/** A pet framed in its owner's colour, used wherever people appear as avatars. */
export default function PetAvatar({ sheet, seed, size = 36, state = "idle", className = "" }: Props) {
  const style = { "--avatar-h": agentHue(seed), "--avatar-size": `${size}px` } as CSSProperties;
  return (
    <span className={`pet-avatar ${className}`} style={style} aria-hidden="true">
      <Pet sheet={sheet} state={state} size={Math.round(size * 0.94)} />
    </span>
  );
}

/**
 * The person's avatar: their chosen pet, or until they choose one, their initial in a tile so they
 * never look like their agent.
 */
export function UserAvatar({ profile, ...rest }: { profile: UserProfile } & Omit<Props, "sheet" | "seed">) {
  if (!profile.pet) return <UserMonogram name={profile.display_name} size={rest.size} className={rest.className} />;
  return <UserPetAvatar pet={profile.pet} {...rest} />;
}

function UserPetAvatar({ pet, ...rest }: { pet: PetRef } & Omit<Props, "sheet" | "seed">) {
  return <PetAvatar sheet={usePetRefSheet(pet)} seed={USER_SEED} {...rest} />;
}

function UserMonogram({ name, size = 36, className = "" }: { name: string; size?: number; className?: string }) {
  const initial = Array.from(name.trim())[0]?.toUpperCase() ?? "";
  const style = { "--avatar-h": agentHue(USER_SEED), "--avatar-size": `${size}px` } as CSSProperties;
  return (
    <span className={`pet-avatar user-monogram ${className}`} style={style} aria-hidden="true">
      {initial}
    </span>
  );
}

function AgentAvatar({ agentKey, ...rest }: { agentKey: string } & Omit<Props, "sheet" | "seed">) {
  return <PetAvatar sheet={useAgentPet(agentKey)} seed={agentKey} {...rest} />;
}

function MachineAgentAvatar({
  machineId,
  size = 36,
  state = "idle",
  className = "",
}: { machineId: string } & Omit<Props, "sheet" | "seed">) {
  const style = { "--avatar-h": agentHue(machineId), "--avatar-size": `${size}px` } as CSSProperties;
  return (
    <span className={`pet-avatar ${className}`} style={style} aria-hidden="true">
      <NetworkAgentPet agent={{ machine_id: machineId }} state={state} size={Math.round(size * 0.94)} />
    </span>
  );
}

function BorrowedAvatar({ pet, seed, ...rest }: { pet: PetRef | null; seed: string } & Omit<Props, "sheet" | "seed">) {
  return <PetAvatar sheet={usePetRefSheet(pet)} seed={seed} {...rest} />;
}

/** Kadan's agents show their own per-computer pets; other agents show the pet assigned to them in Group Chat. */
export function ParticipantAvatar({ participant, ...rest }: {
  participant: Pick<GroupChatParticipant, "kind" | "agent_key" | "handle" | "pet" | "machine_id">;
} & Omit<Props, "sheet" | "seed">) {
  if (participant.kind === "kadan_agent") {
    if (participant.machine_id) {
      return <MachineAgentAvatar machineId={participant.machine_id} {...rest} />;
    }
    if (participant.agent_key) {
      return <AgentAvatar agentKey={participant.agent_key} {...rest} />;
    }
  }
  return <BorrowedAvatar pet={participant.pet} seed={participant.handle} {...rest} />;
}
