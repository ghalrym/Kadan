import { createContext } from "react";
import { agentPath, api } from "./api";
import { saveProfile, type PetRef, type UserProfile } from "./profile";
import type { Agent, PetJob } from "./types";

/** The parts of **Your agent** that open on their own page inside the section. */
export type AgentSettingsView = "memories" | "history" | "trash" | "dream-journal";

/** What the app hands the **Your agent** Settings section. */
export interface AgentSettings {
  agent: Agent | null;
  profile: UserProfile;
  /** The agent's currently active custom pet, or null when using the default pet. */
  selectedPet: PetJob | null;
  /** Scope key for the active machine + agent so switching agents reloads pets cleanly. */
  petScopeKey?: string;
  /** A part another screen asked to open, such as **See memories** on the agent card. */
  view: AgentSettingsView | null;
  /** Clears `view` once the section has opened it. */
  onViewShown: () => void;
  onAgentUpdated: (agent: Agent) => void;
  onAgentDeleted: () => void;
  onProfileSaved: (profile: UserProfile) => void;
  onSelectAgentPet: (id: string | null) => Promise<void>;
  onRefreshAgentPet: () => Promise<void>;
  onEditUserPet: () => void;
}

export const AgentSettingsContext = createContext<AgentSettings | null>(null);

/** Deleting the agent needs its name typed; letter case and outer spaces don't matter. */
export function deleteConfirmed(typed: string, name: string): boolean {
  const wanted = name.trim().toLocaleLowerCase();
  return wanted !== "" && typed.trim().toLocaleLowerCase() === wanted;
}

/**
 * Saves a new name for the agent. When the save fails, the agent is read again so the
 * next try starts from the name saved elsewhere; what the person typed is theirs to keep.
 */
export async function saveAgentName(agent: Agent, name: string): Promise<{ agent: Agent; error?: unknown }> {
  try {
    return { agent: await api<Agent>(agentPath(agent.key), { name, expected_name: agent.name }, "PUT") };
  } catch (error) {
    const current = await api<Agent>(agentPath(agent.key)).catch(() => agent);
    // The save may have gone through even though its answer never arrived.
    return current.name === name ? { agent: current } : { agent: current, error };
  }
}

/**
 * Saves the person's profile. A failed save reads the profile again and tries once more,
 * so a change made on another device doesn't stop this one.
 */
export async function saveProfileRetrying(
  profile: UserProfile,
  change: { display_name?: string; pet?: PetRef; clear_pet?: boolean },
): Promise<UserProfile> {
  try {
    return await saveProfile(profile, change);
  } catch (error) {
    const current = await api<UserProfile>("/profile").catch(() => null);
    if (!current) throw error;
    if (change.display_name !== undefined && current.display_name === change.display_name) return current;
    return saveProfile(current, change);
  }
}
