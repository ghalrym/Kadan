/** Animated pet renderer for a remote computer's Kadan agent using its cached server sprite atlas. */

import { useEffect, useMemo, useState } from "react";
import Pet, { agentPet } from "./Pet.tsx";
import { usePetImage } from "./PetContext";
import type { PetState } from "./pet";
import {
  buildNetworkAgentPetSheet,
  getNetworkAgentPet,
  type NetworkAgentPetRecord,
  type NetworkAgentPublic,
} from "./networkAgents";

interface Props {
  agent: Pick<NetworkAgentPublic, "machine_id" | "pet_url" | "pet_hash" | "has_cached_pet">;
  state?: PetState;
  size?: number;
  className?: string;
}

export default function NetworkAgentPet({ agent, state = "idle", size = 28, className = "" }: Props) {
  const cacheKey = agent.has_cached_pet && agent.pet_url
    ? `${agent.machine_id}:${agent.pet_hash ?? ""}`
    : "";
  const [loaded, setLoaded] = useState<{ key: string; record: NetworkAgentPetRecord | null }>({
    key: "",
    record: null,
  });

  useEffect(() => {
    if (!cacheKey) return;
    let alive = true;
    void getNetworkAgentPet(agent.machine_id, agent.pet_hash).then((record) => {
      if (alive) setLoaded({ key: cacheKey, record });
    });
    return () => {
      alive = false;
    };
  }, [cacheKey, agent.machine_id, agent.pet_hash]);

  const record = cacheKey && loaded.key === cacheKey ? loaded.record : null;
  const sheet = useMemo(
    () => buildNetworkAgentPetSheet(agent, record),
    [agent.pet_url, agent.pet_hash, agent.has_cached_pet, record],
  );
  const image = usePetImage(sheet);
  const resolved = sheet && image.ready ? sheet : agentPet(agent.machine_id);

  return <Pet sheet={resolved} state={state} size={size} className={className} />;
}
