/** Animated pet renderer for any Kadan agent on the network using its server-cached sprite atlas. */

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
  agent: Pick<NetworkAgentPublic, "machine_id"> &
    Partial<Pick<NetworkAgentPublic, "pet_url" | "pet_hash" | "has_cached_pet">>;
  state?: PetState;
  size?: number;
  className?: string;
}

export default function NetworkAgentPet({ agent, state = "idle", size = 28, className = "" }: Props) {
  const shouldFetch = agent.has_cached_pet !== false;
  const effectivePetUrl =
    agent.pet_url ?? `/kadan/api/network/agents/${encodeURIComponent(agent.machine_id)}/pet/sprite.png`;
  const cacheKey = shouldFetch ? `${agent.machine_id}:${agent.pet_hash ?? ""}` : "";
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
    () =>
      buildNetworkAgentPetSheet(
        {
          pet_url: effectivePetUrl,
          pet_hash: agent.pet_hash ?? record?.pet_hash ?? null,
          has_cached_pet: agent.has_cached_pet ?? Boolean(record?.has_sprite),
        },
        record,
      ),
    [effectivePetUrl, agent.pet_hash, agent.has_cached_pet, record],
  );
  const image = usePetImage(sheet);
  const resolved = sheet && image.ready ? sheet : agentPet(agent.machine_id);

  return <Pet sheet={resolved} state={state} size={size} className={className} />;
}
