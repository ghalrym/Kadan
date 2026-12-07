import type { PetState } from "./pet";
import type { PetExpressionState } from "./types";

export interface ChatPetExpression {
  expression?: PetExpressionState | null;
  conversationId?: string;
  heartbeatPulsing?: boolean;
  pulseUntil?: string | null;
  activeRun?: boolean;
}

export function resolveChatPetState(
  resting: PetState,
  { expression, conversationId, heartbeatPulsing, pulseUntil, activeRun }: ChatPetExpression,
  now: number,
): PetState {
  const live = expression && Date.parse(expression.expires_at) > now ? expression : null;
  if (live && (live.source === "sleep" || ["drowsy", "sleeping", "dreaming"].includes(live.state))) {
    return live.state;
  }
  if (live?.source === "activity") {
    if (resting === "idle" || ((activeRun || resting === "running") && ["reading", "writing"].includes(live.state))) {
      return live.state;
    }
  }
  if (resting !== "idle") return resting;
  if (live?.source === "decision" && (!live.conversation_id || live.conversation_id === conversationId)) {
    return live.state;
  }
  return heartbeatPulsing && (!pulseUntil || Date.parse(pulseUntil) > now) ? "waiting" : "idle";
}

export function nextPetExpiry(now: number, ...deadlines: (string | null | undefined)[]) {
  return Math.min(...deadlines.map(deadline => Date.parse(deadline ?? "")).filter(time => time > now));
}

export function resolvePetReaction(resting: PetState, reaction: PetState | undefined, idleOnly: boolean): PetState {
  return reaction && (!idleOnly || resting === "idle") ? reaction : resting;
}
