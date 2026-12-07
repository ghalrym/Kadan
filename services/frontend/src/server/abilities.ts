import type { CapabilityModel, CheckpointStatus } from "../hikari/api/settings";
import { downloadState, isQwen4ModelId, qwen4Parts, remainingDownloadBytes } from "../hikari/api/settings";
import type { StatusTone } from "../kadan/ui";

const QWEN4_SIZE_LABEL = {
  q2: "Compact",
  q4: "Standard",
  q8: "Higher quality",
} as const;

const QWEN4_MEMORY_LABEL = {
  q4: "Balanced memory",
  q8: "Higher accuracy memory",
} as const;

/** What each AI model lets Kadan do, in the words a person would use. */
export const ABILITY_TEXT: Record<string, { name: string; description: string }> = {
  "inkling-2-mini": { name: "Chat & thinking", description: "Writes replies, works on tasks and makes decisions." },
  "qwen3.5-2b-q4-k-m": { name: "Quick decisions", description: "Runs automatic check-ins, memory checks and pet moods locally on your CPU." },
  "flux.2-klein-4b": { name: "Images", description: "Makes and edits pictures." },
  "qwen3-asr-1.7b": { name: "Dictation", description: "Turns what you say into text." },
  "qwen-tts-1.7b-custom": { name: "Reading aloud", description: "Reads text out loud." },
};

export type AbilityState = "ready" | "needs_download" | "waiting" | "downloading" | "failed" | "not_running";

export interface Ability {
  id: string;
  name: string;
  description: string;
  state: AbilityState;
  /** Download progress from 0 to 100 while downloading. */
  progress: number;
  /** The model's own name, shown small for people who want to know. */
  modelName: string;
  sizeBytes: number;
  remainingBytes: number;
  error: string | null;
  model: CheckpointStatus | null;
}

/** The catalog marks some checkpoints experimental; here they are the defaults. */
export const modelName = (model: CheckpointStatus | null) => {
  if (!model) return "";
  if (isQwen4ModelId(model.id)) {
    const { size, memoryDetail } = qwen4Parts(model.id);
    return `Qwen 4 35B (${QWEN4_SIZE_LABEL[size]}, ${QWEN4_MEMORY_LABEL[memoryDetail]})`;
  }
  return (model.display_name ?? model.id).replace(/ \(experimental\)$/, "");
};

export const modelSize = (model: CheckpointStatus | null) => (model ? model.total_bytes || model.estimated_bytes : 0);

export function toAbility({ capability, model }: CapabilityModel): Ability {
  const text = ABILITY_TEXT[capability.id] ?? { name: capability.label, description: "" };
  const download = downloadState(model);
  const size = modelSize(model);
  const state: AbilityState =
    download === "complete" ? "ready"
      : download === "not_downloaded" ? "needs_download"
        : download === "queued" ? "waiting"
          : download === "downloading" ? "downloading"
            : download === "failed" ? "failed"
              : "not_running";
  return {
    id: capability.id,
    ...text,
    state,
    progress: model && size && download === "downloading" ? Math.min(100, Math.floor((model.downloaded_bytes / size) * 100)) : 0,
    modelName: modelName(model),
    sizeBytes: size,
    remainingBytes: remainingDownloadBytes(model),
    error: model?.error ?? null,
    model,
  };
}

export const STATE_LABEL: Record<AbilityState, string> = {
  ready: "Ready",
  needs_download: "Needs download",
  waiting: "Waiting to download",
  downloading: "Downloading",
  failed: "Download stopped",
  not_running: "Can't check",
};

export const STATE_TONE: Record<AbilityState, StatusTone> = {
  ready: "ok",
  needs_download: "warn",
  waiting: "busy",
  downloading: "busy",
  failed: "problem",
  not_running: "problem",
};

/** The one status line at the top of AI models in Settings. */
export function modelsSummary(abilities: Ability[]): { tone: StatusTone; title: string; detail: string } {
  const ready = abilities.filter((ability) => ability.state === "ready").length;
  const count = `${ready} of ${abilities.length} abilities are ready.`;
  if (abilities.length && ready === abilities.length) {
    return { tone: "ok", title: "Everything is ready", detail: "Your AI agent can chat, make images, take dictation and read aloud." };
  }
  if (abilities.some((ability) => ability.state === "downloading" || ability.state === "waiting")) {
    return { tone: "busy", title: "Downloading…", detail: `${count} You can keep using Kadan.` };
  }
  return { tone: "warn", title: "More downloads needed", detail: count };
}
