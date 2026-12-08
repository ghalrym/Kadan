import type { ConversationSummary } from "./types.ts";

/** Newest activity first, matching the service's ordering. */
export function sortConversations(rows: ConversationSummary[]): ConversationSummary[] {
  return [...rows].sort((a, b) =>
    b.updated_at.localeCompare(a.updated_at) || a.id.localeCompare(b.id));
}

/** The chat to open: the preferred one while it exists, else the latest. */
export function pickConversation(rows: ConversationSummary[], preferred: string | null): string | null {
  if (preferred && rows.some((row) => row.id === preferred)) return preferred;
  return sortConversations(rows)[0]?.id ?? null;
}
