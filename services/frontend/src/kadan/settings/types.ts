import type { Status } from "../types";
import type { SettingsSectionId } from "./sections";

/** What the Settings page hands every section. A section loads its own data when it opens. */
export interface SettingsSectionProps {
  desktopMode: boolean;
  desktopHost?: string;
  status: Status | null;
  /** True when another screen linked straight to this section. */
  linked: boolean;
  /** Set when the person came from Group Chat; shows **Back to Group Chat**. */
  onBackToGroupChat?: () => void;
  /** Opens "Where should Kadan run?" (desktop app only). */
  onOpenServerSettings?: () => void;
  /** Called after switching between "This computer" and "Another computer" inline (desktop app only). */
  onServerConnected?: (nextHost: string) => void;
  /** Shows another Settings section. */
  onOpenSection: (id: SettingsSectionId) => void;
  /** Opens Regular Chat (Chats sidebar mode + Regular Chat view). */
  onOpenChats?: () => void;
  /** Opens Space. */
  onOpenSpace?: () => void;
  /** Opens Sites. */
  onOpenSites?: () => void;
  /** Tells the app that tasks or folders changed. */
  onChanged: () => void;
}
