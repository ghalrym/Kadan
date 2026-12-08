import { ArrowLeft, Bot, ChevronRight, Cpu, Laptop, Palette, Smartphone, SlidersHorizontal, SquareTerminal } from "lucide-react";
import { useState, type ComponentType } from "react";
import type { NetworkAgentPublic } from "./networkAgents";
import { UserAvatar } from "./PetAvatar";
import type { UserProfile } from "./profile";
import { SECTION_COMPONENTS } from "./settings/registry";
import {
  DEFAULT_SETTINGS_SECTION,
  SETTINGS_GROUPS,
  SETTINGS_SECTIONS,
  settingsSectionDescription,
  settingsSectionTitle,
  type SettingsSectionId,
} from "./settings/sections";
import type { Status } from "./types";
import { ScreenHeader } from "./ui";

interface Props {
  desktopMode: boolean;
  desktopHost?: string;
  status: Status | null;
  /**
   * The section to show. Settings opens at the first section when none is given; on a phone it
   * opens at the list of sections instead.
   */
  section?: SettingsSectionId;
  /** True when another screen linked straight to `section`. */
  linked?: boolean;
  networkAgents?: NetworkAgentPublic[];
  selectedMachineId?: string | null;
  onSelectMachine?: (machineId: string) => void;
  profile?: UserProfile;
  onProfile?: () => void;
  onSection: (section: SettingsSectionId) => void;
  onClose?: () => void;
  onBackToGroupChat?: () => void;
  onOpenServerSettings?: () => void;
  onServerConnected?: (nextHost: string) => void;
  onOpenChats?: () => void;
  onOpenSpace?: () => void;
  onOpenSites?: () => void;
  onChanged: () => void;
}

const SECTION_ICONS: Record<SettingsSectionId, ComponentType<{ size?: number; "aria-hidden"?: boolean }>> = {
  "your-agent": Bot,
  appearance: Palette,
  "ai-models": Cpu,
  "coding-tools": SquareTerminal,
  computers: Laptop,
  "remote-access": Smartphone,
  advanced: SlidersHorizontal,
};

/**
 * The Settings page: the grouped list of sections and the one being shown. Each section is its own
 * file. On a phone the list and the section are separate pages, with a back button between them.
 */
export default function SettingsPage({
  desktopMode,
  desktopHost,
  status,
  section: chosen,
  linked = false,
  networkAgents,
  selectedMachineId,
  onSelectMachine,
  profile,
  onProfile,
  onSection,
  onClose,
  onBackToGroupChat,
  onOpenServerSettings,
  onServerConnected,
  onOpenChats,
  onOpenSpace,
  onOpenSites,
  onChanged,
}: Props) {
  const section = chosen ?? DEFAULT_SETTINGS_SECTION;
  const Section = SECTION_COMPONENTS[section];
  const multiAgents = networkAgents && networkAgents.length > 1 ? networkAgents : null;
  const activeAgent = multiAgents
    ? multiAgents.find((a) => a.machine_id === selectedMachineId) ?? multiAgents[0]
    : null;
  const activeSectionTitle =
    section === "your-agent" && activeAgent
      ? `Your agent: ${activeAgent.effective_display_name}`
      : settingsSectionTitle(section);
  // Phones show one page at a time: the list, or the section picked from it.
  // Track which `chosen` prop the phone navigation state belongs to so an external
  // deep link (hash or in-app shortcut) opens the newly chosen section immediately.
  const [phoneNav, setPhoneNav] = useState<{
    forChosen: SettingsSectionId | undefined;
    page: "list" | "section";
  }>({ forChosen: chosen, page: chosen ? "section" : "list" });
  const phonePage = phoneNav.forChosen === chosen ? phoneNav.page : (chosen ? "section" : "list");

  return (
    <section className={`page settings-page is-phone-${phonePage}`} aria-labelledby="settings-title">
      <ScreenHeader
        id="settings-title"
        leading={
          <button type="button" className="icon screen-back settings-phone-back" aria-label="All settings"
            title="All settings" onClick={() => setPhoneNav({ forChosen: chosen, page: "list" })}>
            <ArrowLeft size={18} aria-hidden="true" />
          </button>
        }
      >
        <span className="settings-head-main">Settings</span>
        <span className="settings-head-section">{activeSectionTitle}</span>
      </ScreenHeader>
      <div className="page-inner settings-layout">
        <div className="settings-body">
          <aside className="settings-sidebar" aria-label="Settings navigation">
            <div className="settings-sidebar-head desktop-only">
              {onClose && (
                <button type="button" className="settings-back-btn" onClick={onClose}>
                  <ArrowLeft size={15} aria-hidden={true} />
                  <span>Back to Kadan</span>
                </button>
              )}
              <span className="settings-sidebar-title">Settings</span>
            </div>
            <nav className="settings-nav" aria-label="Settings sections">
              {SETTINGS_GROUPS.map((group) => (
                <div key={group.id} className="settings-nav-group">
                  {group.title && <h2 className="settings-nav-heading">{group.title}</h2>}
                  {SETTINGS_SECTIONS.filter((item) => item.group === group.id).flatMap((item) => {
                    const Icon = SECTION_ICONS[item.id];
                    if (item.id === "your-agent" && multiAgents) {
                      return multiAgents.map((netAgent) => {
                        const selected =
                          section === "your-agent" && netAgent.machine_id === activeAgent?.machine_id;
                        return (
                          <button
                            key={`your-agent:${netAgent.machine_id}`}
                            type="button"
                            className={selected ? "selected" : ""}
                            aria-current={selected ? "page" : undefined}
                            onClick={() => {
                              onSelectMachine?.(netAgent.machine_id);
                              onSection("your-agent");
                              setPhoneNav({ forChosen: "your-agent", page: "section" });
                            }}
                          >
                            <Icon size={16} aria-hidden={true} />
                            <span className="settings-nav-label">
                              Your agent: {netAgent.effective_display_name}
                            </span>
                            <ChevronRight className="settings-nav-chevron" size={16} aria-hidden={true} />
                          </button>
                        );
                      });
                    }
                    return [(
                      <button
                        key={item.id}
                        type="button"
                        className={item.id === section ? "selected" : ""}
                        aria-current={item.id === section ? "page" : undefined}
                        onClick={() => {
                          onSection(item.id);
                          setPhoneNav({ forChosen: item.id, page: "section" });
                        }}
                      >
                        <Icon size={16} aria-hidden={true} />
                        {item.title}
                        <ChevronRight className="settings-nav-chevron" size={16} aria-hidden={true} />
                      </button>
                    )];
                  })}
                </div>
              ))}
            </nav>
            {profile && onProfile && (
              <div className="settings-sidebar-foot">
                <button
                  type="button"
                  className="profile-link settings-profile-btn"
                  onClick={onProfile}
                  title="Your name and pet"
                >
                  <UserAvatar profile={profile} size={24} className="profile-link-pet" />
                  <span className="profile-link-name">
                    {profile.display_name.trim().toLowerCase() === "you" ? "Your profile" : profile.display_name}
                  </span>
                  {profile.display_name.trim().toLowerCase() !== "you" && (
                    <span className="agent-link-hint">Profile</span>
                  )}
                </button>
              </div>
            )}
          </aside>

          <div className="settings-section-scroll">
            <div className="settings-section" role="region" aria-labelledby="settings-section-title">
              <header className="settings-section-header">
                <h2 id="settings-section-title" className="settings-section-title">
                  {activeSectionTitle}
                </h2>
                <p className="settings-section-description">{settingsSectionDescription(section)}</p>
              </header>
              <Section
                key={section === "your-agent" && activeAgent ? `${section}:${activeAgent.machine_id}` : section}
                desktopMode={desktopMode}
                desktopHost={desktopHost}
                status={status}
                linked={linked}
                onBackToGroupChat={onBackToGroupChat}
                onOpenServerSettings={onOpenServerSettings}
                onServerConnected={onServerConnected}
                onOpenSection={onSection}
                onOpenChats={onOpenChats}
                onOpenSpace={onOpenSpace}
                onOpenSites={onOpenSites}
                onChanged={onChanged}
              />
            </div>
          </div>
        </div>
      </div>
    </section>
  );
}
