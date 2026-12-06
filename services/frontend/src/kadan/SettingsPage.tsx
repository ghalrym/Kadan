import { ArrowLeft, Bot, ChevronRight, Cpu, Laptop, Palette, Smartphone, SlidersHorizontal, SquareTerminal } from "lucide-react";
import { useState, type ComponentType } from "react";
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
  onSection: (section: SettingsSectionId) => void;
  onBackToGroupChat?: () => void;
  onOpenServerSettings?: () => void;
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
  onSection,
  onBackToGroupChat,
  onOpenServerSettings,
  onChanged,
}: Props) {
  const section = chosen ?? DEFAULT_SETTINGS_SECTION;
  const Section = SECTION_COMPONENTS[section];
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
        <span className="settings-head-section">{settingsSectionTitle(section)}</span>
      </ScreenHeader>
      <div className="page-inner settings-layout">
        <div className="settings-body">
          <nav className="settings-nav" aria-label="Settings sections">
            {SETTINGS_GROUPS.map((group) => (
              <div key={group.id} className="settings-nav-group">
                {group.title && <h2 className="settings-nav-heading">{group.title}</h2>}
                {SETTINGS_SECTIONS.filter((item) => item.group === group.id).map((item) => {
                  const Icon = SECTION_ICONS[item.id];
                  return (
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
                  );
                })}
              </div>
            ))}
          </nav>

          <div className="settings-section" role="region" aria-labelledby="settings-section-title">
            <header className="settings-section-header">
              <h2 id="settings-section-title" className="settings-section-title">
                {settingsSectionTitle(section)}
              </h2>
              <p className="settings-section-description">{settingsSectionDescription(section)}</p>
            </header>
            <Section
              key={section}
              desktopMode={desktopMode}
              desktopHost={desktopHost}
              status={status}
              linked={linked}
              onBackToGroupChat={onBackToGroupChat}
              onOpenServerSettings={onOpenServerSettings}
              onOpenSection={onSection}
              onChanged={onChanged}
            />
          </div>
        </div>
      </div>
    </section>
  );
}
