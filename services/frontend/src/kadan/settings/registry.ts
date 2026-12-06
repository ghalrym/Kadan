import type { ComponentType } from "react";
import AdvancedSection from "./AdvancedSection";
import AiModelsSection from "./AiModelsSection";
import AppearanceSection from "./AppearanceSection";
import CodingToolsSection from "./CodingToolsSection";
import ComputersSection from "./ComputersSection";
import RemoteAccessSection from "./RemoteAccessSection";
import YourAgentSection from "./YourAgentSection";
import type { SettingsSectionId } from "./sections";
import type { SettingsSectionProps } from "./types";

/** The component that renders each Settings section. Titles and order live in `sections.ts`. */
export const SECTION_COMPONENTS: Record<SettingsSectionId, ComponentType<SettingsSectionProps>> = {
  "your-agent": YourAgentSection,
  appearance: AppearanceSection,
  "ai-models": AiModelsSection,
  "coding-tools": CodingToolsSection,
  computers: ComputersSection,
  "remote-access": RemoteAccessSection,
  advanced: AdvancedSection,
};
