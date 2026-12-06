import { Monitor, Moon, Sun } from "lucide-react";
import type { ReactNode } from "react";
import { useAppearance, type TextSize, type ThemePreference } from "../appearance";
import { Choice } from "../ui";
import type { SettingsSectionProps } from "./types";

const THEMES: { value: ThemePreference; label: string; hint: string; icon: ReactNode }[] = [
  { value: "system", label: "Match computer", hint: "Follows your computer's light or dark setting.", icon: <Monitor size={16} aria-hidden="true" /> },
  { value: "light", label: "Light", hint: "Dark text on a light background.", icon: <Sun size={16} aria-hidden="true" /> },
  { value: "dark", label: "Dark", hint: "Light text on a dark background.", icon: <Moon size={16} aria-hidden="true" /> },
];

const TEXT_SIZES: { value: TextSize; label: string }[] = [
  { value: "small", label: "Small" },
  { value: "default", label: "Default" },
  { value: "large", label: "Large" },
  { value: "larger", label: "Larger" },
];

/** Settings › Appearance: theme, text size, motion and how much of a task's work shows. Saved on this device. */
export default function AppearanceSection(_props: SettingsSectionProps) {
  const [appearance, setAppearance] = useAppearance();

  return (
    <>
      <section className="page-card settings-card" aria-labelledby="appearance-theme">
        <header>
          <h3 id="appearance-theme">Theme</h3>
          <p>{THEMES.find((theme) => theme.value === appearance.theme)?.hint}</p>
        </header>
        <div className="theme-options" role="radiogroup" aria-labelledby="appearance-theme">
          {THEMES.map((theme) => (
            <button
              key={theme.value}
              type="button"
              role="radio"
              aria-checked={appearance.theme === theme.value}
              className={`theme-option ${appearance.theme === theme.value ? "selected" : ""}`}
              onClick={() => setAppearance({ ...appearance, theme: theme.value })}
            >
              <span className={`theme-preview is-${theme.value}`} aria-hidden="true">
                <span className="theme-preview-side" />
                <span className="theme-preview-main">
                  <span className="theme-preview-line" />
                  <span className="theme-preview-line short" />
                  <span className="theme-preview-bubble" />
                </span>
              </span>
              <span className="theme-option-label">
                {theme.icon}
                {theme.label}
              </span>
            </button>
          ))}
        </div>
      </section>

      <section className="page-card settings-card" aria-labelledby="appearance-text">
        <div className="settings-row appearance-row">
          <div className="settings-setting-text">
            <h3 id="appearance-text">Text size</h3>
            <span className="field-hint">Makes words across Kadan bigger or smaller.</span>
          </div>
          <Choice<TextSize>
            label="Text size"
            value={appearance.textSize}
            options={TEXT_SIZES}
            onChange={(textSize) => setAppearance({ ...appearance, textSize })}
          />
        </div>
        <p className="appearance-sample">
          This is how messages and settings will look. You can change it any time.
        </p>
      </section>

      <section className="page-card settings-card appearance-switches" aria-label="Motion, sidebar and tasks">
        <label className="switch-row">
          <span className="settings-setting-text">
            <strong>Reduce motion</strong>
            <span className="field-hint">Turns off sliding, bouncing, and animated pets.</span>
          </span>
          <input
            type="checkbox"
            checked={appearance.reduceMotion}
            onChange={(event) => setAppearance({ ...appearance, reduceMotion: event.target.checked })}
          />
        </label>
      </section>
      <p className="field-hint">These choices are saved on this device only.</p>
    </>
  );
}
