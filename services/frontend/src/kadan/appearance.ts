import { useEffect, useState } from "react";

/**
 * Settings › Appearance: how Kadan looks on this device. Saved in this browser or app window
 * only, so a phone and a desktop can each keep their own theme and text size.
 */

export type ThemePreference = "system" | "light" | "dark";
export type TextSize = "small" | "default" | "large" | "larger";
export type WorkSteps = "shown" | "collapsed";

export interface Appearance {
  theme: ThemePreference;
  textSize: TextSize;
  reduceMotion: boolean;
  /** Whether a task's steps show while it runs and after it finishes, or stay folded into one line. */
  workSteps: WorkSteps;
}

export const DEFAULT_APPEARANCE: Appearance = {
  theme: "system",
  textSize: "default",
  reduceMotion: false,
  workSteps: "shown",
};

export const APPEARANCE_KEY = "kadan:appearance";
/** Fired on window whenever the appearance changes. */
export const APPEARANCE_CHANGE_EVENT = "kadan:appearance-change";
const CHANGE_EVENT = APPEARANCE_CHANGE_EVENT;

const THEMES: readonly ThemePreference[] = ["system", "light", "dark"];
const TEXT_SIZES: readonly TextSize[] = ["small", "default", "large", "larger"];
const WORK_STEPS: readonly WorkSteps[] = ["shown", "collapsed"];

function pick<T extends string>(value: unknown, allowed: readonly T[], fallback: T): T {
  return allowed.includes(value as T) ? (value as T) : fallback;
}

/** Reads the saved appearance, falling back to the defaults for anything missing or unreadable. */
export function parseAppearance(raw: string | null | undefined): Appearance {
  let saved: Record<string, unknown> = {};
  try {
    const parsed: unknown = raw ? JSON.parse(raw) : null;
    if (parsed && typeof parsed === "object" && !Array.isArray(parsed)) saved = parsed as Record<string, unknown>;
  } catch {
    // A damaged value falls back to the defaults.
  }
  return {
    theme: pick(saved.theme, THEMES, DEFAULT_APPEARANCE.theme),
    textSize: pick(saved.textSize, TEXT_SIZES, DEFAULT_APPEARANCE.textSize),
    reduceMotion: saved.reduceMotion === true,
    workSteps: pick(saved.workSteps, WORK_STEPS, DEFAULT_APPEARANCE.workSteps),
  };
}

export function readAppearance(): Appearance {
  try {
    return parseAppearance(typeof localStorage !== "undefined" ? localStorage.getItem(APPEARANCE_KEY) : null);
  } catch {
    return DEFAULT_APPEARANCE;
  }
}

function systemPrefersLight(): boolean {
  return typeof matchMedia === "function" && matchMedia("(prefers-color-scheme: light)").matches;
}

/** The palette actually shown: System follows the computer's light or dark setting. */
export function resolvedTheme(theme: ThemePreference, prefersLight = systemPrefersLight()): "light" | "dark" {
  if (theme === "system") return prefersLight ? "light" : "dark";
  return theme;
}

/** Puts the appearance on <html>, where the stylesheet reads it. */
export function applyAppearance(appearance: Appearance, root: HTMLElement = document.documentElement): void {
  root.dataset.theme = resolvedTheme(appearance.theme);
  if (appearance.textSize === "default") delete root.dataset.textSize;
  else root.dataset.textSize = appearance.textSize;
  if (appearance.reduceMotion) root.dataset.motion = "reduced";
  else delete root.dataset.motion;
  root.style.colorScheme = root.dataset.theme;
}

export function saveAppearance(appearance: Appearance): void {
  try {
    localStorage.setItem(APPEARANCE_KEY, JSON.stringify(appearance));
  } catch {
    // Appearance still applies for this visit when storage is unavailable.
  }
  applyAppearance(appearance);
  window.dispatchEvent(new CustomEvent(CHANGE_EVENT));
}

/** True when motion should be kept to a minimum, by this setting or the computer's own. */
export function prefersReducedMotion(): boolean {
  if (typeof document !== "undefined" && document.documentElement.dataset.motion === "reduced") return true;
  return typeof matchMedia === "function" && matchMedia("(prefers-reduced-motion: reduce)").matches;
}

/**
 * Applies the saved appearance and keeps it current: follows the computer's light or dark
 * switch while the theme is System, and changes saved in another window.
 */
export function watchAppearance(): () => void {
  const apply = () => applyAppearance(readAppearance());
  apply();
  const media = typeof matchMedia === "function" ? matchMedia("(prefers-color-scheme: light)") : null;
  const onStorage = (event: StorageEvent) => {
    if (event.key === APPEARANCE_KEY) {
      apply();
      window.dispatchEvent(new CustomEvent(CHANGE_EVENT));
    }
  };
  media?.addEventListener?.("change", apply);
  window.addEventListener("storage", onStorage);
  return () => {
    media?.removeEventListener?.("change", apply);
    window.removeEventListener("storage", onStorage);
  };
}

/** The current appearance, updated whenever it changes. */
export function useAppearance(): [Appearance, (next: Appearance) => void] {
  const [appearance, setAppearance] = useState(readAppearance);
  useEffect(() => {
    const onChange = () => setAppearance(readAppearance());
    window.addEventListener(CHANGE_EVENT, onChange);
    return () => window.removeEventListener(CHANGE_EVENT, onChange);
  }, []);
  return [
    appearance,
    (next: Appearance) => {
      setAppearance(next);
      saveAppearance(next);
    },
  ];
}
