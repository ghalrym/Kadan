import { useCallback, useEffect, useRef, useState, useSyncExternalStore } from "react";
import { APPEARANCE_CHANGE_EVENT, prefersReducedMotion } from "./appearance";
import {
  CELL_RATIO,
  COLUMNS,
  ROWS,
  cellPosition,
  cycleLength,
  lookAngle,
  lookCell,
  sheetRows,
  resolvePetState,
  petSleepIndicator,
  type PetSheet,
  type PetState,
} from "./pet";

import { nextPetExpiry, resolveChatPetState, resolvePetReaction, type ChatPetExpression } from "./petExpression";

const DEFAULT_PET: PetSheet = {
  url: "/kadan-default-spritesheet.png",
  version: 3,
  pixelated: true,
};

/** The pet for an agent. Agents without a selected custom pet use Kadan's shipped default pet. */
export function agentPet(_key?: string): PetSheet {
  return DEFAULT_PET;
}

const reducedMotion = matchMedia("(prefers-reduced-motion: reduce)");
const subscribeMotion = (notify: () => void) => {
  reducedMotion.addEventListener("change", notify);
  window.addEventListener(APPEARANCE_CHANGE_EVENT, notify);
  return () => {
    reducedMotion.removeEventListener("change", notify);
    window.removeEventListener(APPEARANCE_CHANGE_EVENT, notify);
  };
};
const motionSnapshot = () => prefersReducedMotion();

// One shared pointer listener feeds every pet that follows the cursor.
const lookers = new Set<{ follow: (x: number, y: number) => void; stop: () => void }>();
let lastMove = 0;
addEventListener(
  "pointermove",
  (event) => {
    if (event.pointerType !== "mouse") return;
    lastMove = performance.now();
    for (const look of lookers) look.follow(event.clientX, event.clientY);
  },
  { passive: true },
);
const stopLooking = () => {
  for (const look of lookers) look.stop();
};
addEventListener("blur", stopLooking);
addEventListener("pointerout", (event) => {
  if (event.pointerType === "mouse" && event.relatedTarget === null) stopLooking();
});
const LOOK_HOLD_MS = 2400;

interface Props {
  sheet: PetSheet;
  state?: PetState;
  /** Display width in CSS pixels. Hatchlings stay crisp at multiples of 48. */
  size?: number;
  look?: boolean;
  /** Explicit look pose for reviewing a candidate atlas. */
  lookDirection?: number;
  /** Draw a ground shadow that reacts to jumps. */
  grounded?: boolean;
  className?: string;
}

export default function Pet({
  sheet,
  state = "idle",
  size = 96,
  look = false,
  lookDirection,
  grounded = false,
  className = "",
}: Props) {
  const element = useRef<HTMLSpanElement>(null);
  const looking = useRef(false);
  const reduceMotion = useSyncExternalStore(subscribeMotion, motionSnapshot);
  const resolvedState = resolvePetState(state, sheet.version);
  const { row, durations } = sheet.animations?.find((animation) => animation.name === resolvedState) ?? ROWS[resolvedState];

  useEffect(() => {
    const node = element.current;
    if (!node) return;
    const show = (column: number) => {
      if (!looking.current) node.style.backgroundPosition = cellPosition(row, column, sheet.version);
    };
    if (lookDirection !== undefined && sheet.version >= 2) {
      const cell = lookCell(lookDirection);
      node.style.backgroundPosition = cellPosition(cell.row, cell.column, sheet.version);
      return;
    }
    if (reduceMotion) {
      show(0);
      return;
    }
    let frame = 0;
    let timer = 0;
    const advance = () => {
      if (typeof document !== "undefined" && document.visibilityState === "hidden") return;
      show(frame);
      timer = window.setTimeout(() => {
        frame = (frame + 1) % durations.length;
        advance();
      }, durations[frame]);
    };
    const onVis = () => {
      clearTimeout(timer);
      if (document.visibilityState !== "hidden") advance();
    };
    if (typeof document !== "undefined") {
      document.addEventListener("visibilitychange", onVis);
    }
    advance();
    return () => {
      clearTimeout(timer);
      if (typeof document !== "undefined") {
        document.removeEventListener("visibilitychange", onVis);
      }
    };
  }, [row, durations, sheet.version, reduceMotion, lookDirection]);

  useEffect(() => {
    const node = element.current;
    if (!node || !look || sheet.version < 2 || state !== "idle" || reduceMotion || lookDirection !== undefined) return;
    let pending = 0;
    let release = 0;
    const stop = () => {
      cancelAnimationFrame(pending);
      clearTimeout(release);
      looking.current = false;
      node.style.backgroundPosition = cellPosition(row, 0, sheet.version);
    };
    const follow = (x: number, y: number) => {
      cancelAnimationFrame(pending);
      pending = requestAnimationFrame(() => {
        const box = node.getBoundingClientRect();
        const dx = x - (box.left + box.width / 2);
        const dy = y - (box.top + box.height / 2);
        clearTimeout(release);
        // Inside the pet's own box is the neutral deadzone.
        if (Math.hypot(dx, dy) < box.width * 0.6) return stop();
        const cell = lookCell(lookAngle(dx, dy));
        looking.current = true;
        node.style.backgroundPosition = cellPosition(cell.row, cell.column, sheet.version);
        release = window.setTimeout(() => {
          if (performance.now() - lastMove >= LOOK_HOLD_MS) stop();
        }, LOOK_HOLD_MS);
      });
    };
    const looker = { follow, stop };
    lookers.add(looker);
    return () => {
      lookers.delete(looker);
      stop();
    };
  }, [look, state, row, sheet.version, reduceMotion, lookDirection]);

  return (
    <span
      aria-hidden="true"
      className={`pet-frame ${grounded ? "grounded" : ""} ${className}`}
      data-state={resolvedState}
    >
      <span
        ref={element}
        className={`pet ${sheet.pixelated ? "pixelated" : ""}`}
        style={{
          width: size,
          height: Math.round(size * CELL_RATIO),
          backgroundImage: `url("${sheet.url}")`,
          backgroundSize: `${COLUMNS * 100}% ${sheetRows(sheet.version) * 100}%`,
        }}
      />
      {petSleepIndicator(state, sheet.version) && <span className="pet-sleep-indicator">Zzz</span>}
    </span>
  );
}

/** A resting pet state plus short reactions that play once and settle back. */
export function useMood(resting: PetState, expression: ChatPetExpression = {}, sheet?: PetSheet) {
  const [reaction, setReaction] = useState<{ state: PetState; until: number } | null>(null);
  const [now, setNow] = useState(Date.now);
  const clock = Math.max(now, Date.now());
  const state = resolveChatPetState(resting, expression, clock);
  const nextExpiry = nextPetExpiry(clock, expression.expression?.expires_at, expression.pulseUntil);

  useEffect(() => {
    if (!Number.isFinite(nextExpiry)) return;
    const delay = Math.min(2_147_483_647, Math.max(1, nextExpiry - Date.now() + 1));
    const timer = setTimeout(() => setNow(Date.now()), delay);
    return () => clearTimeout(timer);
  }, [nextExpiry, now]);

  useEffect(() => {
    if (!reaction) return;
    const priority = reaction.state === "failed" || reaction.state === "startled" || reaction.state === "stretching";
    const interrupted = state !== "idle" && !priority;
    const delay = interrupted ? 0 : Math.max(0, reaction.until - Date.now());
    const timer = setTimeout(() => setReaction(null), delay);
    return () => clearTimeout(timer);
  }, [reaction, state]);

  const patState = resolvePetState("happy", sheet?.version ?? 3);
  const patAnimation = sheet?.animations?.find(animation => animation.name === patState);
  const patCycle = patAnimation?.durations.reduce((sum, duration) => sum + duration, 0) ?? cycleLength(patState);
  const react = useCallback((state: PetState, loops = 1) => {
    const cycle = state === "happy" ? patCycle : cycleLength(state);
    setReaction({ state, until: Date.now() + cycle * loops });
  }, [patCycle, setReaction]);

  const activeReaction = reaction?.state;
  const isWakeReaction = activeReaction === "startled" || activeReaction === "stretching";
  const mood = resolvePetReaction(
    state,
    activeReaction,
    !isWakeReaction && (activeReaction !== "failed" || Boolean(expression.expression)),
  );
  return [mood, react, state] as const;
}
