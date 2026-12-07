import { useEffect, useLayoutEffect, useRef } from "react";
import { PawPrint, Settings } from "lucide-react";
import Pet from "./Pet.tsx";
import type { PetSheet, PetState } from "./pet";

/** Space kept between the card and the bottom of the window. */
const VIEWPORT_MARGIN = 16;

interface Props {
  agentName: string;
  sheet: PetSheet;
  mood: PetState;
  presence: string;
  onClose: () => void;
  /** Opens Settings › Your agent. */
  onOpenSettings?: () => void;
  /** Opens the agent's memories in Settings. */
  onSeeMemories?: () => void;
  /** Opens the agent's morning Dream Journal in Settings. */
  onSeeDreamJournal?: () => void;
  onEditPet?: () => void;
  note?: string;
}

/** The agent's contact card, opened from its pet: presence and the way to its settings. */
export default function AgentCard({
  agentName,
  sheet,
  mood,
  presence,
  onClose,
  onOpenSettings,
  onSeeMemories,
  onSeeDreamJournal,
  onEditPet,
  note,
}: Props) {
  const card = useRef<HTMLDivElement>(null);

  useEffect(() => {
    card.current?.focus();
    const outside = (event: PointerEvent) => {
      const target = event.target as Node;
      // The pet button toggles the card itself.
      if (!card.current?.parentElement?.contains(target)) onClose();
    };
    const escape = (event: KeyboardEvent) => {
      if (event.key === "Escape") onClose();
    };
    document.addEventListener("pointerdown", outside);
    document.addEventListener("keydown", escape);
    return () => {
      document.removeEventListener("pointerdown", outside);
      document.removeEventListener("keydown", escape);
    };
  }, [onClose]);
  useLayoutEffect(() => {
    // Clamp the card height to whichever side of the viewport it opens into (downward on desktop, upward from mobile perch).
    const fit = () => {
      const element = card.current;
      if (!element) return;
      const rect = element.getBoundingClientRect();
      const viewportH = window.visualViewport?.height ?? window.innerHeight;
      const opensUpward = element.closest(".chat-perch-bar") !== null;
      const room = opensUpward
        ? rect.bottom - VIEWPORT_MARGIN
        : viewportH - rect.top - VIEWPORT_MARGIN;
      element.style.maxHeight = `${Math.max(120, Math.min(viewportH - VIEWPORT_MARGIN * 2, room))}px`;
    };
    fit();
    window.addEventListener("resize", fit);
    window.visualViewport?.addEventListener("resize", fit);
    return () => {
      window.removeEventListener("resize", fit);
      window.visualViewport?.removeEventListener("resize", fit);
    };
  }, []);

  return (
    <div ref={card} className="agent-card" role="dialog" aria-label={agentName} tabIndex={-1}>
      <header className="agent-card-head">
        <Pet sheet={sheet} state={mood} size={96} look />
        <div>
          <h2>{agentName}</h2>
          <p>{presence}</p>
        </div>
      </header>
      {(onOpenSettings || onEditPet) && (
        <div className="agent-card-actions">
          {onOpenSettings && (
            <button type="button" onClick={() => onOpenSettings()}>
              <Settings size={18} />
              Agent settings
            </button>
          )}
          {onEditPet && (
            <button type="button" title={`Change ${agentName}’s pet`} onClick={() => onEditPet()}>
              <PawPrint size={18} />
              Change pet
            </button>
          )}
        </div>
      )}
      {note ? (
        <p className="agent-card-note">{note}</p>
      ) : (onSeeMemories || onSeeDreamJournal) ? (
        <p className="agent-card-note agent-card-links">
          {onSeeMemories && (
            <button type="button" className="text-link" onClick={() => onSeeMemories()}>See memories</button>
          )}
          {onSeeMemories && onSeeDreamJournal && <span aria-hidden="true">·</span>}
          {onSeeDreamJournal && (
            <button type="button" className="text-link" onClick={() => onSeeDreamJournal()}>Dream journal</button>
          )}
        </p>
      ) : null}
    </div>
  );
}
