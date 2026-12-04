import { useContext, useEffect, useRef, useState } from "react";
import { ArrowLeft, ChevronRight, Palette, Trash2 } from "lucide-react";
import AgentHistory from "../../server/AgentHistory";
import AgentMemories from "../../server/AgentMemories";
import { AgentBackup } from "../../server/AgentPage";
import AgentTrash from "../../server/AgentTrash";
import { AgentSettingsContext, saveProfileRetrying, type AgentSettings, type AgentSettingsView } from "../agentSettings";
import DeleteAgent from "../DeleteAgent";
import DreamJournalView from "../DreamJournalView";
import PersonaEditor from "../PersonaEditor";
import PetAvatar from "../PetAvatar";
import { useAgentPet, usePetRefSheet } from "../PetContext";
import ProblemMessage from "../ProblemMessage";
import { retryable } from "../problem";
import { USER_SEED } from "../profile";
import RenameAgent from "../RenameAgent";
import { useServerConnection } from "../serverConnection";
import { Button, Loading, Notice } from "../ui";
import { isQwen4ModelId } from "../../hikari/api/settings";
import SleepDreamingCard from "./SleepDreamingCard";
import type { SettingsSectionProps } from "./types";

const VIEW_TITLES: Record<AgentSettingsView, string> = {
  memories: "Memories",
  history: "Chat history",
  trash: "Trash",
  "dream-journal": "Dream journal",
};

/** Settings › Your agent: the agent's name, pet, personality and saved things, and the person's own name and pet. */
export default function YourAgentSection({ status }: SettingsSectionProps) {
  const settings = useContext(AgentSettingsContext);
  const serverConnection = useServerConnection();
  const requested = settings?.view ?? null;
  const [view, setView] = useState<AgentSettingsView | null>(requested);
  const [seen, setSeen] = useState<AgentSettingsView | null>(requested);
  if (requested !== seen) {
    // Another screen asked for a part of this section while it was open.
    setSeen(requested);
    if (requested) setView(requested);
  }
  const onViewShown = settings?.onViewShown;
  useEffect(() => {
    if (requested) onViewShown?.();
  }, [requested, onViewShown]);

  if (!settings?.agent) {
    if (serverConnection.state !== "connected") {
      return (
        <Notice
          actions={
            serverConnection.state === "auth_required" ? (
              <Button variant="primary" onClick={serverConnection.openSignIn}>
                Sign in
              </Button>
            ) : (
              <Button onClick={serverConnection.retry}>Try again</Button>
            )
          }
        >
          Your agent isn't connected right now.
        </Notice>
      );
    }
    return <Loading>Loading…</Loading>;
  }
  const agent = settings.agent;
  const ready = !status || status.tsuchi.state === "ready";

  if (view) {
    return (
      <div className="agent-settings">
        <button type="button" className="page-back" onClick={() => setView(null)}>
          <ArrowLeft size={15} />
          Your agent
        </button>
        <h3 className="agent-settings-view-title">{VIEW_TITLES[view]}</h3>
        {view === "memories" ? <AgentMemories agent={agent} />
          : view === "history" ? <AgentHistory agent={agent} />
            : view === "dream-journal" ? <DreamJournalView agentKey={agent.key} agentName={agent.name} />
              : <AgentTrash agent={agent} />}
      </div>
    );
  }

  return (
    <div className="agent-settings">
      <AgentCard settings={settings} disabled={!ready} />
      <section className="page-card settings-card">
        <PersonaEditor key={agent.key} agentKey={agent.key} agentName={agent.name} />
      </section>
      <SleepDreamingCard
        key={`sleep:${agent.key}`}
        agentKey={agent.key}
        agentName={agent.name}
        disabled={!ready}
        supportsDeepDreaming={!isQwen4ModelId(status?.hikari?.model_id)}
        onOpenJournal={() => setView("dream-journal")}
      />
      <section className="page-card settings-card" aria-label={`What ${agent.name} has saved`}>
        <ul className="settings-list">
          <SavedRow title="Memories" hint={`What ${agent.name} remembers about you.`} onOpen={() => setView("memories")} />
          <SavedRow title="Dream journal" hint={`Morning summaries from ${agent.name}’s overnight sleep.`} onOpen={() => setView("dream-journal")} />
          <SavedRow title="Chat history" hint={`Your chat with ${agent.name}.`} onOpen={() => setView("history")} />
          <SavedRow title="Trash" hint="Things you can restore." onOpen={() => setView("trash")} />
          <li className="settings-list-item">
            <div className="settings-row">
              <span className="settings-setting-text">
                <strong>Backup</strong>
                <span className="field-hint">A copy of everything {agent.name} has saved.</span>
              </span>
              <AgentBackup agent={agent} />
            </div>
          </li>
        </ul>
      </section>
      <YouCard settings={settings} disabled={!ready} />
      <DeleteCard settings={settings} disabled={!ready} />
    </div>
  );
}

function SavedRow({ title, hint, onOpen }: { title: string; hint: string; onOpen: () => void }) {
  return (
    <li className="settings-list-item">
      <button type="button" className="agent-settings-row" onClick={onOpen}>
        <span className="settings-setting-text">
          <strong>{title}</strong>
          <span className="field-hint">{hint}</span>
        </span>
        <ChevronRight size={16} aria-hidden="true" />
      </button>
    </li>
  );
}

function AgentCard({ settings, disabled }: { settings: AgentSettings; disabled: boolean }) {
  const agent = settings.agent!;
  return (
    <section className="page-card settings-card" aria-label={agent.name}>
      <div className="agent-settings-who">
        <div className="agent-settings-pet">
          <PetAvatar sheet={useAgentPet(agent.key)} seed={agent.key} size={64} state="waving" />
          <Button onClick={settings.onEditAgentPet}>
            <Palette size={15} />
            Change pet
          </Button>
        </div>
        <RenameAgent agent={agent} disabled={disabled} onUpdated={settings.onAgentUpdated} />
      </div>
    </section>
  );
}

function YouCard({ settings, disabled }: { settings: AgentSettings; disabled: boolean }) {
  const { profile, onProfileSaved } = settings;
  const sheet = usePetRefSheet(profile.pet);
  const active = useRef(true);
  const shown = useRef(profile.display_name);
  const [name, setName] = useState(profile.display_name);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<unknown>("");

  useEffect(() => {
    active.current = true;
    return () => { active.current = false; };
  }, []);
  useEffect(() => {
    // Follow a name saved elsewhere unless the person has typed their own.
    const previous = shown.current;
    shown.current = profile.display_name;
    setName((current) => (current.trim() === previous ? profile.display_name : current));
  }, [profile.display_name]);

  const trimmed = name.trim();
  // **Try again** saves what is typed now.
  const latest = useRef({ profile, name: trimmed });
  useEffect(() => { latest.current = { profile, name: trimmed }; });

  async function save(event?: React.FormEvent) {
    event?.preventDefault();
    const current = event ? { profile, name: trimmed } : latest.current;
    if (busy || !current.name || current.name === current.profile.display_name) return;
    setBusy(true);
    setError("");
    try {
      const saved = await saveProfileRetrying(current.profile, { display_name: current.name });
      if (active.current) onProfileSaved(saved);
    } catch (failure) {
      if (active.current) setError(retryable(failure, () => void save()));
    } finally {
      if (active.current) setBusy(false);
    }
  }

  return (
    <section className="page-card settings-card" aria-labelledby="agent-settings-you">
      <header>
        <h2 id="agent-settings-you">You</h2>
        <p>Your name and pet appear on your Group Chat messages.</p>
      </header>
      <div className="agent-settings-who">
        <div className="agent-settings-pet">
          <PetAvatar sheet={sheet} seed={USER_SEED} size={64} state="waving" />
          <Button onClick={settings.onEditUserPet}>
            <Palette size={15} />
            Change pet
          </Button>
        </div>
        <form className="agent-name-form" onSubmit={save}>
          <div className="agent-name-row">
            <label>
              Your name
              <input required maxLength={200} value={name} disabled={busy || disabled}
                onChange={(event) => setName(event.target.value)} />
            </label>
            <Button variant="primary" type="submit" busy={busy}
              disabled={disabled || !trimmed || trimmed === profile.display_name}>
              Save
            </Button>
          </div>
          <ProblemMessage error={error} retrying={busy} onDismiss={() => setError("")} />
        </form>
      </div>
    </section>
  );
}

function DeleteCard({ settings, disabled }: { settings: AgentSettings; disabled: boolean }) {
  const agent = settings.agent!;
  const [deleting, setDeleting] = useState(false);
  return (
    <section className="page-card settings-card">
      <div className="settings-row agent-settings-delete">
        <span className="settings-setting-text">
          <strong>Delete {agent.name}</strong>
          <span className="field-hint">Permanently deletes {agent.name} and everything {agent.name} saved.</span>
        </span>
        <Button variant="danger" disabled={disabled} onClick={() => setDeleting(true)}>
          <Trash2 size={15} />
          Delete
        </Button>
      </div>
      {deleting && (
        <DeleteAgent agent={agent} onDeleted={settings.onAgentDeleted} onClose={() => setDeleting(false)} />
      )}
    </section>
  );
}
