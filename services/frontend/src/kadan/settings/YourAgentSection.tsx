import { useContext, useEffect, useState } from "react";
import { ArrowLeft, ChevronRight, Trash2, Upload } from "lucide-react";
import AgentHistory from "../../server/AgentHistory";
import AgentMemories from "../../server/AgentMemories";
import { AgentBackup } from "../../server/AgentPage";
import AgentTrash from "../../server/AgentTrash";
import { AgentSettingsContext, type AgentSettings, type AgentSettingsView } from "../agentSettings";
import ChatGptImportDialog from "../ChatGptImportDialog";
import {
  findActiveChatGptImportJob,
  formatImportPhaseLabel,
  isChatGptImportJobActive,
  type ChatGptImportJob,
} from "../chatgptImport";
import DeleteAgent from "../DeleteAgent";
import PersonaEditor from "../PersonaEditor";
import PetAvatar from "../PetAvatar";
import PetEditor from "../PetEditor";
import { useAgentPet } from "../PetContext";
import RenameAgent from "../RenameAgent";
import { useServerConnection } from "../serverConnection";
import { Button, Loading, Notice, StatusPill } from "../ui";
import type { SettingsSectionProps } from "./types";

const VIEW_TITLES: Record<AgentSettingsView, string> = {
  memories: "Memories",
  history: "Chat history",
  trash: "Trash",
};

/** Settings › Your agent: the agent's name, pet, personality and saved things, and the person's own name and pet. */
export default function YourAgentSection({
  status,
  onOpenChats,
  onOpenSpace,
  onOpenSites,
}: SettingsSectionProps) {
  const settings = useContext(AgentSettingsContext);
  const serverConnection = useServerConnection();
  const requested = settings?.view ?? null;
  const [view, setView] = useState<AgentSettingsView | null>(requested);
  const [seen, setSeen] = useState<AgentSettingsView | null>(requested);
  const [importingChatGpt, setImportingChatGpt] = useState(false);
  const [activeImportState, setActiveImportState] = useState<{
    agentKey: string;
    job: ChatGptImportJob | null;
  } | null>(null);
  if (requested !== seen) {
    // Another screen asked for a part of this section while it was open.
    setSeen(requested);
    if (requested) setView(requested);
  }
  const onViewShown = settings?.onViewShown;
  useEffect(() => {
    if (requested) onViewShown?.();
  }, [requested, onViewShown]);

  const agentKey = settings?.agent?.key ?? "";
  const scopeKey = settings?.petScopeKey ?? agentKey;
  const activeImportJob =
    scopeKey && activeImportState?.agentKey === scopeKey ? activeImportState.job : null;
  useEffect(() => {
    if (!agentKey) return;
    let cancelled = false;
    void findActiveChatGptImportJob(agentKey)
      .then((active) => {
        if (!cancelled) setActiveImportState({ agentKey: scopeKey, job: active });
      })
      .catch(() => {
        // Ignore transient import status lookup errors so Settings stays responsive.
      });
    return () => {
      cancelled = true;
    };
  }, [agentKey, scopeKey, importingChatGpt]);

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
        <nav className="agent-settings-crumbs" aria-label="Your agent">
          <button type="button" className="page-back" onClick={() => setView(null)}>
            <ArrowLeft size={15} />
            Your agent
          </button>
          <h3 className="agent-settings-view-title">{VIEW_TITLES[view]}</h3>
        </nav>
        {view === "memories" ? <AgentMemories key={scopeKey} agent={agent} />
          : view === "history" ? <AgentHistory key={scopeKey} agent={agent} />
            : <AgentTrash key={scopeKey} agent={agent} />}
      </div>
    );
  }

  return (
    <div className="agent-settings">
      <AgentCard settings={settings} disabled={!ready} />
      <section className="page-card settings-card">
        <PersonaEditor key={scopeKey} agentKey={agent.key} agentName={agent.name} />
      </section>
      <PetEditor
        inline
        key={`pet:${settings.petScopeKey ?? agent.key}`}
        agentKey={agent.key}
        agentName={agent.name}
        selected={settings.selectedPet ?? null}
        onSelect={settings.onSelectAgentPet}
        onRefreshSelection={settings.onRefreshAgentPet}
      />
      <section className="page-card settings-card" aria-labelledby="agent-settings-saved">
        <header>
          <h2 id="agent-settings-saved">Memories and data</h2>
          <p>Everything {agent.name} has saved, and a way to keep a copy.</p>
        </header>
        <ul className="settings-list">
          <SavedRow title="Memories" hint={`What ${agent.name} remembers about you.`} onOpen={() => setView("memories")} />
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
          <li className="settings-list-item">
            <div className="settings-row">
              <span className="settings-setting-text">
                <span className="chatgpt-import-setting-head">
                  <strong>Import from ChatGPT</strong>
                  {activeImportJob && (
                    <StatusPill tone="busy">{formatImportPhaseLabel(activeImportJob)}</StatusPill>
                  )}
                </span>
                <span className="field-hint">
                  {activeImportJob
                    ? activeImportJob.progress?.message || "Your ChatGPT import is running in the background."
                    : "Bring over your chat history and memories from a ChatGPT data export zip."}
                </span>
              </span>
              <Button disabled={!ready} onClick={() => setImportingChatGpt(true)}>
                <Upload size={15} aria-hidden="true" />
                {activeImportJob ? "View progress" : "Import from ChatGPT"}
              </Button>
            </div>
          </li>
        </ul>
      </section>
      {importingChatGpt && (
        <ChatGptImportDialog
          agentKey={agent.key}
          agentName={agent.name}
          initialJob={activeImportJob}
          onJobChange={(nextJob) =>
            setActiveImportState({
              agentKey: agent.key,
              job: nextJob && isChatGptImportJobActive(nextJob) ? nextJob : null,
            })
          }
          onOpenChats={onOpenChats}
          onOpenSpace={onOpenSpace}
          onOpenSites={onOpenSites}
          onClose={() => setImportingChatGpt(false)}
        />
      )}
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
          <PetAvatar sheet={useAgentPet(agent.key)} seed={agent.key} size={72} state="waving" />
        </div>
        <RenameAgent agent={agent} disabled={disabled} onUpdated={settings.onAgentUpdated} />
      </div>
    </section>
  );
}

function DeleteCard({ settings, disabled }: { settings: AgentSettings; disabled: boolean }) {
  const agent = settings.agent!;
  const [deleting, setDeleting] = useState(false);
  return (
    <section className="page-card settings-card agent-settings-danger">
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
