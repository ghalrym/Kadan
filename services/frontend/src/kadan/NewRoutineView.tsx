import { useState, type ReactNode } from "react";
import { retryable } from "./problem";
import { ScreenHeader } from "./ui";
import RoutineForm, { type RoutineFormSubmitPayload } from "./RoutineForm";
import { createRoutine, type RoutineView } from "./routines";

interface Props {
  agentKey: string;
  agentName: string;
  hostTimezone?: string | null;
  headerSlot?: ReactNode;
  /** True when the agent has no routines yet, so the screen says so above the form. */
  firstRoutine?: boolean;
  onCreated: (routine: RoutineView) => void;
}

export default function NewRoutineView({
  agentKey,
  agentName,
  hostTimezone,
  headerSlot,
  firstRoutine = false,
  onCreated,
}: Props) {
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<unknown>("");

  async function handleSubmit(payload: RoutineFormSubmitPayload) {
    setBusy(true);
    setError("");
    try {
      const created = await createRoutine(agentKey, {
        title: payload.title,
        instructions: payload.instructions,
        schedule: payload.schedule,
        only_when_idle: payload.only_when_idle,
      });
      onCreated(created);
    } catch (err) {
      setError(retryable(err, () => void handleSubmit(payload)));
    } finally {
      setBusy(false);
    }
  }

  return (
    <section className="page routine-new-page" aria-labelledby="routine-new-title">
      <ScreenHeader id="routine-new-title" actions={headerSlot}>
        {firstRoutine ? "Create your first routine" : "New routine"}
      </ScreenHeader>
      <div className="page-inner">
        <p className="page-lead">Tell {agentName} what to do and when, and it will take care of it on schedule.</p>
        <div className="routine-new-card">
          <RoutineForm
            hostTimezone={hostTimezone}
            submitLabel="Save routine"
            busy={busy}
            externalError={error}
            onSubmit={handleSubmit}
          />
        </div>
      </div>
    </section>
  );
}
