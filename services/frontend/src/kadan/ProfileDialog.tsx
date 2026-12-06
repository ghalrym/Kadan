import { useEffect, useRef, useState } from "react";
import { PawPrint } from "lucide-react";
import { UserAvatar } from "./PetAvatar";
import { saveProfileRetrying } from "./agentSettings";
import { busyLabel } from "./confirmLabels";
import Dialog from "./Dialog";
import ProblemMessage from "./ProblemMessage";
import { retryable } from "./problem";
import type { UserProfile } from "./profile";

interface Props {
  profile: UserProfile;
  onSaved: (profile: UserProfile) => void;
  /** Opens the pet editor in place of this dialog. */
  onEditPet: () => void;
  onClose: () => void;
}

/** The person's own name and pet, shown on their Group Chat messages. */
export default function ProfileDialog({ profile, onSaved, onEditPet, onClose }: Props) {
  const active = useRef(true);
  const [name, setName] = useState(profile.display_name);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<unknown>("");

  useEffect(() => {
    active.current = true;
    return () => { active.current = false; };
  }, []);

  function close() {
    if (busy) return;
    onClose();
  }

  // **Try again** saves what is typed now.
  const latest = useRef({ profile, name });
  useEffect(() => { latest.current = { profile, name }; });

  async function save(event?: React.FormEvent) {
    event?.preventDefault();
    const current = event ? { profile, name } : latest.current;
    const trimmed = current.name.trim();
    if (busy || !trimmed) return;
    if (trimmed === current.profile.display_name) { onClose(); return; }
    setBusy(true);
    setError("");
    try {
      const saved = await saveProfileRetrying(current.profile, { display_name: trimmed });
      if (!active.current) return;
      onSaved(saved);
      onClose();
    } catch (e) {
      if (active.current) setError(retryable(e, () => void save()));
    } finally {
      if (active.current) setBusy(false);
    }
  }

  return (
    <Dialog title="Your profile" onClose={close} busy={busy} className="profile-dialog">
      <form onSubmit={save}>
        <div className="profile-pet">
          <UserAvatar profile={profile} size={88} state="waving" />
          <button type="button" className="button" disabled={busy} onClick={onEditPet}>
            <PawPrint size={15} />
            {profile.pet ? "Change pet" : "Choose a pet"}
          </button>
        </div>
        <label>
          Your name
          <input autoFocus required maxLength={200} value={name} disabled={busy}
            onChange={(event) => setName(event.target.value)} />
        </label>
        <p className="field-hint">Your name and pet appear on your Group Chat messages.</p>
        <ProblemMessage error={error} retrying={busy} />
        <div className="form-actions">
          <button type="button" disabled={busy} onClick={close}>Cancel</button>
          <button className="primary" disabled={busy || !name.trim()}>
            {busy ? busyLabel("Save") : "Save"}
          </button>
        </div>
      </form>
    </Dialog>
  );
}
