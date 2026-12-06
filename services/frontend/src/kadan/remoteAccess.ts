import { api } from "./api";

export type TailscalePlatform = "windows" | "linux" | "macos" | "other";

export type TailscaleConnectionState =
  | "not_installed"
  | "service_stopped"
  | "needs_login"
  | "needs_approval"
  | "stopped"
  | "starting"
  | "connected"
  | "error";

export type TailscaleSharingMode = "off" | "tailnet" | "funnel";
export type TailscaleActivationKind = "funnel" | "https" | "approval";

export interface TailscaleStatus {
  installed: boolean;
  platform: TailscalePlatform;
  state: TailscaleConnectionState;
  backend_state: string | null;
  online: boolean;
  dns_name: string | null;
  https_url: string | null;
  tailnet_name: string | null;
  account_name: string | null;
  auth_url: string | null;
  https_capable: boolean;
  funnel_capable: boolean;
  serve_enabled: boolean;
  funnel_enabled: boolean;
  sharing_mode: TailscaleSharingMode;
  target_port: number;
  conflict_target: string | null;
  activation_url: string | null;
  activation_kind: TailscaleActivationKind | null;
  download_url: string;
  permission_denied: boolean;
  message: string;
  error_code: string | null;
}

export interface SavedRemoteAccessInfo {
  public_url: string | null;
  tailnet_url: string | null;
  provider: "tailscale" | "manual" | null;
  tailscale_serve_enabled: boolean;
  tailscale_funnel_enabled: boolean;
  updated_at: string | null;
}

export interface RemoteAccessStatus {
  can_manage: boolean;
  owner_password_configured: boolean;
  tailscale: TailscaleStatus;
  saved: SavedRemoteAccessInfo;
}

export interface RemoteAccessActionResult {
  ok: boolean;
  message: string;
  error_code: string | null;
  auth_url: string | null;
  activation_url: string | null;
  activation_kind: TailscaleActivationKind | null;
  status: RemoteAccessStatus;
}

export function getRemoteAccessStatus(): Promise<RemoteAccessStatus> {
  return api<RemoteAccessStatus>("/remote-access/status");
}

export function startTailscaleLogin(): Promise<RemoteAccessActionResult> {
  return api<RemoteAccessActionResult>("/remote-access/tailscale/login", {}, "POST");
}

export function setTailscaleSharing(
  mode: TailscaleSharingMode,
): Promise<RemoteAccessActionResult> {
  return api<RemoteAccessActionResult>(
    "/remote-access/tailscale/sharing",
    { mode },
    "POST",
  );
}

/** The guided setup, in order. Only the first unfinished step is shown. */
export type SetupStepId = "password" | "install" | "signin" | "sharing";
export const SETUP_STEPS: readonly SetupStepId[] = ["password", "install", "signin", "sharing"];

/** The current step's heading, and the ticked line it collapses to once finished. */
export const SETUP_STEP_TITLES: Record<SetupStepId, { todo: string; done: string }> = {
  password: { todo: "Create a Kadan password", done: "Kadan password created" },
  install: { todo: "Install Tailscale", done: "Private connection app (Tailscale) installed" },
  signin: { todo: "Sign in to Tailscale", done: "Signed in to the private connection app" },
  sharing: { todo: "Choose who can reach Kadan", done: "Sharing is on" },
};

export type SharingChoice = Exclude<TailscaleSharingMode, "off">;

export const SHARING_CHOICES: readonly { value: SharingChoice; label: string; hint: string }[] = [
  {
    value: "tailnet",
    label: "My devices only",
    hint: "Only devices signed in to your Tailscale account can reach Kadan.",
  },
  {
    value: "funnel",
    label: "My devices and apps I connect",
    hint: "Apps you connect, like ChatGPT, can use Group Chat. Your chats, files, and settings stay private.",
  },
];

/** The one line shown once setup is finished. */
export function sharingStatusLine(mode: TailscaleSharingMode): string {
  return mode === "funnel"
    ? "Your devices can reach Kadan. Apps you connect can use Group Chat."
    : "Your devices can reach Kadan.";
}

export function sharingIsOn(status: RemoteAccessStatus | null): boolean {
  const ts = status?.tailscale;
  return !!ts && ts.state === "connected" && (ts.serve_enabled || ts.funnel_enabled);
}

export interface RemoteAccessProgress {
  done: Record<SetupStepId, boolean>;
  /** The step to show, or null once setup is finished. */
  current: SetupStepId | null;
  /** off: nothing set up yet; underway: some steps done; on: other devices can reach Kadan. */
  stage: "off" | "underway" | "on";
}

/** Where the guided setup stands. `passwordSet` comes from the sign-in status. */
export function remoteAccessProgress(
  passwordSet: boolean,
  status: RemoteAccessStatus | null,
): RemoteAccessProgress {
  const ts = status?.tailscale;
  const sharing = sharingIsOn(status);
  const done: Record<SetupStepId, boolean> = {
    password: passwordSet,
    install: !!ts?.installed,
    signin: ts?.state === "connected",
    sharing,
  };
  const current = SETUP_STEPS.find((step) => !done[step]) ?? null;
  const stage = current === null ? "on" : !passwordSet && !sharing ? "off" : "underway";
  return { done, current, stage };
}

/** The single status badge for the whole feature. */
export function remoteAccessBadge(progress: RemoteAccessProgress): {
  label: string;
  tone: "ok" | "warn" | "muted";
} {
  if (progress.stage === "on") return { label: "On", tone: "ok" };
  if (progress.stage === "off") return { label: "Off", tone: "muted" };
  return { label: "Not finished", tone: "warn" };
}

export interface SigninStepView {
  hint: string;
  /** signin: start (or restart) the browser sign-in; resume: turn Tailscale back on; approve: open the approval page. */
  action: "signin" | "resume" | "approve" | "none";
  /** The service's own text, shown only under Details. */
  detail?: string;
}

/** What the "Sign in to Tailscale" step says, and its main action, for each Tailscale state. */
export function signinStepView(ts: TailscaleStatus, waiting: boolean): SigninStepView {
  switch (ts.state) {
    case "service_stopped":
      return { hint: "Open the Tailscale app on this computer.", action: "none" };
    case "needs_approval":
      return {
        hint: "Approve this computer in your Tailscale account.",
        action: ts.activation_url ? "approve" : "none",
      };
    case "stopped":
      return { hint: "Tailscale is paused on this computer.", action: "resume" };
    case "starting":
      return { hint: "Tailscale is connecting…", action: "none" };
    case "error":
      return {
        hint: "Can't check Tailscale.",
        action: "signin",
        ...(ts.message ? { detail: ts.message } : {}),
      };
    default:
      return {
        hint: waiting
          ? "Finish signing in to Tailscale in your browser."
          : "Use the same Tailscale account on all your devices.",
        action: "signin",
      };
  }
}

/** The address other devices use through Tailscale, or the last one Kadan saved. */
export function activeRemoteAddress(status: RemoteAccessStatus): string | null {
  if (
    status.tailscale.state === "connected" &&
    (status.tailscale.serve_enabled || status.tailscale.funnel_enabled) &&
    status.tailscale.https_url
  ) {
    return status.tailscale.https_url;
  }
  return status.saved.public_url || status.saved.tailnet_url || null;
}

/** A one-time step the person must finish in their Tailscale account before sharing can turn on. */
export interface TailscaleActivation {
  url: string;
  kind: TailscaleActivationKind | null;
  /** The sharing choice to try again once the step is done. */
  retryMode: TailscaleSharingMode | null;
  /** The service's own text, shown only under Details. */
  message: string;
}
