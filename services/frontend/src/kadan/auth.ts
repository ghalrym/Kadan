import { api } from "./api";
import { isMobileApp, loginMobileApp, logoutMobileApp } from "./desktop";

export const AUTH_REQUIRED_EVENT = "kadan:auth-required";
export const AUTH_CHANGED_EVENT = "kadan:auth-changed";

/**
 * Plain wording for password problems the generic sentences would get wrong (a wrong password is a
 * 401 but must not say "Sign in again."). Anything else is returned unchanged for `ProblemMessage`.
 */
export function describePasswordProblem(error: unknown): unknown {
  const code = typeof error === "object" && error !== null ? (error as { code?: unknown }).code : undefined;
  const detail = typeof error === "object" && error !== null ? String((error as { message?: unknown }).message ?? "") : "";
  const plain = (message: string) => (detail ? { message, detail } : { message });
  if (code === "invalid_credentials") return plain("Wrong Kadan password.");
  if (code === "invalid_pairing_code") return plain("That code expired or was already used. Show a new QR code on your computer and try again.");
  if (code === "rate_limited") return plain("Too many sign-in attempts. Wait a few minutes, then try again.");
  if (code === "auth_not_configured") return plain("Create a Kadan password on the computer you want to connect to.");
  if (code === "local_only") return plain("Create a Kadan password on the computer you want to connect to.");
  return error;
}

export interface OwnerAuthStatus {
  configured: boolean;
  authenticated: boolean;
  is_local: boolean;
  can_setup: boolean;
  session_id: string | null;
  password_updated_at: string | null;
}

export interface OwnerSession {
  id: string;
  label: string;
  client_ip: string | null;
  created_at: string;
  last_used_at: string;
  expires_at: string;
  current: boolean;
}

export function notifyAuthRequired(): void {
  if (typeof window !== "undefined") {
    window.dispatchEvent(new CustomEvent(AUTH_REQUIRED_EVENT));
  }
}

export function notifyAuthChanged(): void {
  if (typeof window !== "undefined") {
    window.dispatchEvent(new CustomEvent(AUTH_CHANGED_EVENT));
  }
}

export function getAuthStatus(): Promise<OwnerAuthStatus> {
  return api<OwnerAuthStatus>("/auth/status");
}

export async function setupOwnerPassword(password: string): Promise<OwnerAuthStatus> {
  const status = await api<OwnerAuthStatus>("/auth/setup", { password }, "POST");
  notifyAuthChanged();
  return status;
}

export interface MobilePairingCode {
  code: string;
  expires_at: string;
  host_name: string;
  tailscale_url: string | null;
}

export function createMobilePairingCode(): Promise<MobilePairingCode> {
  return api<MobilePairingCode>("/auth/pair", {}, "POST");
}

export async function loginOwner(
  password: string,
  label?: string,
): Promise<OwnerAuthStatus> {
  if (typeof isMobileApp === "function" && isMobileApp()) {
    return loginMobileApp(password, label);
  }
  const status = await api<OwnerAuthStatus>(
    "/auth/login",
    label ? { password, label } : { password },
    "POST",
  );
  notifyAuthChanged();
  return status;
}

export async function logoutOwner(): Promise<void> {
  if (typeof isMobileApp === "function" && isMobileApp()) {
    await logoutMobileApp();
    return;
  }
  await api<{ ok: boolean }>("/auth/logout", {}, "POST");
  notifyAuthChanged();
}

export async function changeOwnerPassword(input: {
  current_password?: string;
  new_password: string;
  revoke_other_sessions: boolean;
}): Promise<OwnerAuthStatus> {
  const status = await api<OwnerAuthStatus>("/auth/password", input, "POST");
  notifyAuthChanged();
  return status;
}

export async function deleteOwnerPassword(): Promise<{
  configured: boolean;
  revoked: number;
}> {
  const result = await api<{ configured: boolean; revoked: number }>(
    "/auth/password",
    undefined,
    "DELETE",
  );
  notifyAuthChanged();
  return result;
}

export function listOwnerSessions(): Promise<OwnerSession[]> {
  return api<OwnerSession[]>("/auth/sessions");
}

export function revokeOwnerSession(sessionId: string): Promise<void> {
  return api<void>(`/auth/sessions/${encodeURIComponent(sessionId)}`, undefined, "DELETE");
}

export function revokeAllOwnerSessions(
  keepCurrent: boolean,
): Promise<{ revoked: number }> {
  const query = keepCurrent ? "?keep_current=true" : "";
  return api<{ revoked: number }>(`/auth/sessions${query}`, undefined, "DELETE");
}

/** A signed-in device's second line: when it was last used. */
export function lastActiveLabel(session: Pick<OwnerSession, "last_used_at">): string {
  const when = formatSessionWhen(session.last_used_at);
  return when ? `Last active ${when}` : "";
}

/** The notice after signing devices out. */
export function signedOutLabel(count: number, all = false): string {
  if (count === 0) return all ? "No devices were signed in." : "No other devices were signed in.";
  return `Signed out ${count} ${count === 1 ? "device" : "devices"}.`;
}

export function formatSessionWhen(value: string): string {
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return "";
  return date.toLocaleString(undefined, { dateStyle: "medium", timeStyle: "short" });
}
