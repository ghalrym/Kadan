import { createContext, useContext } from "react";
import type { DesktopServerState, RunMode } from "./desktop";

export interface ServerConnectionInfo {
  state: DesktopServerState;
  detail: string;
  mode: RunMode | null;
  activeHost: string;
  workLocalReady: boolean;
  dirtySyncPending: boolean;
  machineId?: string;
  localAgentEnabled?: boolean;
  localAgentReady?: boolean;
  retry: () => void;
  openSignIn: () => void;
}

export const DEFAULT_SERVER_CONNECTION: ServerConnectionInfo = {
  state: "connected",
  detail: "",
  mode: null,
  activeHost: "",
  workLocalReady: false,
  dirtySyncPending: false,
  machineId: undefined,
  localAgentEnabled: undefined,
  localAgentReady: undefined,
  retry: () => {},
  openSignIn: () => {},
};

export const ServerConnectionContext = createContext<ServerConnectionInfo>(
  DEFAULT_SERVER_CONNECTION,
);

export function useServerConnection(): ServerConnectionInfo {
  return useContext(ServerConnectionContext);
}

const LAST_AGENT_NAME_KEY = "kadan:lastAgentName";

export function rememberAgentName(name: string): void {
  try {
    const trimmed = name.trim();
    if (typeof localStorage !== "undefined" && trimmed) {
      localStorage.setItem(LAST_AGENT_NAME_KEY, trimmed);
    }
  } catch {
    // Ignore storage errors.
  }
}

export function readRememberedAgentName(): string {
  try {
    return typeof localStorage !== "undefined"
      ? (localStorage.getItem(LAST_AGENT_NAME_KEY) ?? "")
      : "";
  } catch {
    return "";
  }
}
