import { useCallback, useEffect, useRef, useState } from "react";
import { ApiError, resolveKadanApiUrl, resolveTsuchiApiUrl } from "../kadan/api";
import type { Agent, Status } from "../kadan/types";

/** Keep the status and the service's text; `ProblemMessage` turns them into a plain sentence. */
async function failure(response: Response): Promise<Error> {
  const body = await response.json().catch(() => null);
  const code = typeof body?.code === "string" ? body.code : undefined;
  if (
    response.status === 401 &&
    (code === "auth_required" || code === "auth_not_configured") &&
    typeof window !== "undefined"
  ) {
    window.dispatchEvent(new CustomEvent("kadan:auth-required"));
  }
  const detail = typeof body?.detail === "string" ? body.detail : response.statusText || "Request failed";
  return new ApiError(detail, response.status, code);
}

export async function getJson<T>(path: string, signal?: AbortSignal): Promise<T> {
  let response: Response;
  try {
    response = await fetch(path, { signal, cache: "no-store" });
  } catch (error) {
    if ((error as Error).name === "AbortError") throw error;
    throw new ApiError((error as Error).message || "Network request failed", 0, "network");
  }
  if (!response.ok) throw await failure(response);
  return response.json() as Promise<T>;
}

export async function sendJson<T>(path: string, method: string, body?: unknown): Promise<T> {
  let response: Response;
  try {
    response = await fetch(path, {
      method,
      headers: body === undefined ? undefined : { "Content-Type": "application/json" },
      body: body === undefined ? undefined : JSON.stringify(body),
    });
  } catch (error) {
    throw new ApiError((error as Error).message || "Network request failed", 0, "network");
  }
  if (!response.ok) throw await failure(response);
  return response.json() as Promise<T>;
}

export const kadanPath = (key: string) =>
  resolveKadanApiUrl(`/agents/${encodeURIComponent(key)}`);
export const storagePath = (key: string) =>
  resolveTsuchiApiUrl(`/agents/${encodeURIComponent(key)}`);

/** Read a URL now and then every `interval` ms; `reload` reads again at once. */
export function usePoll<T>(path: string | null, interval = 5000) {
  const [state, setState] = useState<{ path: string | null; data: T | null; error: unknown }>({
    path: null, data: null, error: "",
  });
  const [tick, setTick] = useState(0);
  useEffect(() => {
    if (!path) return;
    const controller = new AbortController();
    let timer: ReturnType<typeof setTimeout>;
    const read = async () => {
      try {
        const data = await getJson<T>(path, controller.signal);
        if (!controller.signal.aborted) setState({ path, data, error: "" });
      } catch (error) {
        if (!controller.signal.aborted) {
          setState((current) => ({ path, data: current.path === path ? current.data : null, error }));
        }
      }
      if (!controller.signal.aborted && interval > 0) timer = setTimeout(read, interval);
    };
    void read();
    return () => {
      controller.abort();
      clearTimeout(timer);
    };
  }, [path, interval, tick]);
  const reload = useCallback(() => setTick((value) => value + 1), []);
  const current = state.path === path;
  return { data: current ? state.data : null, error: current ? state.error : "", reload };
}

/** Run one change at a time and keep its error for the page to show. */
export function useAction() {
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<unknown>("");
  const running = useRef(false);
  const run = useCallback(async <T,>(work: () => Promise<T>): Promise<T | undefined> => {
    if (running.current) return undefined;
    running.current = true;
    setBusy(true);
    setError("");
    try {
      return await work();
    } catch (failed) {
      setError(failed);
      return undefined;
    } finally {
      running.current = false;
      setBusy(false);
    }
  }, []);
  return { busy, error, setError, run };
}

export type { Agent, Status };

export function formatBytes(bytes: number): string {
  if (bytes < 1000) return `${bytes} B`;
  const units = ["KB", "MB", "GB", "TB"];
  let value = bytes / 1000;
  let unit = 0;
  while (value >= 1000 && unit < units.length - 1) {
    value /= 1000;
    unit += 1;
  }
  return `${value.toFixed(value < 10 ? 1 : 0)} ${units[unit]}`;
}

export function formatWhen(value: string): string {
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return "";
  return date.toLocaleString(undefined, { dateStyle: "medium", timeStyle: "short" });
}

