import { useCallback, useEffect, useRef, useState } from "react";
import {
  DEFAULT_CHAT_BACKEND,
  fetchModelsSnapshot,
  modelsDownloading,
  type CapabilityModel,
  type ChatBackendConfig,
  type ModelsSnapshot,
  type SubscriptionWorkerStatus,
} from "../hikari/api/settings";

/** AI model rows, polled quickly while a download runs and slowly otherwise. */
export function useModels(baseUrl = "/hikari", enabled = true) {
  const [rows, setRows] = useState<CapabilityModel[] | null>(null);
  const [decisionRow, setDecisionRow] = useState<CapabilityModel | null>(null);
  const [chatBackend, setChatBackend] = useState<ChatBackendConfig>(DEFAULT_CHAT_BACKEND);
  const [subscriptionStatus, setSubscriptionStatus] = useState<SubscriptionWorkerStatus | null>(null);
  const [error, setError] = useState<unknown>("");
  const [actionError, setActionError] = useState<unknown>("");
  const [needsRefresh, setNeedsRefresh] = useState(false);
  const [submitting, setSubmitting] = useState(false);
  const [refresh, setRefresh] = useState(0);
  const action = useRef<AbortController | null>(null);
  const version = useRef(0);
  const allRows = rows ? (decisionRow ? [...rows, decisionRow] : rows) : null;
  const downloading = !!allRows && modelsDownloading(allRows);

  useEffect(() => () => action.current?.abort(), []);

  useEffect(() => {
    setRows(null);
    setDecisionRow(null);
    setChatBackend(DEFAULT_CHAT_BACKEND);
    setSubscriptionStatus(null);
    setError("");
    setActionError("");
    setNeedsRefresh(false);
    version.current += 1;
  }, [baseUrl]);

  const applySnapshot = useCallback((snapshot: ModelsSnapshot) => {
    setRows(snapshot.rows);
    setDecisionRow(snapshot.decisionRow);
    setChatBackend(snapshot.chatBackend);
    setSubscriptionStatus(snapshot.subscriptionStatus);
  }, []);

  useEffect(() => {
    if (!enabled) return;
    const controller = new AbortController();
    let timer: ReturnType<typeof setTimeout>;
    const poll = async () => {
      const reading = version.current;
      try {
        if (!action.current) {
          const next = await fetchModelsSnapshot(controller.signal, baseUrl);
          if (!controller.signal.aborted && !action.current && reading === version.current) {
            applySnapshot(next);
            setError("");
          }
        }
      } catch (failure) {
        if (!controller.signal.aborted && !action.current && reading === version.current) {
          setError(failure ?? "Couldn’t load AI models.");
        }
      }
      if (!controller.signal.aborted) timer = setTimeout(poll, downloading ? 1500 : 10000);
    };
    void poll();
    return () => {
      controller.abort();
      clearTimeout(timer);
    };
  }, [downloading, refresh, baseUrl, enabled, applySnapshot]);

  /** Run one change that returns CapabilityModel[]; kept for backward compatibility. */
  const run = useCallback(async (work: (signal: AbortSignal) => Promise<CapabilityModel[]>, failed: string) => {
    if (action.current) return false;
    const controller = new AbortController();
    action.current = controller;
    version.current += 1;
    setSubmitting(true);
    setActionError("");
    try {
      const next = await work(AbortSignal.any([controller.signal, AbortSignal.timeout(60000)]));
      if (controller.signal.aborted) return false;
      setRows(next);
      setNeedsRefresh(false);
      setRefresh((value) => value + 1);
      return true;
    } catch (failure) {
      if (!controller.signal.aborted) {
        setActionError(failure ?? failed);
        setNeedsRefresh(true);
      }
      return false;
    } finally {
      action.current = null;
      if (!controller.signal.aborted) setSubmitting(false);
    }
  }, []);

  /** Run one change that returns a full ModelsSnapshot. */
  const runSnapshot = useCallback(async (work: (signal: AbortSignal) => Promise<ModelsSnapshot>, failed: string) => {
    if (action.current) return false;
    const controller = new AbortController();
    action.current = controller;
    version.current += 1;
    setSubmitting(true);
    setActionError("");
    try {
      const next = await work(AbortSignal.any([controller.signal, AbortSignal.timeout(60000)]));
      if (controller.signal.aborted) return false;
      applySnapshot(next);
      setNeedsRefresh(false);
      setRefresh((value) => value + 1);
      return true;
    } catch (failure) {
      if (!controller.signal.aborted) {
        setActionError(failure ?? failed);
        setNeedsRefresh(true);
      }
      return false;
    } finally {
      action.current = null;
      if (!controller.signal.aborted) setSubmitting(false);
    }
  }, [applySnapshot]);

  const reload = useCallback(() => {
    void runSnapshot((signal) => fetchModelsSnapshot(signal, baseUrl), "Couldn’t load AI models.");
  }, [runSnapshot, baseUrl]);

  return {
    rows,
    decisionRow,
    chatBackend,
    subscriptionStatus,
    error,
    actionError,
    needsRefresh,
    submitting,
    run,
    runSnapshot,
    reload,
  };
}
