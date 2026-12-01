import { useCallback, useEffect, useState } from "react";
import { BookOpen, ChevronRight, Globe, Moon, Sparkles } from "lucide-react";
import Markdown from "./Markdown";
import {
  dreamRunStatusLabel,
  dreamRunStatusTone,
  dreamSkipReasonText,
  dreamStageLabel,
  formatDreamNightWindow,
  getDreamJournalEntry,
  listDreamJournal,
  parseDreamHighlights,
  type DreamJournalEntry,
} from "./dreaming";
import { formatRunTimestamp } from "./routines";
import ProblemMessage from "./ProblemMessage";
import { retryable } from "./problem";
import { Button, EmptyState, Loading, Notice, StatusPill } from "./ui";

interface Props {
  agentKey: string;
  agentName: string;
  hostTimezone?: string | null;
}

const PAGE_LIMIT = 20;

function countLabel(count: number, singular: string, plural: string): string {
  return `${count} ${count === 1 ? singular : plural}`;
}

/** Read-only morning Dream Journal, styled consistently with Settled routine runs. */
export default function DreamJournalView({ agentKey, agentName, hostTimezone }: Props) {
  const [entries, setEntries] = useState<DreamJournalEntry[]>([]);
  const [nextCursor, setNextCursor] = useState<string | null>(null);
  const [hasMore, setHasMore] = useState(false);
  const [loading, setLoading] = useState(true);
  const [loadingMore, setLoadingMore] = useState(false);
  const [error, setError] = useState<unknown>("");
  const [expandedId, setExpandedId] = useState<string | null>(null);
  const [detailsById, setDetailsById] = useState<Record<string, DreamJournalEntry>>({});

  const loadFirstPage = useCallback(async () => {
    setLoading(true);
    setError("");
    try {
      const page = await listDreamJournal(agentKey, { limit: PAGE_LIMIT });
      setEntries(page.items);
      setNextCursor(page.next_cursor);
      setHasMore(page.has_more);
      if (page.items.length > 0) {
        setExpandedId((current) => current ?? page.items[0].id);
      }
    } catch (failure) {
      setError(retryable(failure, () => void loadFirstPage()));
    } finally {
      setLoading(false);
    }
  }, [agentKey]);

  useEffect(() => {
    void loadFirstPage();
  }, [loadFirstPage]);

  async function loadMore() {
    if (!nextCursor || loadingMore) return;
    setLoadingMore(true);
    setError("");
    try {
      const page = await listDreamJournal(agentKey, { limit: PAGE_LIMIT, cursor: nextCursor });
      setEntries((prev) => {
        const seen = new Set(prev.map((item) => item.id));
        return [...prev, ...page.items.filter((item) => !seen.has(item.id))];
      });
      setNextCursor(page.next_cursor);
      setHasMore(page.has_more);
    } catch (failure) {
      setError(retryable(failure, () => void loadMore()));
    } finally {
      setLoadingMore(false);
    }
  }

  function toggleEntry(entry: DreamJournalEntry) {
    if (expandedId === entry.id) {
      setExpandedId(null);
      return;
    }
    setExpandedId(entry.id);
    if (!detailsById[entry.id]) {
      void getDreamJournalEntry(agentKey, entry.id)
        .then((detail) => {
          setDetailsById((prev) => ({ ...prev, [detail.id]: detail }));
        })
        .catch(() => {
          // The list entry already has the summary and highlights.
        });
    }
  }

  if (loading && entries.length === 0) {
    return <Loading>Loading dream journal…</Loading>;
  }

  return (
    <div className="dream-journal">
      <p className="field-hint dream-journal-intro">
        Morning summaries of what {agentName} reflected on, tidied up, and read overnight.
      </p>

      <ProblemMessage error={error} retrying={loading || loadingMore} onDismiss={() => setError("")} />

      {!loading && entries.length === 0 ? (
        <EmptyState>
          No dream journal entries yet. Turn on Sleep &amp; Dreaming to see {agentName}’s morning summaries here.
        </EmptyState>
      ) : (
        <div className="dream-journal-list">
          {entries.map((baseEntry) => {
            const entry = detailsById[baseEntry.id] ?? baseEntry;
            const expanded = expandedId === entry.id;
            const { heading, range } = formatDreamNightWindow(
              entry.sleep_window_start,
              entry.sleep_window_end,
              hostTimezone,
            );
            const highlights = parseDreamHighlights(entry.journal_highlights);
            const skipNotice = dreamSkipReasonText(entry.skip_reason);
            const stageLabel = dreamStageLabel(entry.current_stage);
            const summaryText =
              entry.journal_summary?.trim() ||
              skipNotice ||
              (entry.status === "running"
                ? `${agentName} is currently dreaming${stageLabel ? ` (${stageLabel.toLowerCase()})` : ""}.`
                : entry.status === "paused"
                  ? "Paused while another task ran."
                  : "Had a quiet night.");

            const stats: string[] = [];
            if (highlights.chatReflections > 0) {
              stats.push(countLabel(highlights.chatReflections, "chat reflection", "chat reflections"));
            }
            if (highlights.workTakeaways > 0) {
              stats.push(countLabel(highlights.workTakeaways, "Work takeaway", "Work takeaways"));
            }
            if (highlights.memoriesTidied > 0) {
              stats.push(countLabel(highlights.memoriesTidied, "memory tidied", "memories tidied"));
            }

            return (
              <article key={entry.id} className="routine-card dream-journal-card">
                <button
                  type="button"
                  className="dream-journal-toggle"
                  aria-expanded={expanded}
                  onClick={() => toggleEntry(entry)}
                >
                  <div className="dream-journal-head">
                    <span className="dream-journal-title">
                      <Moon size={14} aria-hidden="true" />
                      <strong>{heading}</strong>
                      {range && <span className="dream-journal-range">{range}</span>}
                    </span>
                    <span className="dream-journal-head-right">
                      <StatusPill tone={dreamRunStatusTone(entry.status)}>
                        {dreamRunStatusLabel(entry.status)}
                      </StatusPill>
                      <ChevronRight
                        size={14}
                        className={`dream-journal-chevron ${expanded ? "is-open" : ""}`}
                        aria-hidden="true"
                      />
                    </span>
                  </div>
                  <p className="dream-journal-preview">{summaryText}</p>
                </button>

                {expanded && (
                  <div className="dream-journal-detail">
                    <div className="routine-run-meta-bar">
                      {entry.started_at && (
                        <span>Started: {formatRunTimestamp(entry.started_at, hostTimezone)}</span>
                      )}
                      {entry.finished_at && (
                        <span>Finished: {formatRunTimestamp(entry.finished_at, hostTimezone)}</span>
                      )}
                      {stageLabel && entry.status === "running" && (
                        <span>Stage: {stageLabel}</span>
                      )}
                    </div>

                    <div className="dream-journal-summary">
                      <Markdown>{summaryText}</Markdown>
                    </div>

                    {(stats.length > 0 || highlights.deepDreamingBadge) && (
                      <div className="dream-journal-stats" aria-label="Overnight highlights">
                        {highlights.deepDreamingBadge && (
                          <StatusPill tone={highlights.deepDreamingBadge.tone}>
                            {highlights.deepDreamingBadge.text}
                          </StatusPill>
                        )}
                        {stats.map((stat) => (
                          <span key={stat} className="dream-stat-chip">
                            <Sparkles size={12} aria-hidden="true" />
                            {stat}
                          </span>
                        ))}
                      </div>
                    )}

                    {highlights.topicsRead.length > 0 && (
                      <div className="dream-journal-section">
                        <h4>
                          <Globe size={13} aria-hidden="true" />
                          Topics read overnight
                        </h4>
                        <ul className="dream-topic-list">
                          {highlights.topicsRead.map((topic) => (
                            <li key={topic} className="dream-topic-chip">
                              <BookOpen size={12} aria-hidden="true" />
                              {topic}
                            </li>
                          ))}
                        </ul>
                      </div>
                    )}

                    {skipNotice && entry.journal_summary?.trim() && (
                      <Notice tone="info">{skipNotice}</Notice>
                    )}

                    {highlights.notices.map((notice, idx) => (
                      <Notice key={`${entry.id}-notice-${idx}`} tone="info">
                        {notice}
                      </Notice>
                    ))}
                  </div>
                )}
              </article>
            );
          })}
        </div>
      )}

      {hasMore && (
        <div className="dream-journal-more">
          <Button busy={loadingMore} busyLabel="Loading…" onClick={() => void loadMore()}>
            Show older nights
          </Button>
        </div>
      )}
    </div>
  );
}
