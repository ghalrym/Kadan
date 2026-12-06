/** One plain sentence for the screen, and the original text for **Details**. */
export interface Problem {
  message: string;
  detail?: string;
}

/** Fills in the shared sentences: "Can't connect to {destination}." and "Can't find this {item}." */
export interface ProblemAbout {
  /** Where the request went. Defaults to "Kadan". */
  destination?: string;
  /** The item involved, for example "chat", "task" or "routine". Defaults to "item". */
  item?: string;
}

/** A problem worded by the UI itself, shown exactly as written. */
export class PlainError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "PlainError";
  }
}

/** A failure that can be repeated: `ProblemMessage` shows **Try again** for it. */
export interface Retryable {
  cause: unknown;
  retry: () => void;
}

export function retryable(cause: unknown, retry: () => void): Retryable {
  return { cause, retry };
}

export function isRetryable(value: unknown): value is Retryable {
  return typeof value === "object" && value !== null && "cause" in value
    && typeof (value as Retryable).retry === "function";
}

export const SOMETHING_WENT_WRONG = "Something went wrong.";
export const SIGN_IN_AGAIN = "Sign in again.";
export const KADAN_BUSY = "Kadan is busy. Try again in a moment.";
export const changedElsewhere = (item = "item") => `This ${item} changed somewhere else. Reload it, then try again.`;
export const cantConnect = (destination = "Kadan") => `Can't connect to ${destination}.`;
export const cantFind = (item = "item") => `Can't find this ${item}.`;

interface ErrorLike {
  name: string;
  message: string;
  status?: unknown;
}

// Duck-typed so errors from other realms (tests, workers) are recognised too.
function errorLike(value: unknown): value is ErrorLike {
  return typeof value === "object" && value !== null
    && typeof (value as ErrorLike).name === "string" && typeof (value as ErrorLike).message === "string";
}

const NETWORK_FAILURE = /failed to fetch|networkerror|load failed|network request failed/i;

function sentenceFor(status: number, about: ProblemAbout): string {
  if (status === 0 || status === 502 || status === 504) return cantConnect(about.destination);
  if (status === 401) return SIGN_IN_AGAIN;
  if (status === 404) return cantFind(about.item);
  if (status === 409) return changedElsewhere(about.item);
  if (status === 423 || status === 429 || status === 503) return KADAN_BUSY;
  return SOMETHING_WENT_WRONG;
}

/**
 * Turn anything a screen caught into one plain sentence. The original text stays in `detail`.
 * Strings and `PlainError`s were written by the UI and are shown as they are.
 */
export function describeProblem(value: unknown, about: ProblemAbout = {}): Problem {
  if (isRetryable(value)) return describeProblem(value.cause, about);
  if (typeof value === "string") return { message: value };
  if (errorLike(value)) {
    if (value.name === "PlainError") return { message: value.message };
    if (typeof value.status === "number") {
      return { message: sentenceFor(value.status, about), detail: value.message };
    }
    if (value.name === "TypeError" && NETWORK_FAILURE.test(value.message)) {
      return { message: cantConnect(about.destination), detail: value.message };
    }
    return { message: SOMETHING_WENT_WRONG, detail: value.message || value.name };
  }
  if (typeof value === "object" && value !== null && typeof (value as Problem).message === "string") {
    const problem = value as Problem;
    return problem.detail ? { message: problem.message, detail: problem.detail } : { message: problem.message };
  }
  return { message: SOMETHING_WENT_WRONG, detail: value == null ? undefined : String(value) };
}

/**
 * Service text still names Kadan's old management pages ("Kadan Server → AI models").
 * Shown under Details, it points at the Settings section that replaced them instead.
 */
export function plainServiceText(text: string): string {
  return text
    .replace(/Kadan Server\s*(?:→|->|under)\s*AI models/g, "Settings › AI models")
    .replace(/AI models in Kadan Server/g, "AI models in Settings")
    .replace(/Kadan Server/g, "Kadan");
}

/** True when there is something to show: not null, undefined, false or "". */
export function hasProblem(value: unknown): boolean {
  return value !== null && value !== undefined && value !== false && value !== "";
}

/** What a person asked for help with: the plain sentence they saw and the service's own text. */
export interface HelpRequest {
  message?: string;
  detail: string;
}

let helpHandler: ((request: HelpRequest) => void) | null = null;

/** The app registers how Help opens a new task; screens without one keep Copy instead. */
export function setHelpHandler(handler: ((request: HelpRequest) => void) | null): void {
  helpHandler = handler;
}

export function helpAvailable(): boolean {
  return helpHandler !== null;
}

export function requestHelp(request: HelpRequest): void {
  helpHandler?.(request);
}

/**
 * The new task a Help click starts: the problem quoted, where to look, and a request to fix it.
 * `logs` are recent lines from Kadan's own services, when the desktop app can read them.
 */
export function helpTaskPrompt(request: HelpRequest, logs: string[] = []): string {
  const quote = (text: string) => text.split("\n").map((line) => `> ${line}`).join("\n");
  return [
    "Kadan showed me a problem and I'd like your help fixing it.",
    "",
    request.message ? `What Kadan said: ${request.message}` : "",
    "The details:",
    quote(request.detail),
    "",
    (logs.length
      ? "Where to look: Kadan's recent service logs are below (the full list is in Settings › Advanced › Logs). "
      : "Where to look: Kadan's service logs are in Settings › Advanced › Logs. ") +
      "Kadan runs on this computer as the Kadan desktop app, which starts its API, agent runner and AI model workers.",
    logs.length ? `\nRecent logs:\n\`\`\`\n${logs.join("\n")}\n\`\`\`` : "",
    "",
    "Please find what is going wrong, explain it to me in plain words, and fix it if you can. " +
      "Ask me before changing anything outside Kadan.",
  ].filter((line, index, all) => line !== "" || all[index - 1] !== "").join("\n").trim();
}
