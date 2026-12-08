import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";
import { runInNewContext } from "node:vm";
import ts from "typescript";

const transpiledCache = new Map();

function transpile(file) {
  let output = transpiledCache.get(file);
  if (output === undefined) {
    output = ts.transpileModule(
      readFileSync(new URL(file, import.meta.url), "utf8"),
      { compilerOptions: { module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2022, jsx: ts.JsxEmit.ReactJSX } },
    ).outputText;
    transpiledCache.set(file, output);
  }
  return output;
}

function loadHelpers() {
  const exports = {};
  runInNewContext(transpile("./groupChat.ts"), { exports, URL });
  return exports;
}

function elements(node) {
  if (!node || typeof node !== "object") return [];
  return [node, ...[node.props?.children, node.props?.actions, node.props?.action, node.props?.problem, node.props?.notices, node.props?.status, node.props?.context, node.props?.footer, node.props?.tools, node.props?.hint].flat(Infinity).flatMap(child => elements(child ?? null))];
}

function textOf(node) {
  if (typeof node === "string" || typeof node === "number") return String(node);
  if (!node || typeof node !== "object") return "";
  return [node.props?.children, node.props?.actions, node.props?.action, node.props?.problem, node.props?.notices, node.props?.status, node.props?.context, node.props?.footer, node.props?.tools, node.props?.hint].flat(Infinity).map(textOf).join("");
}

function renderGroupChat({ stateValues = [], props = {}, desktop } = {}) {
  const jsx = (type, p) => ({ type, props: p });
  const helpers = loadHelpers();
  let stateIdx = 0;
  const setters = [];
  const modules = {
    react: {
      useCallback: fn => fn,
      useEffect() {},
      useLayoutEffect() {},
      useRef: current => ({ current }),
      useState: initial => {
        const idx = stateIdx++;
        const value =
          idx in stateValues
            ? stateValues[idx]
            : typeof initial === "function"
              ? initial()
              : initial;
        const setter = () => {};
        setters.push(setter);
        return [value, setter];
      },
    },
    "react/jsx-runtime": { jsx, jsxs: jsx, Fragment: "Fragment" },
    "lucide-react": new Proxy({}, { get: (_, name) => String(name) }),
    "./api": { api: async () => ({}) },
    "./desktop": desktop ?? {
      isDesktopApp: () => false,
      saveDesktopDownload: async () => ({
        saved: false,
        cancelled: false,
        path: null,
        filename: null,
        supported: false,
      }),
    },
    "./groupChat": helpers,
    "./Markdown": { default: ({ children }) => ({ type: "Markdown", props: { children } }) },
    "./Pet.tsx": { default: "Pet", useMood: resting => [resting] },
    "./pet": { agentHue: () => 200 },
    "./PetAvatar": { ParticipantAvatar: "ParticipantAvatar", UserAvatar: "UserAvatar" },
    "./PetContext": { useAgentPet: () => null, usePetRefJob: () => null },
    "./PetEditor": { default: "PetEditor" },
    "./ProblemMessage": { default: "ProblemMessage", ProblemDetails: "ProblemDetails" },
    "./Dialog": { default: "Dialog" },
    "./ui": { Notice: "Notice", StatusPill: "StatusPill", EmptyState: "EmptyState", Loading: "Loading", Button: "Button", Choice: "Choice" },
    "./agentRuns": {
      readinessStatus: (name, status) => {
        if (!status || status.hikari?.state === "ready") return null;
        if (status.hikari?.state === "model_required" && status.hikari?.download_state === "downloading") {
          return { text: `${name} can chat as soon as its download finishes.`, tone: "busy", fix: "progress" };
        }
        return { text: `${name} isn't ready yet.`, tone: "warn", fix: "ai-models" };
      },
    },
    "./ChatComposer": { default: "ChatComposer", useUndoDiscard: () => ({ discard() {}, clear() {}, notice: null }) },
    "./ChatStatusLine": { default: "ChatStatusLine" },
    "./popover": { usePopover: () => "down" },
    "./confirmLabels": { busyLabel: (label) => `${label}…`, confirmBusyLabel: (label) => `${label}…` },
    "./problem": { retryable: (cause, retry) => ({ cause, retry }) },
    "./ConfirmDialog": { default: "ConfirmDialog" },
    "./profile": { USER_SEED: "kadan:user" },
    "./uuid": { randomUuid: () => "00000000-0000-0000-0000-000000000099" },
  };
  const exports = {};
  runInNewContext(transpile("./GroupChat.tsx"), {
    exports,
    sessionStorage: { getItem: () => null, setItem() {}, removeItem() {} },
    require: name => {
      assert.ok(name in modules, `Unexpected import: ${name}`);
      return modules[name];
    },
  });
  return exports.default({
    agentKey: "kadan",
    agentName: "Kadan",
    profile: { display_name: "Andrew", pet: null, version: 1 },
    onEditProfile() {},
    onEditAgentPet() {},
    status: {
      tsuchi: { state: "ready", message: "Connected" },
      hikari: { state: "ready", message: "Ready", model_id: "inkling-2-mini-iq4-nl" },
    },
    ...props,
  });
}

const SAMPLE_PARTICIPANTS = [
  {
    id: "p-kadan",
    room_id: "room-1",
    handle: "kadan",
    display_name: "Kadan",
    kind: "kadan_agent",
    agent_key: "kadan",
    description: "Built-in Kadan agent",
    enabled: true,
    revoked_at: null,
    last_seen_at: null,
    cursor_seq: 2,
    version: 1,
    created_at: "2026-11-27T12:00:00Z",
    updated_at: "2026-11-27T12:00:00Z",
    push_status: "built_in",
    push_status_detail: "Wakes automatically when tagged or handed the turn.",
    active_subscriptions: 0,
  },
  {
    id: "p-dot",
    room_id: "room-1",
    handle: "dot",
    display_name: "Dot",
    kind: "external_agent",
    agent_key: null,
    description: "Code reviewer",
    enabled: true,
    revoked_at: null,
    last_seen_at: "2026-11-27T15:59:00Z",
    cursor_seq: 2,
    version: 1,
    created_at: "2026-11-27T12:00:00Z",
    updated_at: "2026-11-27T12:00:00Z",
    push_status: "active",
    push_status_detail: "Push wake-ups are active.",
    active_subscriptions: 1,
  },
  {
    id: "p-paused",
    room_id: "room-1",
    handle: "paused-bot",
    display_name: "Paused Bot",
    kind: "external_agent",
    agent_key: null,
    description: "",
    enabled: false,
    revoked_at: null,
    last_seen_at: null,
    cursor_seq: 0,
    version: 2,
    created_at: "2026-11-27T12:00:00Z",
    updated_at: "2026-11-27T12:00:00Z",
    push_status: "paused",
    push_status_detail: "Paused. Resume to allow replies and push wake-ups.",
    active_subscriptions: 0,
  },
];

const plain = value => JSON.parse(JSON.stringify(value));

test("@mention detection, filtering, insertion, and tagged participant resolution", () => {
  const {
    findActiveMention,
    filterMentionCandidates,
    applyMention,
    resolveTaggedParticipantIds,
  } = loadHelpers();

  const m = findActiveMention("Hey @do", 7);
  assert.deepEqual(plain(m), { start: 4, end: 7, query: "do" });

  // Paused participants are excluded from autocomplete candidates.
  const candidates = filterMentionCandidates(SAMPLE_PARTICIPANTS, "do");
  assert.deepEqual(plain(candidates.map(p => p.handle)), ["dot"]);
  const allActive = filterMentionCandidates(SAMPLE_PARTICIPANTS, "");
  assert.deepEqual(plain(allActive.map(p => p.handle)), ["kadan", "dot"]);

  const applied = applyMention("Hey @do", m, "dot");
  assert.equal(applied.text, "Hey @dot ");
  assert.equal(applied.cursor, 9);

  // Combines chip selection + inline @mentions, deduplicates, and ignores paused handles.
  const tagged = resolveTaggedParticipantIds(
    "Hey @dot and @paused-bot",
    ["p-kadan", "p-dot"],
    SAMPLE_PARTICIPANTS,
  );
  assert.deepEqual(plain(tagged), ["p-kadan", "p-dot"]);
});

test("participantStatusBadge gives one status per agent and turnCapNotice explains the pause", () => {
  const { participantStatusBadge, participantProblem, turnCapNotice } = loadHelpers();
  const badge = (push_status, last_seen_at = null) => plain(participantStatusBadge({ push_status, last_seen_at }));

  assert.deepEqual(badge("built_in"), { label: "Connected", tone: "ok" });
  assert.deepEqual(badge("active"), { label: "Connected", tone: "ok" });
  assert.deepEqual(badge("idle", "2026-11-27T15:59:00Z"), { label: "Connected", tone: "ok" });
  assert.deepEqual(badge("paused"), { label: "Paused", tone: "warn" });
  assert.deepEqual(badge("idle"), { label: "Not connected", tone: "muted" });
  assert.deepEqual(badge("expired"), { label: "Not connected", tone: "warn" });
  assert.deepEqual(badge("error"), { label: "Not connected", tone: "problem" });
  assert.deepEqual(badge("revoked"), { label: "Removed", tone: "muted" });

  // Only a real problem keeps the service's text, for Details.
  assert.equal(participantProblem({ push_status: "error", push_status_detail: "Push failed: 500" }), "Push failed: 500");
  assert.equal(participantProblem({ push_status: "expired", push_status_detail: "Subscription expired" }), "Subscription expired");
  assert.equal(participantProblem({ push_status: "built_in", push_status_detail: "Wakes automatically." }), "");

  assert.equal(
    turnCapNotice({ consecutive_agent_turns: 2, max_consecutive_agent_turns: 6 }),
    null,
  );
  const banner = turnCapNotice({ consecutive_agent_turns: 6, max_consecutive_agent_turns: 6 });
  assert.ok(banner && banner.includes("paused") && banner.includes("Send a message"));
});

const READY_PLUGIN_READINESS = {
  ready: true,
  can_manage_remote_access: true,
  owner_password_configured: true,
  tailscale_installed: true,
  tailscale_connected: true,
  tailscale_state: "connected",
  tailscale_funnel_enabled: true,
  public_url: "https://home-pc.tail1234.ts.net",
  mcp_url: "https://home-pc.tail1234.ts.net/kadan/mcp/group-chat",
  blocking_reason: null,
  message: "Ready to download. Your public Group Chat link is built into the plugin automatically.",
};

test("replyTargets asks the main agent by default, and replyHint says who will reply", () => {
  const { replyTargets, replyHint, joinNames } = loadHelpers();
  assert.deepEqual(plain(replyTargets([], "p-kadan", false)), ["p-kadan"]);
  assert.deepEqual(plain(replyTargets([], "p-kadan", true)), []);
  assert.deepEqual(plain(replyTargets(["p-dot"], "p-kadan", true)), ["p-dot"]);
  assert.deepEqual(plain(replyTargets([], null, false)), []);
  assert.equal(joinNames(["Kadan", "Dot", "Sol"]), "Kadan, Dot and Sol");
  assert.equal(replyHint(["Kadan"]), "Kadan will be asked to reply.");
  assert.equal(replyHint(["Kadan", "Dot"]), "Kadan and Dot will be asked to reply.");
  assert.equal(replyHint([]), "No one will be asked to reply.");
});

test("GroupChat renders messages, turn-cap notice, the People & agents drawer with card menus, ready ChatGPT plugin, and the one-time connection code", () => {
  const snapshot = {
    room: {
      id: "room-1",
      title: "Group Chat",
      consecutive_agent_turns: 6,
      max_consecutive_agent_turns: 6,
      version: 3,
      created_at: "2026-11-27T12:00:00Z",
      updated_at: "2026-11-27T12:10:00Z",
    },
    participants: SAMPLE_PARTICIPANTS,
    messages: [
      {
        id: "m-1",
        room_id: "room-1",
        seq: 1,
        sender_kind: "user",
        participant_id: null,
        sender_name: "You",
        content: "Hey @dot review this",
        handoff_to_participant_ids: ["p-dot"],
        handoff_suppressed: false,
        reply_to_message_id: null,
        client_request_id: null,
        created_at: "2026-11-27T12:01:00Z",
      },
      {
        id: "m-2",
        room_id: "room-1",
        seq: 2,
        sender_kind: "external_agent",
        participant_id: "p-dot",
        sender_name: "Dot",
        content: "Looks good, over to @kadan",
        handoff_to_participant_ids: [],
        handoff_suppressed: true,
        reply_to_message_id: null,
        client_request_id: null,
        created_at: "2026-11-27T12:02:00Z",
      },
    ],
    latest_seq: 2,
    has_more: false,
    turn_cap_reached: true,
    mcp_url: "http://127.0.0.1:8000/kadan/mcp/group-chat",
    public_url: "https://home-pc.tail1234.ts.net",
    plugin_readiness: READY_PLUGIN_READINESS,
  };

  // Match GroupChat.tsx useState slot order:
  // 0: snapshot, 1: messages, 2: hasOlder, 3: loading, 4: loadingOlder,
  // 5: error, 6: notice, 7: drawerOpen, 8: draft, 9: selectedTags,
  // 10: pendingOutbox, 11: sending, 12: mention, 13: mentionIndex, 14: away,
  // 15: newName, 16: newDescription, 17: managing, 18: credential
  const stateValues = [];
  stateValues[0] = snapshot;
  stateValues[1] = snapshot.messages;
  stateValues[3] = false;
  stateValues[7] = true; // drawerOpen
  stateValues[18] = {
    participantName: "Dot",
    handle: "dot",
    mcpUrl: snapshot.mcp_url,
    bearerToken: "kdn_gc_one_time_secret_token",
    rotated: false,
  };

  const tree = renderGroupChat({ stateValues });
  const all = elements(tree);
  const fullText = textOf(tree);

  // Turn-cap notice is displayed clearly.
  assert.ok(fullText.includes("Reply paused. Send a message to continue."));

  // Messages, sender badges, and handoff/suppressed indicators render.
  const articles = all.filter(node => node.type === "article");
  assert.equal(articles.length, 2);
  assert.equal(textOf(articles[0]).includes("Tagged"), false);
  assert.equal(all.some(node => node.props?.className === "gc-handoff-chip"), false);
  assert.ok(textOf(articles[1]).includes("Outside agent"));
  assert.ok(textOf(articles[1]).includes("Reply paused"));

  // Discord-style rows: each sender block opens with an avatar and name; the user shows their profile name.
  assert.ok(articles.every(node => node.props.className.includes("starts-block")));
  assert.ok(textOf(articles[0]).startsWith("Andrew"));
  assert.ok(elements(articles[0]).some(node => node.type === "UserAvatar"));
  assert.equal(elements(articles[1]).find(node => node.type === "ParticipantAvatar").props.participant.handle, "dot");
  assert.ok(all.some(node => node.props?.role === "separator"));

  // Clickable participant chips render for active agents (Kadan + Dot, not Paused Bot), without handles.
  const chips = all.filter(node => node.type === "button" && node.props?.className?.includes("gc-chip"));
  assert.equal(chips.length, 2);
  assert.equal(chips.some(chip => textOf(chip).includes("@")), false);
  // Nobody is tagged in the draft, so the main agent is asked to reply.
  assert.equal(chips[0].props["aria-pressed"], true);
  assert.equal(chips[1].props["aria-pressed"], false);
  const composer = all.find(node => node.type === "ChatComposer");
  assert.equal(composer.props.placeholder, "Message the group");
  // The selected chip already shows who will answer, so there is no second reply note.
  assert.equal(composer.props.hint, undefined);
  assert.deepEqual(plain(composer.props.more.map(item => item.label)), ["Don't ask anyone to reply"]);

  // The drawer's Connect ChatGPT block is one line and one Start button; the steps live in their own dialog.
  const drawer = all.find(node => node.type === "aside" && node.props?.className === "group-chat-drawer");
  assert.ok(drawer);
  const drawerText = textOf(drawer);
  assert.ok(drawerText.includes("Connect ChatGPT"));
  assert.ok(drawerText.includes("Ready"));
  assert.ok(drawerText.includes("Add Kadan to ChatGPT in 4 steps."));
  assert.equal(drawerText.includes("Add custom MCP server"), false);
  assert.equal(drawerText.includes("group_chat.turn_requested"), false);
  assert.equal(drawerText.includes(".zip"), false);
  assert.ok(elements(drawer).some(node => node.type === "button" && textOf(node) === "Start setup"));
  assert.equal(all.some(node => node.props?.className === "gc-chatgpt-dialog"), false);
  assert.equal(elements(drawer).some(node => node.type === "input" && node.props?.type === "url"), false);
  assert.equal(
    all.some(node => node.type === "a" && node.props?.href === "/kadan/api/group-chat/chatgpt-plugin.zip"),
    false,
  );
  assert.ok(drawerText.includes("People & agents"));
  assert.ok(drawerText.includes("Connect an AI agent"));
  assert.equal(drawerText.includes("Create connection key"), false);
  assert.equal(drawerText.includes("Built-in agent"), false);
  assert.equal(drawerText.includes("@dot"), false);

  // Each agent card is a name, one status, and one menu.
  const cards = elements(drawer).filter(node => node.props?.className?.startsWith?.("gc-participant-card"));
  assert.equal(cards.length, 4); // you + three agents
  const pills = cards.map(card => elements(card).filter(node => node.type === "StatusPill").map(textOf));
  assert.deepEqual(plain(pills), [["You"], ["Connected"], ["Connected"], ["Paused"]]);
  const menus = cards.map(card => elements(card).filter(node => node.props?.items).map(node => node.props.items.map(item => item.label)));
  assert.deepEqual(plain(menus), [
    [["Edit profile"]],
    [["Edit pet"]],
    [["Edit pet", "Rename", "Pause", "Replace connection code", "Disconnect"]],
    [["Edit pet", "Rename", "Resume", "Replace connection code", "Disconnect"]],
  ]);
  // The built-in agent's service note is not a problem, so it stays out of Details.
  assert.equal(elements(cards[1]).find(node => node.type === "ProblemDetails").props.detail, "");

  // The one-time code shows in its own dialog with Copy, and closing asks first until it is copied.
  const codeDialog = all.find(node => node.props?.labelledBy === "gc-code-title");
  assert.ok(codeDialog);
  const codeText = textOf(codeDialog);
  assert.ok(codeText.includes("kdn_gc_one_time_secret_token"));
  assert.ok(codeText.includes("You'll only see it once"));
  assert.deepEqual(plain(elements(codeDialog).filter(node => node.props?.["aria-label"]?.startsWith?.("Copy")).map(node => node.props["aria-label"])), ["Copy connection code", "Copy Group Chat address"]);
  assert.ok(codeText.includes("Copy"));
  assert.equal(drawerText.includes("kdn_gc_one_time_secret_token"), false);
});

test("the main agent replies by default until the person turns it off or tags someone", () => {
  const snapshot = {
    room: { id: "room-1", title: "Group Chat", consecutive_agent_turns: 0, max_consecutive_agent_turns: 6, version: 1, created_at: "2026-11-27T12:00:00Z", updated_at: "2026-11-27T12:00:00Z" },
    participants: SAMPLE_PARTICIPANTS, messages: [], latest_seq: 0, has_more: false,
    turn_cap_reached: false, mcp_url: "https://kadan.local/kadan/mcp/group-chat",
  };
  const base = [];
  base[0] = snapshot;
  base[1] = [];
  base[3] = false;

  const empty = elements(renderGroupChat({ stateValues: base }));
  const emptyText = textOf(empty.find(node => node.type === "section"));
  assert.ok(emptyText.includes("Type @ to ask a different agent to reply.") || emptyText.includes("Add more agents from People & agents."));

  const off = [...base];
  off[28] = true; // noReply
  const offComposer = elements(renderGroupChat({ stateValues: off })).find(node => node.type === "ChatComposer");
  assert.ok(textOf(offComposer.props.hint).includes("No one will be asked to reply."));
  assert.deepEqual(plain(offComposer.props.more.map(item => item.label)), ["Ask Kadan to reply"]);

  const tagged = [...base];
  tagged[8] = "@dot please look";
  const taggedAll = elements(renderGroupChat({ stateValues: tagged }));
  const taggedComposer = taggedAll.find(node => node.type === "ChatComposer");
  assert.equal(taggedComposer.props.hint, undefined);
  assert.equal(taggedComposer.props.more[0].disabled, true);
});

test("Connect an agent opens its own dialog with a name and what it helps with", () => {
  const stateValues = [];
  stateValues[3] = false;
  stateValues[7] = true;
  stateValues[29] = true; // adding
  const all = elements(renderGroupChat({ stateValues }));
  const dialog = all.find(node => node.props?.labelledBy === "gc-add-agent-title");
  assert.ok(dialog);
  assert.equal(dialog.props.title, "Connect an AI agent");
  const text = textOf(dialog);
  for (const label of ["Name", "What it helps with", "Cancel", "Connect"]) assert.ok(text.includes(label), label);
});

test("groupChatRows groups one sender's nearby messages and labels each day", () => {
  const { groupChatRows, dayLabel } = loadHelpers();
  const message = (id, sender_kind, participant_id, created_at) => ({ id, sender_kind, participant_id, sender_name: id, created_at });
  const now = new Date(2026, 10, 27, 18, 0);
  const at = (day, hour, minute) => new Date(2026, 10, day, hour, minute).toISOString();
  const rows = groupChatRows([
    message("a", "user", null, at(26, 9, 0)),
    message("b", "user", null, at(27, 9, 0)),
    message("c", "user", null, at(27, 9, 5)),
    message("d", "external_agent", "dot", at(27, 9, 6)),
    message("e", "external_agent", "dot", at(27, 9, 20)),
    message("f", "external_agent", "sol", at(27, 9, 21)),
  ], now);
  assert.deepEqual(plain(rows.map(row => [row.message.id, row.startsBlock, row.dayLabel])), [
    ["a", true, "Yesterday"],
    ["b", true, "Today"],
    ["c", false, null],
    ["d", true, null],
    ["e", true, null],
    ["f", true, null],
  ]);
  assert.equal(dayLabel(new Date(2025, 0, 2), now).includes("2025"), true);
});

test("isAwaitingReply follows the latest hand-off until the agent answers or the window passes", () => {
  const { isAwaitingReply, messageSnippet, groupChatRows } = loadHelpers();
  const now = Date.parse("2026-11-27T12:10:00Z");
  const msg = (participant_id, handoff, created_at, handoff_suppressed = false) => ({
    participant_id, handoff_to_participant_ids: handoff, handoff_suppressed, created_at,
  });
  assert.equal(isAwaitingReply([msg(null, ["k"], "2026-11-27T12:08:00Z")], "k", now), true);
  assert.equal(isAwaitingReply([msg(null, ["k"], "2026-11-27T12:08:00Z"), msg("k", [], "2026-11-27T12:09:00Z")], "k", now), false);
  assert.equal(isAwaitingReply([msg(null, ["k"], "2026-11-27T12:00:00Z")], "k", now), false);
  assert.equal(isAwaitingReply([msg("d", ["k"], "2026-11-27T12:09:00Z", true)], "k", now), false);
  assert.equal(isAwaitingReply([msg(null, ["d"], "2026-11-27T12:09:00Z")], "k", now), false);

  assert.equal(messageSnippet("one\n\ntwo   three"), "one two three");
  assert.equal(messageSnippet("x".repeat(100), 10), `${"x".repeat(9)}…`);

  const rows = groupChatRows([
    { id: "a", sender_kind: "user", participant_id: null, sender_name: "You", created_at: "2026-11-27T12:00:00Z" },
    { id: "b", sender_kind: "user", participant_id: null, sender_name: "You", created_at: "2026-11-27T12:01:00Z", reply_to_message_id: "z" },
  ], new Date("2026-11-27T13:00:00Z"));
  assert.equal(rows[1].startsBlock, true);
});

test("replying shows the quoted message, a reply bar, highlighted mentions and the replying indicator", () => {
  const now = new Date().toISOString();
  const original = {
    id: "m-1", room_id: "room-1", seq: 1, sender_kind: "external_agent", participant_id: "p-dot", sender_name: "Dot",
    content: "Here is the plan", handoff_to_participant_ids: [], handoff_suppressed: false,
    reply_to_message_id: null, client_request_id: null, created_at: now,
  };
  const reply = {
    ...original, id: "m-2", seq: 2, sender_kind: "user", participant_id: null, sender_name: "You",
    content: "Thanks @dot, over to @kadan", handoff_to_participant_ids: ["p-kadan"], reply_to_message_id: "m-1",
  };
  const snapshot = {
    room: { id: "room-1", title: "Group Chat", consecutive_agent_turns: 0, max_consecutive_agent_turns: 6, version: 1, created_at: now, updated_at: now },
    participants: SAMPLE_PARTICIPANTS, messages: [original, reply], latest_seq: 2, has_more: false,
    turn_cap_reached: false, mcp_url: "https://kadan.local/kadan/mcp/group-chat",
  };
  const stateValues = [];
  stateValues[0] = snapshot;
  stateValues[1] = snapshot.messages;
  stateValues[3] = false;
  stateValues[25] = original; // replyTo
  const tree = renderGroupChat({ stateValues });
  const all = elements(tree);

  const quote = all.find(node => node.props?.className === "gc-reply-ref");
  assert.ok(textOf(quote).includes("Dot"));
  assert.ok(textOf(quote).includes("Here is the plan"));

  const bar = all.find(node => node.props?.className === "gc-replying-to");
  assert.ok(textOf(bar).includes("Replying to Dot"));

  const markdown = all.filter(node => node.props?.mentions);
  assert.equal(markdown.length, 2);
  assert.deepEqual([...markdown[1].props.mentions].sort(), ["dot", "kadan", "paused-bot"]);

  const replying = all.find(node => node.props?.className === "gc-replying");
  assert.ok(textOf(replying).includes("Kadan is replying"));

  assert.ok(all.some(node => node.props?.["aria-label"] === "Reply to Dot"));
});

test("sortDirectChats puts the most recent private chats first, then the rest by name", () => {
  const { sortDirectChats } = loadHelpers();
  const chat = (name, last_message_at = null) => ({ participant: { display_name: name }, last_message_at });
  assert.deepEqual(
    plain(sortDirectChats([chat("Zed"), chat("Ann"), chat("Old", "2026-11-26T10:00:00Z"), chat("New", "2026-11-27T10:00:00Z")]))
      .map(item => item.participant.display_name),
    ["New", "Old", "Ann", "Zed"],
  );
});

test("a private chat shows only its agent, always asks it to reply, and hides room controls", () => {
  const now = new Date().toISOString();
  const snapshot = {
    room: { id: "dm", title: "Dot", kind: "direct", direct_participant_id: "p-dot", consecutive_agent_turns: 0, max_consecutive_agent_turns: 6, version: 1, created_at: now, updated_at: now },
    participants: [SAMPLE_PARTICIPANTS[1]], messages: [], latest_seq: 0, has_more: false,
    turn_cap_reached: false, mcp_url: "https://kadan.local/kadan/mcp/group-chat",
  };
  const stateValues = [];
  stateValues[0] = snapshot;
  stateValues[3] = false;
  const tree = renderGroupChat({ stateValues, props: { directParticipantId: "p-dot" } });
  const all = elements(tree);
  const text = textOf(tree);

  assert.equal(tree.props["aria-label"], "Chat with Dot");
  assert.ok(text.includes("Your private chat with Dot"));
  const { formatLastSeen } = loadHelpers();
  const seenNow = new Date("2026-11-27T16:00:00Z");
  assert.equal(formatLastSeen("2026-11-27T15:59:00Z", seenNow), "Last seen 1 minute ago");
  assert.equal(formatLastSeen("2026-11-27T13:00:00Z", seenNow), "Last seen 3 hours ago");
  assert.equal(formatLastSeen("2026-11-25T16:00:00Z", seenNow), "Last seen 2 days ago");
  assert.ok(text.includes("Dot will be asked to reply."));
  assert.equal(all.find(node => node.type === "ChatComposer").props.more, undefined);
  assert.equal(all.some(node => node.props?.className === "gc-tag-bar"), false);
  assert.equal(text.includes("People & agents"), false);
  assert.equal(all.find(node => node.type === "ChatComposer").props.placeholder, "Message Dot");
  assert.ok(all.some(node => node.type === "button" && textOf(node) === "Edit pet"));
});

test("pluginReadinessSummary gives one plain line and one Set up button, with the details kept for Details", () => {
  const { pluginReadinessSummary } = loadHelpers();

  const checking = pluginReadinessSummary(null);
  assert.equal(checking.ready, false);
  assert.equal(checking.checking, true);
  assert.equal(checking.badgeLabel, "Checking…");
  assert.equal(checking.detail, "Checking access for ChatGPT…");

  const base = {
    ready: false,
    can_manage_remote_access: true,
    owner_password_configured: false,
    tailscale_installed: false,
    tailscale_connected: false,
    tailscale_state: "not_installed",
    tailscale_funnel_enabled: false,
    public_url: null,
    mcp_url: null,
    blocking_reason: "owner_password_required",
    message: "Create an owner password in Settings → Remote access before connecting ChatGPT.",
  };
  const noPassword = pluginReadinessSummary(base);
  assert.equal(noPassword.ready, false);
  assert.equal(noPassword.badgeLabel, "Setup needed");
  assert.equal(noPassword.detail, "Access from other devices isn't set up yet.");
  assert.equal(noPassword.actionLabel, "Set up");
  assert.equal(noPassword.serviceMessage, base.message);
  assert.deepEqual(plain(noPassword.checklist.map(i => i.label)), [
    "Kadan password set",
    "Tailscale connected",
    "My devices and apps I connect",
  ]);
  assert.deepEqual(plain(noPassword.checklist.map(i => i.done)), [false, false, false]);

  // Every blocking reason leads to the same one button.
  for (const blocking_reason of ["tailscale_not_installed", "tailscale_needs_login", "tailscale_funnel_disabled", "tailscale_error"]) {
    const summary = pluginReadinessSummary({ ...base, owner_password_configured: true, blocking_reason });
    assert.equal(summary.actionLabel, "Finish setup");
    assert.equal(summary.detail, "Access from other devices isn't set up yet.");
  }

  const funnelOff = pluginReadinessSummary({
    ...base,
    owner_password_configured: true,
    tailscale_installed: true,
    tailscale_connected: true,
    tailscale_state: "connected",
    blocking_reason: "tailscale_funnel_disabled",
  });
  assert.deepEqual(plain(funnelOff.checklist.map(i => i.done)), [true, true, false]);

  const remoteUnready = pluginReadinessSummary({ ...base, can_manage_remote_access: false });
  assert.equal(remoteUnready.canManage, false);
  assert.equal(remoteUnready.actionLabel, "Set up");
  assert.equal(remoteUnready.detail, "Access from other devices isn't set up yet. Set it up on the computer running Kadan.");

  const ready = pluginReadinessSummary(READY_PLUGIN_READINESS);
  assert.equal(ready.ready, true);
  assert.equal(ready.badgeLabel, "Ready");
  assert.equal(ready.badgeTone, "ok");
  assert.equal(ready.detail, "Add Kadan to ChatGPT in 4 steps.");
  assert.deepEqual(plain(ready.checklist.map(i => i.done)), [true, true, true]);
});

test("the wake-up message reads plainly and the copied text still names the wake-up event", () => {
  const { CHATGPT_WAKEUP_MESSAGE, CHATGPT_DOT_WAKEUP_PROMPT, CHATGPT_SETUP_STEPS } = loadHelpers();
  assert.equal(CHATGPT_SETUP_STEPS, 4);
  assert.equal(CHATGPT_WAKEUP_MESSAGE.includes("group_chat.turn_requested"), false);
  assert.equal(CHATGPT_WAKEUP_MESSAGE.includes("Dot"), false);
  assert.ok(CHATGPT_DOT_WAKEUP_PROMPT.startsWith(CHATGPT_WAKEUP_MESSAGE));
  assert.ok(CHATGPT_DOT_WAKEUP_PROMPT.includes("group_chat.turn_requested"));
});

const CONNECT_SNAPSHOT = {
  room: {
    id: "room-1",
    title: "Group Chat",
    consecutive_agent_turns: 0,
    max_consecutive_agent_turns: 6,
    version: 1,
    created_at: "2026-11-27T12:00:00Z",
    updated_at: "2026-11-27T12:00:00Z",
  },
  participants: SAMPLE_PARTICIPANTS,
  messages: [],
  latest_seq: 0,
  has_more: false,
  turn_cap_reached: false,
  mcp_url: "http://127.0.0.1:8000/kadan/mcp/group-chat",
};

function connectState(plugin_readiness, chatgptStep = null) {
  const state = [];
  state[0] = { ...CONNECT_SNAPSHOT, plugin_readiness };
  state[1] = [];
  state[3] = false;
  state[7] = true;
  state[32] = chatgptStep;
  return state;
}

test("Connect ChatGPT shows one line and one Set up button until access from other devices is ready", () => {
  const unready = {
    ready: false,
    can_manage_remote_access: true,
    owner_password_configured: true,
    tailscale_installed: true,
    tailscale_connected: true,
    tailscale_state: "connected",
    tailscale_funnel_enabled: false,
    public_url: null,
    mcp_url: null,
    blocking_reason: "tailscale_funnel_disabled",
    message: "Turn on Public link for external apps in Settings → Remote access so ChatGPT can reach Group Chat.",
  };
  let openedSettings = 0;
  const tree = renderGroupChat({
    stateValues: connectState(unready),
    props: { onOpenRemoteAccess: () => { openedSettings += 1; } },
  });
  const all = elements(tree);
  const box = all.find(node => node.props?.className === "gc-connection-box");
  assert.ok(textOf(box).includes("Setup needed"));
  assert.ok(textOf(box).includes("Access from other devices isn't set up yet."));

  // One main button, opening Settings at Access from other devices.
  const primary = elements(box).filter(node => node.type === "button" && node.props?.className?.includes("primary"));
  assert.equal(primary.length, 1);
  assert.equal(textOf(primary[0]), "Finish setup");
  primary[0].props.onClick();
  assert.equal(openedSettings, 1);
  assert.ok(elements(box).some(node => node.type === "button" && node.props?.["aria-label"] === "Check ChatGPT setup again"));

  // The technical checklist and the service's own text sit under Details.
  const details = elements(box).find(node => node.type === "details");
  assert.equal(textOf(details.props.children[0]), "Details");
  assert.ok(textOf(details).includes("Kadan password set"));
  assert.ok(textOf(details).includes("Tailscale connected"));
  assert.ok(textOf(details).includes("Turn on Public link for external apps"));
  const outside = textOf(box).replace(textOf(details), "");
  assert.equal(outside.includes("Tailscale"), false);
  assert.equal(outside.includes("Owner password"), false);
  assert.equal(all.some(node => node.type === "a" && node.props?.download === "kadan-group-chat-plugin.zip"), false);

  // While checking: the line only, no button and no Details.
  const checkingAll = elements(renderGroupChat({ stateValues: connectState(null), props: { onOpenRemoteAccess() {} } }));
  const checkingBox = checkingAll.find(node => node.props?.className === "gc-connection-box");
  assert.ok(textOf(checkingBox).includes("Checking access for ChatGPT…"));
  assert.equal(elements(checkingBox).some(node => node.type === "details"), false);
  assert.equal(elements(checkingBox).filter(node => node.type === "button").length, 1);
});

test("the Connect ChatGPT dialog walks through one step per screen with copy buttons", () => {
  const steps = [0, 1, 2, 3].map(step => {
    const all = elements(renderGroupChat({ stateValues: connectState(READY_PLUGIN_READINESS, step) }));
    const dialog = all.find(node => node.props?.className === "gc-chatgpt-dialog");
    assert.ok(dialog, `step ${step} renders the dialog`);
    return { dialog, text: textOf(dialog), buttons: elements(dialog).filter(node => node.type === "button") };
  });

  assert.ok(steps[0].text.includes("Step 1 of 4"));
  assert.ok(steps[0].text.includes("Add custom MCP server"));
  assert.deepEqual(steps[0].buttons.map(textOf), ["Cancel", "Next"]);

  assert.ok(steps[1].text.includes("Address to paste"));
  assert.ok(steps[1].text.includes("https://home-pc.tail1234.ts.net/kadan/mcp/group-chat"));
  assert.ok(steps[1].text.includes("OAuth"));
  assert.ok(steps[1].buttons.some(node => node.props["aria-label"] === "Copy address"));
  assert.deepEqual(steps[1].buttons.slice(-2).map(textOf), ["Back", "Next"]);

  assert.ok(steps[2].text.includes("Kadan password"));
  assert.ok(steps[2].text.includes("AI agent"));

  assert.ok(steps[3].text.includes("Step 4 of 4"));
  assert.ok(steps[3].text.includes("Please set up automatic replies in Kadan."));
  assert.equal(steps[3].text.includes("group_chat.turn_requested"), false);
  assert.ok(steps[3].buttons.some(node => textOf(node) === "Copy message"));
  assert.deepEqual(steps[3].buttons.slice(-2).map(textOf), ["Back", "Done"]);

  for (const { text } of steps) {
    assert.equal(text.includes("Dot"), false);
    assert.equal(text.includes("Tailscale"), false);
  }
});

test("a Group Chat message that didn't send shows in the shared composer, with problems above it", () => {
  const stateValues = [];
  stateValues[3] = false;
  stateValues[5] = new Error("offline");
  stateValues[10] = { client_request_id: "req-1", content: "Hello all", handoff_to_participant_ids: [], reply_to_message_id: null };
  const all = elements(renderGroupChat({ stateValues }));
  const composer = all.find(node => node.type === "ChatComposer");
  assert.equal(composer.props.unsent.content, "Hello all");
  for (const action of ["onRetry", "onEdit", "onDiscard"]) assert.equal(typeof composer.props.unsent[action], "function");
  assert.equal(composer.props.problem.type, "ProblemMessage");
  assert.equal(all.filter(node => node.type === "ProblemMessage" && node.props.error === stateValues[5]).length, 1);
  assert.equal(all.some(node => typeof node.props?.children === "string" && node.props.children.includes("may not have been sent")), false);
});

test("Group Chat shows the local agent's readiness strip in the composer while downloading", () => {
  const stateValues = [];
  stateValues[0] = {
    room: { id: "room-1", title: "Group Chat", consecutive_agent_turns: 0, max_consecutive_agent_turns: 6, version: 1, created_at: "2026-11-27T12:00:00Z", updated_at: "2026-11-27T12:00:00Z" },
    participants: SAMPLE_PARTICIPANTS,
    messages: [],
    has_more: false,
  };
  stateValues[3] = false;
  const onOpenSettings = () => {};
  const all = elements(renderGroupChat({
    stateValues,
    props: {
      onOpenSettings,
      status: {
        tsuchi: { state: "ready", message: "Connected" },
        hikari: { state: "model_required", download_state: "downloading", message: "Downloading" },
      },
    },
  }));
  const composer = all.find(node => node.type === "ChatComposer");
  assert.equal(composer.props.status.type, "ChatStatusLine");
  assert.match(composer.props.status.props.status.text, /Kadan can chat as soon as its download finishes/);
  assert.equal(composer.props.status.props.onFix, onOpenSettings);
});
