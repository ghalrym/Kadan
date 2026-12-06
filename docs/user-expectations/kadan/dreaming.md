# Sleep, Dreaming, and Web Reading

Sleep & Dreaming gives your agent an optional overnight schedule to wind down, tidy memories, review the day's chats and coding tasks, and optionally look up public topics on the web—while you rest. When you open Kadan in the morning, your agent greets you with a plain-language **Dream journal** summarizing the night.

**Kadan** manages the sleep schedule, overnight dreaming, and web search, **Tsuchi** stores your sleep settings, Dream Journal history, and overnight notes, and **Hikari** runs the local AI model.

## Turning Sleep & Dreaming on

Sleep & Dreaming is **off by default**. To turn it on:

1. Open **Settings › Your agent** (see [Your agent](../settings/your-agent.md)).
2. Under **Sleep & Dreaming**, switch on **Let your agent sleep and dream**.
3. Pick a **Bedtime** and **Wake time** in your computer's local time. Bedtime and wake time must be different.
4. Optionally switch **Overnight web reading** on or off.
5. Optionally switch on **Deep Dreaming — adapt overnight to how you chat and work** (and, if desired, **Only run while computer is idle and plugged in**).
6. Select **Save schedule** (it appears once sleep is turned on or you have changes to save).

If you edit the schedule from two windows at once, Kadan prevents silent overwrites and asks you to reload before saving again.

You can also adjust sleep in conversation—ask your agent to stay up a little later tonight (deferring bedtime for one night only) or to change its usual bedtime or wake time.

## Wind-down, sleep, and waking up

- **Drowsy wind-down:** Starting 30 minutes before bedtime, your agent begins winding down. When idle, its [pet](pets.md) looks sleepy. If you are in the middle of a conversation, your agent does not cut you off—it finishes replying naturally and mentions bedtime gently.
- **Overnight chat queue:** Once your agent is asleep, you can still type and send messages in your main chat at any time. Your messages are saved right away and held until wake-up. Above the message box, Kadan displays a warm banner (*"{Name} is sleeping until 7:00 AM — messages will be read when they wake up. Scheduled routines still run."*) with a **Wake up early** button.
- **Pet states overnight:** While asleep, your agent's pet shows sleeping, dreaming, writing (while tidying memories), or reading (while reading public topics on the web).
- **Waking up:** At wake time, your agent stretches awake and catches up on any messages you left overnight. If you framed a message for the morning (such as *"When you wake up…"*), it replies naturally without apologizing for being asleep.
- **Wake up early:** Select **Wake up early** from the chat banner (or from **Settings › Your agent › Sleep & Dreaming**) at any time to wake your agent immediately. Overnight dreaming pauses cleanly, your agent's pet briefly looks startled, and any queued chat messages are answered right away.

## Coexistence with routines, check-ins, and downtime

- **Scheduled routines still run:** Reminders, timers, and scheduled [routines](routines.md) always take priority and run on time even while your agent is asleep. Overnight dreaming pauses briefly while a routine runs and resumes afterward.
- **Automatic check-ins pause while asleep:** Your agent's once-a-minute automatic check-in stays quiet during sleep hours so it does not wake you or interrupt rest.
- **No daytime catch-up when offline:** If your computer is turned off or asleep overnight, Kadan skips that night's dreaming and notes it in the Dream Journal. Dreaming never runs during the day to make up for a missed night.
- **Hard wake-time cutoff:** Overnight dreaming always stops cleanly when wake time arrives so your agent is ready for morning chat.

## Dream journal

Open **Dream journal** from **Settings › Your agent** (either from the **Sleep & Dreaming** card or under your agent's saved items) or from the agent card in chat.

The Dream Journal is a calm, read-only history of recent nights. Each entry shows:

- The night's date, sleep window, and outcome (**Finished**, **Dreaming**, **Paused**, **Woke up early**, **Skipped**, or **Couldn't finish**).
- A plain-language morning summary covering chat reflections, coding habit takeaways from Work tasks, memories tidied, and any public topics read overnight.
- Notices when a night was skipped (for example, because the computer was offline) or when overnight web reading could not run.
- Quiet status notes when Deep Dreaming made overnight progress, completed a verified refresh, or safely kept the previous version.
- A **Show older nights** button to browse earlier entries.

## Deep Dreaming (optional overnight learning)

By default, Sleep & Dreaming runs as **Light Dreaming**—tidying memories, reflecting on the day, and reading public topics on the web. When you turn on **Deep Dreaming** in **Settings › Your agent › Sleep & Dreaming**, your agent also uses your graphics card overnight to gradually adapt to how you chat and work across three separate areas:

- **Thinking & learning:** Clearer, more focused reasoning built strictly from public reading and general practice—never tied to personal memories or private chats.
- **Chat habits & learned topics:** Your preferred tone, style, and everyday topics in chat.
- **Coding habits & technical topics:** Your coding style and technical habits in local Inkling Work tasks.

### Guarantees and safety

- **Hardware guidance:** On computers with tighter graphics memory, Settings displays a plain-language note recommending **Light Dreaming**. Turning Deep Dreaming off—or running on a computer where it is unavailable—never affects Light Dreaming, saved memories, or morning summaries.
- **Power guard:** Switching on **Only run while computer is idle and plugged in** skips deeper overnight learning while your computer is on battery or in active use.
- **Warmup before first learning:** Each area waits until enough everyday chats or tasks have accumulated before running its first learning pass, showing a gentle *"Still getting to know you"* note in Settings until ready.
- **Gradual multi-night progress:** Deeper updates train into a separate background slot across nights and pause immediately if a scheduled routine runs, you wake your agent early, or wake time arrives. A half-finished update is never used during the day.
- **Automatic self-check before going live:** Before any finished overnight update goes live, your agent tests it against the current trusted version. If quality regresses, the update is discarded silently and yesterday's trusted version stays active.
- **Tucked-away Recovery controls:** Everyday users never see extra clutter, but if something feels off after an overnight update, expand **Recovery** inside **Settings › Your agent › Sleep & Dreaming** to **Undo last update** or **Reset learned habits** independently for **Thinking & learning**, **Chat habits & learned topics**, **Coding habits & technical topics**, or **Reset all**. Every recovery action asks for confirmation and always keeps your saved memories and conversations.

## Web search and overnight web reading

Your agent can search and read public web pages using DuckDuckGo—with no account, key, or setup required—during normal daytime chat, scheduled routines, and (when enabled) overnight web reading. Web search is not used in Group Chat.

While reading web pages, your agent's pet shows a reading animation.

### Privacy and safety guarantees

- **Private information stays off the web:** Before any web search or page fetch leaves your computer, Kadan checks the query and blocks personal details, names, passwords, tokens, local file paths, and private notes. If the privacy check is unavailable, Kadan refuses the search rather than guessing.
- **Public pages only:** Web reading only opens public websites and blocks addresses on your computer or local network, even across redirects.
- **Standard local model required:** Public web browsing and overnight web reading always run on the standard local AI model with personal learned habits bypassed, never on the unrestricted variant. If your agent is currently using the unrestricted model and the standard model is also installed, Hikari switches automatically for the web step and switches back afterward. If only the unrestricted model is installed, web search refuses with a plain-language explanation instead of running on the unrestricted model.

## Forgetting and deleting data

Sleep & Dreaming respects your privacy controls:

- **Forgetting memories, chats, or coding tasks:** When you ask your agent to [forget a memory](forgetting-memories.md), remove or clear a conversation, edit your agent's personality, or delete a Work task, folder, or computer, Tsuchi automatically purges any personal overnight practice notes tied to that source and flags the affected personal learning area (**Chat habits & learned topics** or **Coding habits & technical topics**) for a clean overnight rebuild. **Thinking & learning** contains no personal data and stays untouched.
- **Turning Deep Dreaming off or resetting habits:** Turning Deep Dreaming off or using **Recovery** resets learned habits back to the clean baseline without deleting any saved memories or conversations.
- **Deleting an agent:** Deleting your agent from **Settings › Your agent** permanently removes its sleep schedule, Dream Journal entries, overnight practice notes, and saved learning snapshots along with everything else it saved.

## Validation status

Automated unit tests cover durable sleep/journal/dataset/snapshot storage and Forget cascades, local-time and daylight-saving schedule math, DuckDuckGo search/fetch parsing, private-address and privacy-gate checks, sleep lifecycle and overnight chat queuing, the six-stage Light & Deep Dreaming runner (warmup gating, piecemeal multi-night staging, routine/wake preemption, and the automatic self-check gate), native overnight learning and serving checks, owner-authenticated API routes, and the Settings form (including hardware suitability guidance and Recovery rollback/reset), sleeping chat banner, early wake trigger, Dream Journal, and pet animations with mocked boundaries. Live end-to-end overnight cycles with local inference and real clocks are verified manually by the project owner.

See [Sleep & Dreaming architecture](../../architecture/kadan/dreaming.md) for service boundaries, storage contracts, web guardrails, and runner design.
