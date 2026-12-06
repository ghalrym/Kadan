# Routines and automatic check-ins

Routines let your agent handle reminders, timers, and repeating jobs on a schedule—even when the Kadan window is closed. With the **Automatic check-in**, your agent also checks quietly once a minute to see if anything needs its attention.

**Kadan** runs the schedule, **Tsuchi** stores routines, past runs, and check-ins, and **Hikari** supplies the local AI model.

## What routines can schedule

Each routine pairs plain-language instructions with one **When** choice:

- **Every day**, **Every weekday**, **Every week** (on chosen days), or **Every month** (on a chosen day of the month), at a chosen time. Days 29–31 automatically run on the last day of shorter months.
- **Every few hours:** Repeats after a chosen number of hours or minutes.
- **Once, on a date:** Runs once at a chosen local date and time. If you ask your agent in chat for a reminder on a day without specifying a time (for example, *"On Tuesday remind me to move the turkey"*), it defaults to **9:00 AM** local time and confirms that time clearly.
- **Once, after a wait:** Runs once after a chosen number of minutes or hours, up to one year.

Only the fields needed for your choice appear beside it. New routines default to every day at 9:00 AM, so setting one up takes just your instructions and one timing choice.

Expand **More options** for extra settings:

- **Name:** Leave blank and Kadan names the routine automatically from your instructions.
- **Vary the time a little** *(repeating routines)*: Runs at a slightly different minute around your chosen time (such as *"around 9pm"*), varying by up to 10 minutes by default—or anywhere from 1 to 180 minutes.
- **Wait until I'm not chatting:** While you're chatting, generating an image, or running another routine or task, a one-time routine waits and a repeating routine skips that run.

Routines have **no paused state**—a routine is either active or deleted. **Delete** asks first ("It won't run again. This can't be undone."), removes the schedule, and keeps its history in **Past runs**. You can recreate it anytime.

## Making routines

You can create routines in two ways:

- **In chat:** Ask your agent directly for a timer, reminder, or repeating job, or ask it to list, edit, or delete existing ones. If you ask for ongoing upkeep (like *"make sure my machine stays up to date"*), the agent sets up a sensible repeating routine rather than claiming to watch continuously. If you ask for open-ended ongoing work (like *"constantly be doing some work"*) without specifying how often, it suggests a repeating check-in routine that waits until you're not chatting and asks how often you want it to check before creating it.
- **From New routine:** Switch the sidebar to **Routines** and choose **New routine** (the **+** button beside **Search routines**), or choose **New task** and switch to **Schedule it** (the routine screen itself has no switch back, so use the sidebar to return to Tasks). On the **New routine** screen (titled **Create your first routine** when you have none yet), enter your **Instructions**, choose **When**, and select **Save routine**. Until you add instructions, **Save routine** stays unavailable and says "Add instructions to save".

## Sidebar, editing, and run records

Choose **Routines** in the sidebar, or switch the **Tasks | Routines** toggle when the list is showing. Use **Search routines** right below it to filter both routines and past runs; searching expands any section with matches.

The sidebar organizes routines into four sections:

- **Running:** Collapsible; appears only while one or more routine or check-in runs are queued or active.
- **Today or tomorrow:** Scheduled routines whose next run falls today or tomorrow in local time.
- **After tomorrow:** Scheduled routines whose next run is further out.
- **Past runs:** Always visible with its count (collapsed by default) and pinned to the bottom of the list, holding finished, failed, and stopped runs from routines and automatic check-ins. Load older history with **Show more runs**.

Routines with varied times display as "Today around 9:00 AM".

### Viewing and editing a routine

Select any routine to see its schedule, next and last run, instructions, and past runs. Choose **Run now** to run it once right away and watch that run; its schedule stays as it was (a one-time routine is used up by running it now). If the routine is already running, Kadan says so instead of starting a second run. Choose **Edit** to update its name, instructions, schedule, or options, or **Delete** to remove it.

If the routine changed elsewhere while you were editing, Kadan loads the latest saved version into the editor and displays "This routine changed while you were editing. Check the latest version and save again." If a routine can no longer be found, the page offers **Back to routines**.

### Opening a run

Select any run in **Running**, **Past runs**, or a routine's history to open its read-only record:

- Shows its status (**Waiting to start**, **Running**, **Done**, **Failed**, or **Stopped**), start and finish times, the instructions (or why the agent checked in), agent notes under **What happened**, and any **Updates**.
- Individual actions sit behind a **Show 3 steps** toggle as plain lines, with full output under **Details**.
- If the run posted to your main chat, **View in chat** jumps straight there. If its routine still exists, **Open routine** opens it; otherwise the run displays **Routine deleted**.
- Active runs update live and offer **Stop**.
- If a run can't be opened, Kadan shows "Can't open this routine run" with **Try again** and **Back to routines**.

## Quiet background runs and hand-offs

Kadan keeps a separate record for each routine run outside your main chat:

- **Quiet by default:** Routine notes and intermediate work stay inside the run record instead of cluttering your chat. Your agent only messages your main chat when it has a reminder, answer, update, or heads-up for you.
- **Tasks, T3 Code, and image hand-offs:** When a routine launches a [task](work.md), a [T3 Code](plugins.md) task, or an image, it runs automatically without pausing in **Needs input** for change approval. If a coding tool asks a clarifying question, your agent answers using your personality, memories, and recent chat.
- **Genuine blockers:** If a handed-off task hits something your agent shouldn't decide alone—such as a missing password, a required sign-in, or an irreversible personal choice—it stops cleanly and messages you in the main chat explaining what it needs.

## Missed schedules, priority, stopping, and failures

- **Missed schedules after sleep or downtime:**
  - *One-time routines* always catch up once as soon as Kadan runs again. If a run is two or more minutes late, the agent knows how late it is and can acknowledge the delay naturally.
  - *Repeating routines* never pile up missed runs. If Kadan wakes within a short window (up to two hours, or half the interval for shorter schedules), the routine runs once and knows it is late; otherwise it skips ahead to the next scheduled time.
- **No overlapping runs:** If a repeating routine is still running when its next run comes due, Kadan skips that occurrence and waits for the next one.
- **Chat comes first:** Background routine work yields to your live chat so replies stay responsive.
- **Sleep coexistence:** Scheduled routines still run on time while your agent is asleep, pausing overnight dreaming briefly until the routine finishes. Automatic check-ins pause while your agent is asleep. See [Sleep, Dreaming, and Web Reading](dreaming.md).
- **Stopping a run:** Open an active run under **Running** and choose **Stop** to cancel remaining work without undoing actions already completed (such as messages already sent or changes already made).
- **Failures:** If a routine or check-in fails, Kadan marks it **Failed** in **Past runs**, puts a red dot on the **Routines** tab until you inspect it, and posts a brief plain-language heads-up in your main chat. Opening the run shows "This run didn't finish." with the reason under **Details** and clears the dot; you can also ask your agent in chat what happened.

## Automatic check-in

Once a minute, your agent quietly checks whether anything needs its attention. Hikari runs this check using the local AI model on the computer running Kadan—no setup, switch, or external account required.

- **Pet feedback:** While your agent is idle and checking in, its [pet](pets.md) shows a subtle thinking animation. Active chat, typing, or drafting always takes priority.
- **Silent when nothing is needed:** If nothing needs attention, the check-in stays completely quiet: no chat message is posted and nothing is added to **Past runs**.
- **Conservative and respectful:** The check-in only wakes your agent for a clear, timely reason you've allowed (such as a pending follow-up, work you asked it to handle independently, or a fitting check-in) not already covered by an upcoming routine or recent run. It waits **15 minutes** after each wake-up finishes, honors late-night quiet hours (**11:00 PM to 7:00 AM** local time unless you chatted recently), and pauses whenever local AI isn't ready, you're actively chatting, an image is generating, or a local task is working without waiting for you.
- **Recorded wake-ups:** Whenever a check-in wakes your agent, it works quietly in the background like a routine, leaves a read-only record in **Past runs**, and only messages your main chat if it has something timely and worthwhile to share.

## Validation status

Automated unit tests cover durable storage, schedule and time zone math (including daylight saving time and varied times), the routine scheduler and isolated background runner, hand-off routing and stopping, the one-minute check-in loop with its quiet and cooldown rules, public Kadan API routes and error cleanup, and the sidebar, routine form, routine/run pages, and pet animation with mocked boundaries. Live end-to-end runs with local inference, tasks, and real clocks are verified manually by the project owner.

See [Routines architecture](../../architecture/kadan/routines.md) for service boundaries, storage contracts, and runner design.
