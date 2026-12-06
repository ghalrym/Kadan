# Pets

Every agent in Kadan starts with a built-in animated pet featuring core animations, sleep and activity animations, emotional reactions, and cursor-following look directions. You can also draw new pets or import existing ones.

## Browsing and selecting pets

Manage your agent's pet directly under **Pet** in [Settings › Your agent](../settings/your-agent.md) (right after **Personality**), or open the pet window by clicking **Change pet** on the [agent card](navigation.md#agent-card) in chat:

- **Preview:** Automatically cycles through every animation and labels what the pet is doing. Choose **See all animations** to inspect them grouped under **Everyday**, **Sleep and activity**, **Feelings**, and (when supported) **Look around**; choose **Play all** to return to the automatic preview.
- **Explicit selection:** Drawing or importing a pet creates a candidate without changing your active pet. Choose **Use pet** to apply it across the agent's identity, home, and chat, or **Use default pet** to switch back to Kadan's default pet.
- **Load failures:** If the selected pet can't be loaded, Kadan reports the problem with **Try again** and displays the default pet until it becomes available.

## How pets behave in chat

In chat, your agent's pet reacts to the tone of its replies, shows when the agent is reading, writing, working, or waiting for approval, and briefly animates during an [automatic check-in](routines.md#automatic-check-in). Sleep and active work take priority over conversational moods. When a reaction finishes, the pet settles back to idle and follows your cursor again. Double-clicking an idle pet triggers a brief playful reaction without leaving the agent card open.

## Drawing a new pet

Under **New pet**, describe the pet you want and choose **Draw pet**:

- While drawing, Kadan displays "Drawing your pet…" with a progress bar and one status: **Waiting to start**, **Drawing…**, **Stopping…**, **Stopped**, **Paused**, **Drawing failed**, or **Ready**.
- **Hikari** generates the artwork in 30 steps: first one still image of the character, then 29 animation and look-direction strips guided by built-in pose templates. **Tsuchi** saves progress and results as they finish.
- Drawing may wait for models or available hardware, and continues even if you close the window. Only one pet can be drawn or redrawn for an agent at a time.
- **Stop drawing** may show **Stopping…** briefly while inference cleans up. Any failed, stopped, or interrupted drawing can be resumed with **Continue drawing**, reusing completed steps. A failed job never changes your current pet. If a submission outcome is uncertain, reopen the candidate list to check saved progress before starting another job.

## Upgrading or fixing a pet

- **Preserving earlier pets:** Pets created with earlier per-frame methods keep their original method and saved artwork when continued or fixed. Always preview a candidate before selecting it.
- **Add feelings:** Uses the original artwork from an eligible older pet drawn in Kadan to build a new candidate with emotional animations while keeping its original animations and look directions intact. Your current pet stays active until you choose **Use pet**.
- **Fix something:** For drawn candidates, pick the **Part to redraw**, describe what needs fixing, and choose **Redraw** to create an edited candidate while keeping other saved animations (or frames) and the earlier candidate intact. Imported pets cannot be redrawn this way. Successful generation does not guarantee consistent appearance or motion—judge the preview before selecting it.

## Importing a pet file

Under **Use a pet you saved**, import a pet made for ChatGPT or Codex: a supported spritesheet, a folder containing its pet description and sheet, or a ZIP of that folder (using **Choose file**, **Choose folder**, or drag-and-drop).

- Imports require no inference and appear as candidates for explicit selection.
- Older sheets fall back to their existing animations when newer reactions are missing. A small **Zzz** appears while sleeping or dreaming, and cursor following requires look directions on the sheet.
- An invalid file shows "That doesn't look like a pet file." with the reason under **Details**.

Trashing the artwork used by the active pet clears the selection; restoring that artwork from Trash does not automatically reselect the pet.
