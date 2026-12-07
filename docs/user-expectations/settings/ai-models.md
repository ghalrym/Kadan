# AI models

**Settings › AI models** shows which abilities are ready to use and which ones still need a download. Kadan runs one built-in AI model for each local ability (letting you choose between **Inkling 2 Mini** and **Qwen 4 35B** for **Chat & thinking** under **More options**, one active at a time), and also lets you switch **Chat & thinking** to a connected subscription (**Claude**, **Codex**, **Antigravity**, or **Grok**) so computers without a graphics card can run a full Kadan agent.

## Chat & thinking source (Local AI vs. Subscription)

Under **Chat & thinking source**, you can choose between:

- **Local AI** (default): runs privately on your computer using the selected local chat model (**Inkling 2 Mini** or **Qwen 4 35B**).
- **Subscription**: routes chat replies, tool calls, routines, and summaries through a coding tool you have installed and signed in to under **Settings › Coding tools** (**Claude**, **Codex**, **Antigravity**, or **Grok**).
  - Select your subscription provider, AI model, and thinking level directly in **AI models**.
  - If the selected provider is not signed in or not installed on this computer, the page explains what is missing and offers **Open Coding tools**.
  - Chat works as soon as your subscription provider is signed in—you do not have to wait for local downloads to finish.
  - Because external subscriptions are not used for high-frequency background scoring, Subscription mode offers a lightweight CPU-only **Quick decisions** download (**Qwen 3.5 2B**, ~1.3 GB) to run automatic check-ins, memory checks, and pet moods locally with no graphics card required.
  - Picture attachments in chat work across all supported subscription providers (**Claude**, **Codex**, **Antigravity**, and **Grok**); if a provider version advertises no image support, Kadan reports a clear error.

When more than one computer is running a Kadan agent, a computer switcher at the top lets you choose which computer's AI models to inspect and download. Each computer stores and runs its own downloaded AI models—models are not shared across computers. If a chosen computer is offline, **AI models** explains that the computer must come back online before you can inspect or download models on it. See [Network Kadan agents](../kadan/network-agents.md).

## Readiness

A summary line at the top shows **Everything is ready**, **Downloading…**, **Getting chat ready** (while the **Chat & thinking** model downloads), or **More downloads needed**, along with how many abilities are ready and the total disk space all AI models require. Kadan checks status every few seconds while downloads are running, and less often when idle. If Kadan can't be reached, the page shows the problem with **Try again** instead of outdated readiness info.

Until **Chat & thinking** is ready, the summary reads **Getting chat ready** while it downloads, says the agent can chat as soon as it finishes, and lists the other abilities under **Optional abilities**, with **Download all optional** there in place of **Download everything**.

Below the summary, each ability is listed by what it does (**Chat & thinking**, **Images**, **Dictation**, and **Reading aloud**), with a one-line description and its download size underneath (the model's name shows when you point at the size, and under **More options**). Each row shows one status:

- **Ready**
- **Waiting to download** (with a **Download** button)
- A download percentage and progress bar
- **Can't check**

If a download stops before finishing, the row shows **Didn't finish** with **Try again** in its own action slot, and puts the reason under **Details** beneath it. While a download runs, the row shows its progress bar and percentage.

**Can't check** means the part of Kadan that manages AI models isn't running. The row says "Restart Kadan to see if this ability is ready." and offers **Open Advanced**, where you can restart Kadan.

## Downloading

- **Download everything** starts downloading all missing AI models right away, and the summary line shows overall progress while downloads run; each missing ability's **Download** button starts that model directly without an extra confirmation popup.
- Downloads continue in the background if you close Settings or use other parts of Kadan. Progress percentages are estimates until a download finishes.
- Finishing a download saves the AI model to disk. Kadan still loads the model on demand, and each request requires enough free memory.
- If starting a download fails or times out, the page says "Some downloads may have started." and offers **Try again**, which rechecks current status before retrying.

## More options

Collapsed by default, **More options** lets you adjust the **Chat & thinking** model:

- **Chat AI model:** Choose **Inkling 2 Mini** (default — fast everyday model for chat, vision, and local Work tasks) or **Qwen 4 35B** (larger reasoning and vision model for deeper answers). Only one chat AI model is active at a time.
- When **Inkling 2 Mini** is selected:
  - **Chat AI model size:** **Smaller** replies faster and uses less memory and disk space; **Higher quality** gives better replies and uses more memory and disk space.
- When **Qwen 4 35B** is selected:
  - **Size & quality:** **Compact** fits 8 GB graphics cards and uses the least memory; **Standard** balances speed and quality for most computers; **Higher quality** gives the best detail and uses more memory and disk space.
  - **Built-in knowledge:** **Balanced** uses a smaller built-in facts table (separate from Kadan Memories) that takes less disk space and system RAM; **Higher accuracy** improves built-in facts accuracy and uses more disk space and system RAM.

Changing options may require downloading missing files. Shared files already on your computer are reused automatically, so the ability row shows only the remaining size to download. Earlier downloads stay on disk. See [Model settings and downloads](../hikari/model-settings.md) for storage and verification details.
