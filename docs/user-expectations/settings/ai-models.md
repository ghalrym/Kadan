# AI models

**Settings › AI models** shows which abilities are ready to use and which ones still need a download. Kadan runs one built-in AI model for each ability (and lets you choose between **Inkling 2 Mini** and **Qwen 4 35B** for **Chat & thinking** under **More options**, one active at a time).

When more than one computer is running a Kadan agent, a computer switcher at the top lets you choose which computer's AI models to inspect and download. Each computer stores and runs its own downloaded AI models—models are not shared across computers. If a chosen computer is offline, **AI models** explains that the computer must come back online before you can inspect or download models on it. See [Network Kadan agents](../kadan/network-agents.md).

## Readiness

A summary line at the top shows **Everything is ready**, **Downloading…**, or **More downloads needed**, along with how many abilities are ready and the total disk space all AI models require. Kadan checks status every few seconds while downloads are running, and less often when idle. If Kadan can't be reached, the page shows the problem with **Try again** instead of outdated readiness info.

Below the summary, each ability is listed by what it does (**Chat & thinking**, **Images**, **Dictation**, and **Reading aloud**), with a one-line description and the model's name and download size underneath. Each row shows one status:

- **Ready**
- **Waiting to download** (with a **Download** button)
- A download percentage and progress bar
- **Can't check**

If a download stops before finishing, the row shows "The download didn't finish." with **Try again**, and puts the reason under **Details**.

**Can't check** means the part of Kadan that manages AI models isn't running. The row says "Restart Kadan to see if this ability is ready." and offers **Open Advanced**, where you can restart Kadan.

## Downloading

- **Download everything** downloads all missing AI models at once and shows overall progress while running.
- Before any download begins, a confirmation dialog lists how many AI models will download, how much disk space they need, and each license notice. **Accept and download** unlocks once you check "I've read and accept each license shown."
- Downloads continue in the background if you close Settings or use other parts of Kadan. Progress percentages are estimates until a download finishes.
- Finishing a download saves the AI model to disk. Kadan still loads the model on demand, and each request requires enough free memory.
- If starting a download fails or times out, the page says "Some downloads may have started." and offers **Try again**, which rechecks current status before retrying.

## More options

Collapsed by default, **More options** lets you adjust the **Chat & thinking** model:

- **Chat AI model:** Choose **Inkling 2 Mini** (default — fast everyday model with overnight learning and custom filter options) or **Qwen 4 35B** (larger reasoning and vision model for deeper answers). Only one chat AI model is active at a time.
- When **Inkling 2 Mini** is selected:
  - **Chat AI model size:** **Smaller** replies faster and uses less memory and disk space; **Higher quality** gives better replies and uses more memory and disk space.
  - **Content filter:** **Standard** may decline some requests; **Unfiltered** replies more freely, and you are responsible for how it is used.
- When **Qwen 4 35B** is selected:
  - **Size & quality:** **Compact** fits 8 GB graphics cards and uses the least memory; **Standard** balances speed and quality for most computers; **Higher quality** gives the best detail and uses more memory and disk space.
  - **Built-in knowledge:** **Balanced** uses a smaller built-in facts table (separate from Kadan Memories) that takes less disk space and system RAM; **Higher accuracy** improves built-in facts accuracy and uses more disk space and system RAM.
  - Inkling-only features (**Content filter** here and overnight **Deep Dreaming** adaptation controls under **Your agent**) are hidden while **Qwen 4 35B** is active. **Light Dreaming** schedules and the **Dream journal** remain available.

Changing options may require downloading missing files. Shared files already on your computer are reused automatically, so the ability row and download dialog show only the remaining size to download. Earlier downloads stay on disk. See [Model settings and downloads](../hikari/model-settings.md) for storage and verification details.
