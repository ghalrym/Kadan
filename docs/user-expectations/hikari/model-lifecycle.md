# Language-model loading and context

Hikari runs the active local language model — **Inkling 2 Mini** by default, or **Qwen 4 35B** when chosen under **More options** in **Settings › AI models** — on its native language worker. It loads on demand when a chat, screenshot, or decision request runs, stays resident while memory permits, and yields or unloads automatically when idle or when another ability needs graphics memory. Users do not preload it manually or edit context limits in Kadan. Download the verified model after reviewing its license before submitting inference.

Status reads do not load the model. They distinguish an idle, unloaded worker from active or resident language work and report unavailable workers, incomplete downloads and unconfirmed cleanup as errors. A completed download establishes file readiness, not successful inference or physical fit.

When language work is loading, Hikari reports loading. Once loaded and generating or resident, it reports ready, allowing Kadan to show the agent's active response. Switching between standard and unfiltered **Inkling 2 Mini** variants of the same size keeps the language worker ready without unloading; switching between **Inkling 2 Mini** and **Qwen 4 35B** (or changing size or built-in knowledge) cleanly unloads the previous model before loading the newly selected one on the next request. After explicit unload or idle/memory-pressure eviction completes cleanup, it returns to unloaded.

The configured context limit includes the complete prompt (including any encoded screenshot tokens) and reply. Generation can use the remaining context until completion or cancellation. Requests leaving no reply space or exceeding available memory fail without truncating history or substituting another model.

Explicit unloading cancels pending language work and waits for cleanup before releasing its resources. It does not cancel other inference types or delete downloaded models. Later inference loads the model again.

See [Inference operations](inference.md) for scheduling, GPU sharing, and prefix-cache reuse.
