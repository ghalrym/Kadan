# Decisions

Hikari's decisions capability evaluates supplied text against questions in a single forward pass without autoregressive reasoning. Kadan uses it internally (automatic check-ins, memory gating, and pet moods), and other apps can call it through Hikari's API; Kadan has no page for trying it. Hikari keeps no record of inputs or answers.

- When **Chat & thinking** runs on **Local AI** and a local language model (**Inkling 2 Mini** or **Qwen 4 35B**) is downloaded, Decisions share that resident language model without requiring a separate download and preserve any active chat conversation's cached state rather than evicting it.
- When **Chat & thinking** runs on an attached **Subscription** (or on a computer without a local GPU language model), Decisions run locally on CPU via the dedicated **Quick decisions** model (**Qwen 3.5 2B**, ~1.3 GB) downloaded from **Settings › AI models**.

Evaluating a question does not start a model download. A connected worker alone does not confirm that the checkpoint is available or that evaluation will succeed. Earlier d1 or Laya downloads may remain on disk, but neither model is offered or executed.

**Choice** selects one supplied option. **Score** evaluates an ordered rubric of two to ten levels and can return a value between levels. Rubrics outside that range are rejected. **Noul** estimates how likely a criterion is to be true. These are model judgments, not verified facts or measured real-world frequencies.

Questions and options must be complete and unambiguous. Invalid inputs produce an error. Text inputs that exceed the active language model's context limit or 65,536 encoded tokens across the request fail without truncation; existing text-size limits also apply. Requests wait for the language worker if it is busy or needs memory and fail cleanly if memory requirements cannot be met.

Each answer belongs to the request that produced it; retrying sends a new request. A client that cancels or disconnects stops waiting and ignores late results; cleanup may take a moment. Time spent in the queue counts toward how long a request takes.

See [Decision architecture](../../architecture/hikari/worker-decision.md) for prompt formatting, logit-softmax evaluation, KV-cache preservation and validation limits.
