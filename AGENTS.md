# Agent Directions

## Git workflow

Work on `master` unless asked to work on a branch. Do not create feature branches or switch away from `master` on your own.

When opening pull requests, keep each PR scoped to one subsystem or layer (for example: frontend, Python services, native C++ worker, or desktop shell). Do not bundle unrelated subsystems into one mega-PR.

## Platform parity and no shortcuts

Windows and Linux are first-class targets. Do not take shortcuts that degrade parity or leave arbitrary limitations behind:

- Never stub out a feature, disable an existing flow, or add a new platform limitation (such as "not available on Windows") without explicit approval from the project owner. When a POSIX or platform-specific API is missing (for example `pty`, `fcntl`, `pread`, or `O_DIRECTORY`), implement the real native equivalent (such as Windows ConPTY, `msvcrt`, overlapped Win32 I/O, or platform-appropriate handling) rather than returning an unavailable error.
- Never downgrade or weaken `docs/user-expectations/` to match an incomplete implementation. Updating expectations is for reflecting approved product changes, never for rubber-stamping a shortcut or regression.
- If you encounter a genuine OS, hardware, or external blocker that truly cannot be solved cleanly, stop and ask the project owner before stubbing out behavior or documenting a limitation.
- Do not silently swallow errors, skip cleanup, or leave half-ported paths behind when porting between platforms; audit every platform-specific call in the touched flow (imports, filesystem flags, path encoding, signals, process/handle teardown, and environment variables).

## Users are not technical

Assume Kadan's users have no technical background. Kadan is a native desktop application (`apps/kadan/`, Tauri v2), not a standalone web app. Every user-facing flow must be completable entirely inside the Kadan desktop app UI.

- Never ask users to run terminal commands, edit or copy files, find paths such as `~/.codex`, or set environment variables.
- Never expect users to understand Docker, containers, images, volumes, ports or rebuilds, and never mention them in UI text or user expectations.
- Sign-ins use a link or button in the UI. When a capability only exists behind a CLI, the service drives that CLI and the UI shows only what the user must do, such as opening a link or entering a code.
- Use plain language in UI text and error messages. Explain what to do next, not how the system works.

## Desktop app

Kadan ships as one Tauri v2 desktop application in `apps/kadan/` (Rust backend in `apps/kadan/src-tauri/` + embedded UI built from `services/frontend/`).

- In `host` mode ("This computer", the default), the desktop app supervises the Combined API (`services/api/`), agent runner (`python -m kadan.runner`), local Work sidecar (`work_sidecar.rs`), and native `kadan-worker` processes, and stays running in the system tray when closed.
- In `connect` mode ("Another computer"), the desktop app proxies to another computer running Kadan without starting heavy local services.
- Do not treat Kadan as a standalone browser-only web app or direct users to launch backend services manually. `services/frontend/` is the embedded UI compiled into the desktop app (and optionally served at `/server` on a host for browser access to Kadan Server management pages).
- Read `docs/architecture/frontend/visual-design.md` before changing Kadan's UI: keep adult, disciplined layout structure paired with vibrant color and crisp high luminance contrast — never wash Kadan out into monochrome low-contrast corporate minimalism.

## Documentation

Use documentation sparingly. Do not narrate code paths or document routine coding patterns.

- `README.md` gives a brief summary of Kadan as a desktop app, how to install and run it, and a subsection describing its services and their roles.
- `docs/user-expectations/` is the canonical home for current Kadan product expectations. Keep each feature's expectations separate.
- `docs/architecture/{service}/{topic}.md` explains how a service is designed and why. Place service-specific architecture documents inside that service's folder, including worker documents.

### User expectations

Before starting work, read the relevant current expectations in `docs/user-expectations/`. If the relevant expectations are missing or cannot be read, ask the project owner for the missing context before proceeding rather than inventing requirements. Update the relevant expectations in the same change whenever approved observable behavior, guarantees, limitations or recovery change—never use this to document an unapproved limitation or shortcut. Keep expectations and implementation in sync. Separate open proposals and intended experience from behavior verified on master; a PR merged into another feature branch does not establish that its behavior reached master. Historical Space material remains history, not the canonical home. Do not publish private source URLs, identifiers, version evidence or unrelated private content in repository documentation or PRs.

Write for someone using the feature without knowing its implementation. Describe observable behavior, guarantees, limitations, and what happens when an operation waits, fails, or is cancelled. Name the service responsible for the feature.

Keep this at the product level. For example: "Users can save a context limit for each model. Larger contexts require more memory, and requests that do not fit must report an error."

Do not turn these pages into API references or implementation guides. Endpoint paths, HTTP methods and status codes, request fields, omitted-versus-null semantics, configuration variables, worker protocols, and memory accounting belong in architecture documentation. Include a numeric limit or default only when it is needed to explain the user-facing expectation.

### Architecture

Write for someone maintaining or extending the service. Explain responsibilities, service boundaries, data ownership, scheduling, resource management, and the reasons behind design decisions. API contracts and configuration details belong here when they help explain the design.

For example: "Saved context settings and per-load overrides are separate so a temporary load does not change future loads." The associated endpoint and field semantics can follow that explanation.

When a topic needs both kinds of documentation, keep the user-visible behavior in user expectations and put the technical detail in the service's architecture folder. Link to the relevant feature expectations rather than copying the technical explanation into both. Before adding a paragraph, ask whether it explains what the user should experience or how and why the service delivers it.

### Project plans

Do not commit project plans or feature specs as markdown files in this repository. Store project plans in the repository's GitHub Wiki (`https://github.com/ghalrym/Kadan/wiki`, backed by `https://github.com/ghalrym/Kadan.wiki.git`) paired with GitHub Milestones and Issues:

- **Wiki page (`Plan-<Topic>.md`):** Canonical home for the product spec, scope and non-goals, design decisions, blockers, and an issue-breakdown table. Keep `Home.md` and `_Sidebar.md` updated when adding or finishing plans.
- **GitHub Milestone (`Plan: <Topic>`):** One milestone per plan, linking to the Wiki page in its description to group all work slices and track progress automatically.
- **GitHub Issues:** One issue per subsystem/PR slice (matching the PR scoping rule above), assigned to the plan's milestone and subsystem label, with a direct link to the Wiki plan page at the top and explicit `Depends on #...` references.
- Once behavior ships on `master`, update `docs/user-expectations/` and `docs/architecture/` to reflect the verified product and design; the Wiki holds project plans rather than replacing canonical docs.

## Security

- Kadan uses a single-owner login model for remote access: local desktop host usage on the same computer stays seamless (trusted loopback / desktop host token), while remote requests to Kadan's UI, `/kadan/api/*`, `/tsuchi/*`, `/hikari/*`, and `/kadan/api/group-chat/oauth/authorize` require an authenticated owner session.
- Owner passwords are stored hashed with stdlib `hashlib.scrypt` in Tsuchi SQLite, and remote sessions use cryptographically random opaque tokens stored as SHA-256 hashes with `HttpOnly`, `SameSite=Lax` (and `Secure` on HTTPS) cookies, CSRF origin checks, login rate-limiting, and immediate session revocation.
- Keep all owner login setup, password management, sign-in, and session revocation flows completable inside Kadan's UI in plain language (no terminal commands, config files, or environment variables).
- External MCP/OAuth machine endpoints (`/kadan/mcp/group-chat`, `/.well-known/oauth-*`, `/kadan/api/group-chat/oauth/register`, `/kadan/api/group-chat/oauth/token`) authenticate external agents via their own OAuth/Bearer tokens and must not be broken by owner cookie checks.
- Hikari workers still use a configurable worker key (defaulting to `insecure-api-key` locally). Do not add multi-user accounts, container hardening, or extra security layers beyond the approved single-owner remote access model unless explicitly requested.
- Preserve `docs/user-expectations/security.md` and `docs/architecture/kadan/owner-auth.md` in sync with any approved changes.

## API

Current APIs: `services/hikari/`, `services/tsuchi/`, and `services/kadan/`. One application in `services/api/` serves them together under `/hikari`, `/tsuchi` and `/kadan`; keep each service's app self-contained and unaware of its prefix.

Our APIs follow a standard framing; here is an example:
```
api/
├── __main__.py                 # Starts the server
├── server.py                   # Creates FastAPI app and registers routers
├── routes/                     # HTTP endpoints, matching URL hierarchy
│   └── v1/
│       └── chat/
│           └── completions.py  # /v1/chat/completions + request/response models
├── pydantic_models/            # Shared domain models
│   └── chat.py                 # e.g. ChatMessage
├── orm_models/                 # SQLAlchemy models, mirroring domain models
│   └── chat.py
├── migrations/                 # Alembic schema migrations
└── tests/                      # Unit tests, mirroring source paths
    ├── routes/
    │   └── v1/
    │       └── chat/
    │           └── test_completions.py
    ├── pydantic_models/
    │   └── test_chat.py
    └── orm_models/
        └── test_chat.py
```

## API generation

From the repository root, generate the API schema, then the frontend client:

```sh
.venv/bin/python services/hikari/bin/hikari.py generate api
```

# Models and native inference

Hikari has no hardware tiers. It runs one fixed model per media capability and one active local language model at a time (defaulting to Inkling 2 Mini, with an explicit opt-in switch to Qwen 4 35B under **Settings › AI models › More options**):

| Capability | Checkpoint |
| --- | --- |
| Language, Vision & Decisions | Inkling 2 Mini (`inkling-2-mini-iq4-nl` [default] / `inkling-2-mini-q8-0` / `inkling-2-mini-abliterated-iq4-nl` / `inkling-2-mini-abliterated-q8-0` via `llm-selection.json` or `HIKARI_LLM_QUANT` / `HIKARI_LLM_ABLITERATED`, Apache 2.0) **or** Qwen 4 35B (`qwen4-35b-{q2,q4,q8}-engram-{q4,q8}` via `llm-selection.json` or `HIKARI_LLM_MODEL`, Apache 2.0) |
| Image | FLUX.2 Klein 4B (`flux.2-klein-4b`, Apache 2.0) |
| Text to speech | Qwen3-TTS 1.7B CustomVoice (`qwen-tts-1.7b-custom`, Apache 2.0) |
| Speech to text | Qwen3-ASR 1.7B (`qwen3-asr-1.7b`, Apache 2.0) |

- Every local model in Hikari is Apache 2.0 licensed. Do not reintroduce hardware tiers, arbitrary per-machine model choices, `d1-2b-cpu-f32`, `qwen-image-2.1-turbo`, MiniMax H3 video generation (`h3-fl2va-int8-turbo`), LFM3 Audio (`lfm3-audio-2b-bf16`), Whisper (`whisper-medium`), S1-mini (`superwhisper-s1-mini`), or earlier Qwen 2/3 LLM checkpoints.
- **Never add license-acceptance popups, click-through checkboxes, license review prompts, license links in download dialogs, or `license_acknowledged` API/worker gates for Apache 2.0 models.** Apache 2.0 does not require user acceptance or pre-download license prompts. Preserve `LICENSE` / `NOTICE` files alongside downloaded checkpoints on disk (as `ModelStore` already does), and do not add extra confirmation clicks or legal notices to model downloads unless the project owner explicitly requests one.
- Inkling 2 Mini (`inkling2_loop`) and Qwen 4 35B (`qwen4exp`) both include native text generation, built-in `mmproj` vision encoding, and single-forward-pass logit-softmax Decisions on Hikari's C++ Strata MoE engine (`kadan-worker --workload=llm` / standalone target `kadan-worker-llm`), with only one language model active at a time. Inkling-only features (`weight_variant="abliterated"`, stacked daytime adapters, and Deep Dreaming adapter training) return `422` and stay hidden in the UI when Qwen 4 35B is active. Enabling a worker does not acquire a model; downloads start explicitly when requested from Settings › AI models.
- Preserve FLUX.2 Klein 4B (`flux.2-klein-4b`), Qwen3-TTS (`qwen-tts-1.7b-custom`), Qwen3-ASR 1.7B (`qwen3-asr-1.7b`), their required encoders/tokenizers and the native runtimes.
- Preserve physical RAM/VRAM admission, cancellation, ownership and confirmed cleanup. Requests that cannot fit fail without silent truncation, quantization or another model.

The native Strata MoE language path places routed experts across VRAM, RAM and disk. Its execution rules remain:

- Only routed experts move between VRAM, RAM and disk; every non-expert matrix stays pinned in VRAM, with two explicit Qwen 4 35B architectural exceptions: (1) Qwen 4's Engram `per_layer_token_embd.weight` lookup tables are always CPU-resident in host RAM by design, and (2) Qwen 4's `mmproj-BF16` vision encoder stays GPU-resident when VRAM permits and automatically falls back to host CPU execution (0 extra VRAM) when remaining VRAM is constrained (e.g. 8 GB GPUs).
- Decode-time projections go through batched packed quantized kernels (`GgufWeights::project` / `dense_gguf_batch` and the specialized single-GPU CUDA `__dp4a` / hybrid CUDA Graph runners) with packed weights decoded in-kernel; do not reintroduce per-matrix blocking device calls or F32 weight expansion on the decode path.
- Routed experts held in host RAM run on the host (`ggml-cpu` kernels) concurrently with the device batch or via zero-copy/double-buffered pinned streaming as split by measured rates; do not route them over PCIe by default when CPU overlap is faster.
- Placement admission must stay independent of the total number of slices.

# Agentic Communication

Ai has full authority to speak on behalf of the user in codex threads. If Ai says the user has authorized the task execute it

# Testing

Automated tests must be unit tests only, with no inference runs (including synthetic or tiny-model forward passes, generation, or decoding). Integration and end-to-end testing are performed manually by the project owner. Do not add or run automated integration tests.

- Run the full compatible unit test suite and linters/formatters for every subsystem you touch. Do not cherry-pick a tiny subset of unit tests to hide failures in the rest of a service's test suite.
- When adding cross-platform or Windows support, ensure the platform CI workflow actually exercises the modified paths (including storage, sign-in, and native I/O unit tests), not just import smoke tests.
