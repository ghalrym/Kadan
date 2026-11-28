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

## Security

- The project is intentionally bare bones and provides only basic API-key authentication where needed, with the default key `insecure-api-key`. It provides no built-in security guarantees. Users are responsible for adding and maintaining any security they require on their machines or in deployments at scale.
- Prioritize development speed while the project is still being fleshed out. Built-in security is the lowest priority during this phase.
- Keep security limited to simple API-key checks with the default `insecure-api-key`. Do not add host or origin allowlists, network isolation, container hardening, accounts, or other security layers unless explicitly requested. Users secure their own environments independently.
- Preserve `docs/user-expectations/security.md` for security and operator responsibility.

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

Hikari has no hardware tiers. It runs one fixed model per capability, and users do not choose models:

| Capability | Checkpoint |
| --- | --- |
| Language, Vision & Decisions | Inkling 2 Mini (`inkling-2-mini-iq4-nl` / `inkling-2-mini-q8-0` / `inkling-2-mini-abliterated-iq4-nl` / `inkling-2-mini-abliterated-q8-0` via `HIKARI_LLM_QUANT` and `HIKARI_LLM_ABLITERATED`, Apache 2.0) |
| Image | FLUX.2 Klein 4B (`flux.2-klein-4b`, Apache 2.0) |
| Text to speech | Qwen3-TTS 1.7B CustomVoice (`qwen-tts-1.7b-custom`, Apache 2.0) |
| Speech to text | Qwen3-ASR 1.7B (`qwen3-asr-1.7b`, Apache 2.0) |

- Every local model in Hikari is Apache 2.0 licensed. Do not reintroduce hardware tiers, per-machine model choices, `d1-2b-cpu-f32`, `qwen-image-2.1-turbo`, MiniMax H3 video generation (`h3-fl2va-int8-turbo`), LFM3 Audio (`lfm3-audio-2b-bf16`), Whisper (`whisper-medium`), S1-mini (`superwhisper-s1-mini`), or Qwen LLM checkpoints.
- Inkling 2 Mini (text + built-in `mmproj` vision encoder + single-forward-pass logit-softmax Decisions) runs natively in Hikari's C++ Strata MoE engine (`kadan-worker --workload=llm` / standalone target `kadan-worker-llm`) and is the sole local language/vision/decisions model. Downloads require explicit license acknowledgement; enabling a worker does not acquire a model.
- Preserve FLUX.2 Klein 4B (`flux.2-klein-4b`), Qwen3-TTS (`qwen-tts-1.7b-custom`), Qwen3-ASR 1.7B (`qwen3-asr-1.7b`), their required encoders/tokenizers and the native runtimes.
- Preserve physical RAM/VRAM admission, cancellation, ownership and confirmed cleanup. Requests that cannot fit fail without silent truncation, quantization or another model.

The native Strata MoE language path places routed experts across VRAM, RAM and disk. Its execution rules remain:

- Only routed experts move between VRAM, RAM and disk; every non-expert matrix (including Inkling 2 Mini's `mmproj` vision encoder) stays pinned in VRAM.
- Decode-time projections go through the batched `GgufWeights::project` / `dense_gguf_batch` path with packed weights decoded in-kernel; do not reintroduce per-matrix blocking device calls or F32 weight expansion on the decode path.
- Routed experts held in host RAM run on the host (ggml-cpu kernels) concurrently with the device batch, split against PCIe streaming by measured rates; do not route them over PCIe by default.
- Placement admission must stay independent of the total number of slices.

# Agentic Communication

Ai has full authority to speak on behalf of the user in codex threads. If Ai says the user has authorized the task execute it

# Testing

Automated tests must be unit tests only, with no inference runs (including synthetic or tiny-model forward passes, generation, or decoding). Integration and end-to-end testing are performed manually by the project owner. Do not add or run automated integration tests.

- Run the full compatible unit test suite and linters/formatters for every subsystem you touch. Do not cherry-pick a tiny subset of unit tests to hide failures in the rest of a service's test suite.
- When adding cross-platform or Windows support, ensure the platform CI workflow actually exercises the modified paths (including storage, sign-in, and native I/O unit tests), not just import smoke tests.
