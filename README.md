# Kadan

Kadan is a **native desktop application** (`apps/kadan/`, built with Tauri v2)
that runs directly on your computer with no Docker or external database
required. It is **not** a standalone web app to deploy or launch manually in a
browser — the desktop app renders Kadan's interface in its own native window and
starts, supervises, and updates all local services automatically.

Under **Where should Kadan run?** (**Settings → Computers & folders → Change**),
the desktop app runs in one of two modes:

- **This computer (default):** Kadan runs and supervises everything locally
  (API, agent runner, local Work sidecar, and native AI workers). Closing the
  window keeps it running in the system tray so your agent and other devices can
  still use it; choose **Quit Kadan** from the tray to stop it.
- **Another computer:** Kadan connects to another computer running Kadan (such
  as a home computer with a strong GPU) without running heavy services locally.

It ships with two supporting services in this repository: **Hikari** provides
native local inference (and optional subscription passthrough), and **Tsuchi**
stores agent memory, documents, files, and conversations. Kadan's settings live
on one **Settings** page in the desktop app (Your agent, Appearance, AI models,
Coding tools, Computers & folders, Access from other devices, and Advanced), which is also
reachable in a browser signed in with the Kadan password.

## Installing and running Kadan

### End users

Download the desktop installer for your operating system from
[GitHub Releases](https://github.com/ghalrym/Kadan/releases):

- **Linux:** `.AppImage` or `.deb` (bundles the local runtime and all 4 CUDA
  inference workloads)
- **Windows:** `.exe` or `.msi`
- **macOS:** `.dmg`

After launching Kadan, open **Settings → AI models** to download the local AI
models (startup never downloads models or runs inference automatically), or
switch to **Another computer** to connect to Kadan already running elsewhere.

### Running the desktop app from source

To run Kadan from a source checkout, build the embedded UI bundle and launch the
Tauri desktop app (`apps/kadan/`) — do **not** manually start FastAPI or Vite as
a standalone web app:

```sh
# 1. Build the embedded UI assets used by the desktop app
cd services/frontend && npm ci && npm run build && cd ../..

# 2. (When hosting locally) Create .venv with Python dependencies
python3 -m venv .venv
.venv/bin/python -m pip install -e services/tracing -r services/api/requirements.txt

# 3. Launch the native desktop app (auto-discovers .venv, services/, and kadan-worker)
cd apps/kadan/src-tauri && cargo run
```

> `services/frontend` is the UI package embedded inside the Tauri desktop app
> (and served at `/server` by a host). Its Vite dev server (`npm run dev`) is
> only for frontend UI development against an already-running Kadan instance.

## Components and services

| Component | Responsibility | Runtime |
| --- | --- | --- |
| Kadan desktop app | Native window, system tray, loopback proxy, auto-updater, Work sidecar, and local service supervisor | Tauri v2 desktop app (`apps/kadan/`) |
| Desktop UI | Agent chats, tasks, Space, Plugins, and Settings | Embedded in desktop app (`services/frontend/`); also reachable in a signed-in browser |
| Combined API | One FastAPI application mounting `/kadan`, `/tsuchi`, and `/hikari` (SQLite WAL by default) | Supervised by desktop app (`services/api/`, default port `8000`) |
| Tsuchi | Durable per-agent storage, search, files, and history | Internal API at `/tsuchi` (`services/tsuchi/`) |
| Hikari | Chat, decisions, images, speech, and transcription | Internal API at `/hikari` (`services/hikari/`) |
| Inference workers | Native C++20/CUDA `kadan-worker` (`llm`, `speech`, `tts`, `image`) | Supervised by desktop app (`services/hikari/inference_worker/`) |

Kadan owns agent decisions; Tsuchi owns storage and retrieval; Hikari owns
inference. All four local inference capabilities compile into one native
C++20/CUDA `kadan-worker` binary (`llm`, `speech`, `tts`, `image`) with zero
LibTorch or container dependencies.

- [User expectations](docs/user-expectations/README.md) describe current
  behavior, limits, and recovery by feature (see
  [Install and use](docs/user-expectations/install-and-use.md)).
- [Open proposals](docs/user-expectations/proposals.md) are separate from
  behavior available on `master`.
- [Desktop application architecture](docs/architecture/desktop-apps.md) explains
  how the Tauri app, loopback proxy, supervisor, and updater work.

## Architecture and services

- **Desktop app (`apps/kadan/`):** Tauri v2 desktop application with an embedded
  loopback proxy (`proxy.rs`), system tray (`tray.rs`), auto-updater
  (`host_updater.rs`, `updater.rs`), local Work sidecar (`work_sidecar.rs`), and
  process supervisor (`supervisor.rs`). In host mode it starts and manages the
  Combined API, agent runner, and `kadan-worker` processes in dependency order;
  in connect mode it proxies directly to another computer running Kadan.
- **Combined API (`services/api/combined/main.py`):** Launched by the desktop
  app supervisor. Mounts Tsuchi (`/tsuchi`), Hikari (`/hikari`), and Kadan
  (`/kadan`), uses SQLite WAL mode (`HIKARI_DATABASE_URL`) out of the box, and
  optionally serves the built UI bundle when `KADAN_FRONTEND_DIR` is set (for
  browser access to `/server` on the hosting machine).
- **Agent runner (`python -m kadan.runner`):** Supervised by the desktop app.
  Runs agent conversation loops, background memory extraction, compaction, and
  image/pet queues against the combined API.
- **Native inference worker (`kadan-worker`):** Single C++20/CUDA executable
  launched once per capability (`--workload=llm|speech|tts|image`). Every worker
  connects over WebSocket to `/hikari/v1/workers` and shares one per-computer
  RAM/VRAM ledger (`WorkerHub` + `memory_scheduler`). Models load lazily on
  demand, queue by priority (`llm` → `tts` → `speech` → `image`), and reclaim
  idle VRAM automatically.
  - **Language, Vision & Decisions (`llm`):** Inkling 2 Mini on Hikari's native
    Strata engine, with exact in-place hot-swapping between standard (`base`)
    and `abliterated` weights when both checkpoints of the same precision are
    downloaded.
  - **Image generation & editing (`image`):** FLUX.2 Klein 4B Distilled on pure
    native C++/CUDA (cuBLAS + custom FlashAttention/Conv/GroupNorm kernels, no
    LibTorch).
  - **Speech to text (`speech`):** Qwen3-ASR 1.7B.
  - **Text to speech (`tts`):** Qwen3-TTS 1.7B CustomVoice.

## Building and bundling installers natively

### Stage the desktop runtime (UI bundle + Python venv + all 4 CUDA workers)

From the repository root on a Linux machine with the NVIDIA CUDA Toolkit
installed:

```sh
bash scripts/bundle-kadan-runtime.sh
```

This builds the embedded UI bundle (`services/frontend`), stages the Python
services and a relocatable `venv`, compiles `kadan-worker` with
`KADAN_ENABLE_CUDA=ON` (all 4 workloads: `llm`, `speech`, `tts`, `image`), and
**verifies** via `kadan-worker --list-workloads` that all 4 workloads are
present before finishing. On Windows, use `.\scripts\bundle-kadan-runtime.ps1`
(passing `-WorkerBin` for a built `kadan-worker.exe`, or
`KADAN_ALLOW_NO_WORKER=1` to stage without local workers).

To build the desktop app installers (`apps/kadan`):

```sh
cd apps/kadan && cargo tauri build
```

### Remote GPU workers

To run inference workers on a separate GPU machine pointing at an existing Kadan
host:

```sh
kadan-worker --workload=llm --api-url=ws://API_HOST:8000/hikari/v1/workers --token=insecure-api-key
kadan-worker --workload=image --api-url=ws://API_HOST:8000/hikari/v1/workers --token=insecure-api-key
kadan-worker --workload=speech --api-url=ws://API_HOST:8000/hikari/v1/workers --token=insecure-api-key
kadan-worker --workload=tts --api-url=ws://API_HOST:8000/hikari/v1/workers --token=insecure-api-key
```

## Development and unit tests

Install the shared tracing package into `.venv` first:

```sh
.venv/bin/python -m pip install -e services/tracing
```

Run unit tests (automated tests are unit tests only; no inference runs):

```sh
.venv/bin/python services/hikari/bin/hikari.py check inference-worker
.venv/bin/python services/hikari/bin/hikari.py check api
.venv/bin/pytest services/kadan/kadan/api/tests services/tsuchi/tests services/api/tests services/tracing/tests
cd apps/kadan/src-tauri && cargo test
cd services/frontend && npm run lint && npm test
```

## Local tracing

[Observability architecture](docs/architecture/observability.md) defines the
shared span-first tracing model and privacy boundary. Tracing stays disabled
until `OTEL_EXPORTER_OTLP_TRACES_ENDPOINT` is configured (with
`OTEL_SDK_DISABLED=false`).

## Security

Kadan is a single-owner local prototype with simple bearer API-key checks
(default `insecure-api-key`). See
[security and operator responsibility](docs/user-expectations/security.md).
