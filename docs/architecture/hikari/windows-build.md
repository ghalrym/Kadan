# Windows native worker builds

The x64 Windows source build uses MSVC, Ninja, the CUDA toolkit and vcpkg's dynamic `x64-windows` dependencies. It feeds the existing Tauri desktop supervisor; no browser launcher or independently managed service is needed. User behavior is described in [Install and use](../../user-expectations/install-and-use.md).

## Maintainer build

Install Visual Studio 2022 C++ build tools (including CMake/Ninja), a CUDA toolkit compatible with that compiler, and vcpkg. Install the worker dependencies from the vcpkg checkout:

```powershell
.\vcpkg.exe install --triplet x64-windows 'curl[core,ssl]' openssl 'libarchive[core]' libpng nlohmann-json icu 'pcre2[core]'
```

From the Kadan repository, build and install all four native workloads:

```powershell
.\scripts\build-kadan-worker.ps1 -VcpkgRoot C:\dev\vcpkg -CudaPath 'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.4'
.\scripts\bundle-kadan-runtime.ps1 -WorkerBin .\build-worker-windows-install
```

The first script builds the worker, runs only the Windows file-I/O and packed-read unit tests, installs its executable, catalog, dependencies and available license notices, and checks its compiled workload list without inference. `-CudaArchitectures` can restrict compilation to the intended deployment hardware. The existing Tauri packaging flow must include the staged runtime resources. The runtime bundler replaces its staging directory, so run it in a build checkout, never against an installation currently in use.

Windows installation places the worker and dependent DLLs together in `bin`; the POSIX shell launcher and `libexec` layout remain exclusive to non-Windows builds. System DLLs and the NVIDIA driver are supplied by the operating system and installed driver. The desktop supervisor launches the worker once per ability. Model downloads remain separate and require license acknowledgement.

## Validation scope and remaining work

The Windows port covers MSVC compilation, native checkpoint reads and identity, exclusive output creation, cancellation, download hashing, upload locks and service startup. Unit tests do not generate model output. Checkpoint reads retain independent offsets for concurrent readers, and packed-reader stack reservations remain included in memory admission. Download buffers use heap storage rather than overflowing the default Windows thread stack.

Claude's interactive sign-in still requires POSIX terminal support and reports an unavailable message on Windows. Other local services can start without importing POSIX-only modules.

The scheduled release workflow still stages Windows builds without a worker until CUDA and dependency provisioning are added to that job. This source-build support does not claim a tested Windows installer release or validated inference performance. Maintainers must manually validate model execution and installer behavior before promoting full Windows release support.
