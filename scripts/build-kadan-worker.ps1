param(
    [Parameter(Mandatory = $true)][string]$VcpkgRoot,
    [string]$CudaPath = $env:CUDA_PATH,
    [string]$BuildDirectory = (Join-Path $PSScriptRoot '..\build-worker-windows'),
    [string]$InstallDirectory = (Join-Path $PSScriptRoot '..\build-worker-windows-install'),
    [string]$CudaArchitectures = '80;86;89;90'
)

$ErrorActionPreference = 'Stop'
$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$VcpkgRoot = (Resolve-Path $VcpkgRoot).Path
if (-not $CudaPath) { throw 'CUDA_PATH environment variable or -CudaPath parameter is required.' }
$CudaPath = (Resolve-Path $CudaPath).Path
$BuildDirectory = [IO.Path]::GetFullPath($BuildDirectory)
$InstallDirectory = [IO.Path]::GetFullPath($InstallDirectory)

# Import the same MSVC environment used by the desktop build.
$vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
$vsPath = & $vswhere -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
if (-not $vsPath) { throw 'Visual Studio C++ x64 build tools are required.' }
Import-Module (Join-Path $vsPath 'Common7\Tools\Microsoft.VisualStudio.DevShell.dll')
Enter-VsDevShell -VsInstallPath $vsPath -SkipAutomaticLocation -DevCmdArguments '-arch=x64 -host_arch=x64'
$cmake = Join-Path $vsPath 'Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe'
$ninja = Join-Path $vsPath 'Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja\ninja.exe'
$env:CUDA_PATH = $CudaPath
$env:PATH = "$CudaPath\bin;$CudaPath\bin\x64;$env:PATH"

& $cmake -S (Join-Path $repoRoot 'services\hikari\inference_worker') -B $BuildDirectory -G Ninja `
    "-DCMAKE_MAKE_PROGRAM=$ninja" `
    "-DCMAKE_TOOLCHAIN_FILE=$VcpkgRoot/scripts/buildsystems/vcpkg.cmake" `
    '-DVCPKG_TARGET_TRIPLET=x64-windows' `
    "-DCUDAToolkit_ROOT=$CudaPath" "-DCMAKE_CUDA_COMPILER=$CudaPath/bin/nvcc.exe" `
    '-DCMAKE_BUILD_TYPE=Release' '-DBUILD_TESTING=ON' `
    '-DKADAN_ENABLE_CUDA=ON' '-DKADAN_ENABLE_TTS_WORKER=ON' '-DKADAN_ENABLE_IMAGE_GENERATION=ON' `
    "-DCMAKE_CUDA_ARCHITECTURES=$CudaArchitectures"
if ($LASTEXITCODE) { throw 'Native worker configuration failed.' }

# These targets exercise file I/O, hashing, cancellation and admission only.
# POSIX-only test targets are not part of the Windows test set.
& $cmake --build $BuildDirectory --target kadan-worker windows-file-io-tests packed-read-team-tests --parallel 8
if ($LASTEXITCODE) { throw 'Native worker build failed.' }
$ctest = Join-Path (Split-Path $cmake) 'ctest.exe'
& $ctest --test-dir $BuildDirectory -R '^(windows-file-io|packed-read-team)$' --output-on-failure
if ($LASTEXITCODE) { throw 'Windows worker unit tests failed.' }
& $cmake --install $BuildDirectory --component kadan-worker --prefix $InstallDirectory
if ($LASTEXITCODE) { throw 'Native worker installation failed.' }

# Include the redistribution notices for bundled dependencies.
$licenseDir = Join-Path $InstallDirectory 'share\kadan\licenses'
foreach ($package in @('curl', 'openssl', 'libarchive', 'libpng', 'zlib', 'nlohmann-json', 'icu', 'pcre2')) {
    $copyright = Join-Path $VcpkgRoot "installed\x64-windows\share\$package\copyright"
    if (Test-Path -LiteralPath $copyright) {
        Copy-Item -LiteralPath $copyright -Destination (Join-Path $licenseDir "$package.txt")
    }
}
if (Test-Path -LiteralPath (Join-Path $CudaPath 'LICENSE')) {
    Copy-Item -LiteralPath (Join-Path $CudaPath 'LICENSE') -Destination (Join-Path $licenseDir 'CUDA-LICENSE.txt')
}

# This reports compiled capabilities; it does not load models or run inference.
$caps = & (Join-Path $InstallDirectory 'bin\kadan-worker.exe') --list-workloads
if ($LASTEXITCODE) { throw 'Installed worker could not start.' }
$capabilities = $caps | ConvertFrom-Json
$ids = @($capabilities.workloads | ForEach-Object { $_.id })
if (-not $capabilities.cuda -or @('llm', 'speech', 'tts', 'image' | Where-Object { $_ -notin $ids }).Count) {
    throw 'Installed worker must provide all four CUDA workloads.'
}
Write-Host "Windows worker installed at $InstallDirectory"
