#include "kadan/platform.hpp"

#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>

namespace {
void check(bool condition, const char* message) {
    if (!condition)
        throw std::runtime_error(message);
}
}  // namespace

int main() {
    using namespace kadan::platform;

    const auto boot_id = machine_boot_id();
    check(!boot_id.empty(), "machine_boot_id returned empty");
#ifdef _WIN32
    check(boot_id.starts_with("win-"), "machine_boot_id missing win- prefix");
    check(
        std::string(nvml_library_name()) == "nvml.dll",
        "unexpected Windows NVML library name"
    );
#elif defined(__APPLE__)
    check(boot_id.starts_with("mac-"), "machine_boot_id missing mac- prefix");
    check(
        std::string(nvml_library_name()).empty(), "unexpected macOS NVML library name"
    );
#else
    check(
        std::string(nvml_library_name()) == "libnvidia-ml.so.1",
        "unexpected POSIX NVML library name"
    );
#endif

    check(!host_name().empty(), "host_name returned empty");
    const auto pid = process_id();
    check(pid > 0, "process_id returned zero");

    const auto exe = executable_path();
    check(!exe.empty() && std::filesystem::exists(exe), "executable_path invalid");

    const auto mem = probe_memory(false);
    check(mem.physical_ram_total > 0, "physical_ram_total returned zero");
    check(mem.ram_total > 0, "ram_total returned zero");
    check(mem.ram_free <= mem.ram_total, "ram_free exceeded ram_total");

    const auto temp_dir = std::filesystem::temp_directory_path();
    const auto disk = probe_disk(temp_dir);
    check(disk.total > 0, "disk total returned zero");
    check(disk.available <= disk.total, "disk available exceeded total");

    check(process_rss_bytes() > 0, "process_rss_bytes returned zero");
    check(!default_model_dir().empty(), "default_model_dir returned empty");

    const auto root = temp_dir / ("kadan-platform-test-" + std::to_string(pid));
    std::filesystem::remove_all(root);
    check(
        std::filesystem::create_directory(root), "failed to create platform test folder"
    );
    auto cleanup = [&] {
        std::filesystem::remove_all(root);
    };
    try {
        const auto lock_path = root / "worker.lock";
        {
            FileLock first;
            check(!first, "default FileLock should not be locked");
            check(first.acquire(lock_path, true), "first lock acquisition failed");
            check(static_cast<bool>(first), "first lock should report locked");

            FileLock contender;
            check(
                !contender.acquire(lock_path, true),
                "non-blocking lock succeeded while already held"
            );
            check(!contender, "failed lock acquisition should remain unlocked");

            FileLock moved(std::move(first));
            check(static_cast<bool>(moved), "moved-to FileLock should remain locked");
            check(
                !contender.acquire(lock_path, true),
                "lock was not preserved across move"
            );

            moved.release();
            check(!moved, "released FileLock should be unlocked");
            check(
                contender.acquire(lock_path, true),
                "lock acquisition failed after release"
            );
            contender.release();
        }
        cleanup();
    } catch (const std::exception& error) {
        cleanup();
        std::cerr << error.what() << '\n';
        return 1;
    }

    std::cout << "Platform probes and file locks passed.\n";
    return 0;
}
