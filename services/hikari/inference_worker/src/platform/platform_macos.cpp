#include "kadan/platform.hpp"

#ifdef __APPLE__

#include <algorithm>
#include <array>
#include <cerrno>
#include <cstdlib>
#include <dlfcn.h>
#include <fcntl.h>
#include <mach-o/dyld.h>
#include <mach/mach.h>
#include <mach/mach_host.h>
#include <mach/task_info.h>
#include <stdexcept>
#include <sys/file.h>
#include <sys/statvfs.h>
#include <sys/sysctl.h>
#include <unistd.h>
#include <utility>
#include <vector>

namespace kadan::platform {
namespace {
constexpr std::uint64_t kHostMargin = 1024ULL * 1024 * 1024;
}  // namespace

std::string machine_boot_id() {
    std::array<char, 128> uuid{};
    std::size_t size = uuid.size() - 1;
    if (sysctlbyname("kern.bootsessionuuid", uuid.data(), &size, nullptr, 0) == 0
        && size > 0 && uuid[0] != '\0') {
        std::string id(uuid.data());
        while (!id.empty()
               && (id.back() == '\0' || id.back() == '\n' || id.back() == '\r'))
            id.pop_back();
        if (!id.empty())
            return "mac-" + id;
    }
    const auto fallback = host_name();
    if (fallback.empty())
        throw std::runtime_error("computer_identity");
    return "mac-" + fallback;
}

std::string host_name() {
    std::array<char, 256> host{};
    if (gethostname(host.data(), host.size() - 1) != 0)
        return "localhost";
    return host.data();
}

std::uint64_t process_id() {
    return static_cast<std::uint64_t>(getpid());
}

std::filesystem::path executable_path() {
    std::uint32_t size = 0;
    _NSGetExecutablePath(nullptr, &size);
    if (size == 0)
        return {};
    std::vector<char> buffer(size + 1, '\0');
    if (_NSGetExecutablePath(buffer.data(), &size) != 0)
        return {};
    std::error_code ec;
    const auto resolved = std::filesystem::weakly_canonical(buffer.data(), ec);
    if (!ec && !resolved.empty())
        return resolved;
    return std::filesystem::path(buffer.data());
}

MemoryInfo probe_memory(bool /*apply_container_limit*/) {
    std::uint64_t total = 0;
    std::size_t total_len = sizeof(total);
    if (sysctlbyname("hw.memsize", &total, &total_len, nullptr, 0) != 0 || total == 0)
        throw std::runtime_error("host_memory_probe");

    vm_size_t page_size = 0;
    if (host_page_size(mach_host_self(), &page_size) != KERN_SUCCESS
        || page_size == 0) {
        const long sc = sysconf(_SC_PAGESIZE);
        if (sc <= 0)
            throw std::runtime_error("host_memory_probe");
        page_size = static_cast<vm_size_t>(sc);
    }

    vm_statistics64_data_t vm{};
    mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
    if (host_statistics64(
            mach_host_self(),
            HOST_VM_INFO64,
            reinterpret_cast<host_info64_t>(&vm),
            &count
        )
        != KERN_SUCCESS)
        throw std::runtime_error("host_memory_probe");

    // On XNU, free_count already includes speculative_count; inactive_count and
    // purgeable_count represent reclaimable memory analogous to Linux MemAvailable.
    const std::uint64_t avail_pages = static_cast<std::uint64_t>(vm.free_count)
                                      + static_cast<std::uint64_t>(vm.inactive_count)
                                      + static_cast<std::uint64_t>(vm.purgeable_count);
    const std::uint64_t avail = std::min<std::uint64_t>(
        total, avail_pages * static_cast<std::uint64_t>(page_size)
    );

    MemoryInfo info{};
    info.physical_ram_total = total;
    info.ram_total = total;
    info.physical_ram_free = avail > kHostMargin ? avail - kHostMargin : 0;
    info.ram_free = info.physical_ram_free;
    return info;
}

DiskInfo probe_disk(const std::filesystem::path& path) {
    struct statvfs disk{};
    if (statvfs(path.c_str(), &disk) != 0)
        throw std::runtime_error("disk_probe");
    return {
        static_cast<std::uint64_t>(disk.f_blocks) * disk.f_frsize,
        static_cast<std::uint64_t>(disk.f_bavail) * disk.f_frsize
    };
}

std::uint64_t process_rss_bytes() {
    task_vm_info_data_t vm_info{};
    mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
    if (task_info(
            mach_task_self(),
            TASK_VM_INFO,
            reinterpret_cast<task_info_t>(&vm_info),
            &count
        )
        == KERN_SUCCESS) {
        if (vm_info.phys_footprint > 0)
            return static_cast<std::uint64_t>(vm_info.phys_footprint);
        if (vm_info.resident_size > 0)
            return static_cast<std::uint64_t>(vm_info.resident_size);
    }
    mach_task_basic_info_data_t basic{};
    mach_msg_type_number_t basic_count = MACH_TASK_BASIC_INFO_COUNT;
    if (task_info(
            mach_task_self(),
            MACH_TASK_BASIC_INFO,
            reinterpret_cast<task_info_t>(&basic),
            &basic_count
        )
        == KERN_SUCCESS) {
        return static_cast<std::uint64_t>(basic.resident_size);
    }
    return 0;
}

DynamicLibrary::DynamicLibrary(const char* name) {
    if (name && *name)
        handle_ = dlopen(name, RTLD_NOW);
}

DynamicLibrary::~DynamicLibrary() {
    if (handle_)
        dlclose(handle_);
}

DynamicLibrary::DynamicLibrary(DynamicLibrary&& other) noexcept
    : handle_(std::exchange(other.handle_, nullptr)) {
}

DynamicLibrary& DynamicLibrary::operator=(DynamicLibrary&& other) noexcept {
    if (this != &other) {
        if (handle_)
            dlclose(handle_);
        handle_ = std::exchange(other.handle_, nullptr);
    }
    return *this;
}

void* DynamicLibrary::raw_symbol(const char* name) const {
    return handle_ ? dlsym(handle_, name) : nullptr;
}

const char* nvml_library_name() {
    return "";
}

FileLock::~FileLock() {
    release();
}

FileLock::FileLock(FileLock&& other) noexcept
    : handle_(std::exchange(other.handle_, -1)),
      locked_(std::exchange(other.locked_, false)) {
}

FileLock& FileLock::operator=(FileLock&& other) noexcept {
    if (this != &other) {
        release();
        handle_ = std::exchange(other.handle_, -1);
        locked_ = std::exchange(other.locked_, false);
    }
    return *this;
}

bool FileLock::acquire(const std::filesystem::path& path, bool non_blocking) {
    release();
    const int fd = open(path.c_str(), O_CREAT | O_RDWR | O_CLOEXEC | O_NOFOLLOW, 0600);
    if (fd < 0)
        throw std::runtime_error("file_lock_open");
    const int op = LOCK_EX | (non_blocking ? LOCK_NB : 0);
    if (flock(fd, op) != 0) {
        const int err = errno;
        close(fd);
        if (non_blocking && (err == EWOULDBLOCK || err == EAGAIN))
            return false;
        throw std::runtime_error("file_lock_failed");
    }
    handle_ = fd;
    locked_ = true;
    return true;
}

void FileLock::release() {
    if (handle_ >= 0) {
        close(static_cast<int>(handle_));
        handle_ = -1;
    }
    locked_ = false;
}

std::filesystem::path default_model_dir() {
    const char* home = std::getenv("HOME");
    return std::filesystem::path(home && *home ? home : "/tmp")
           / "Library/Application Support/Kadan/models";
}

}  // namespace kadan::platform

#endif  // __APPLE__
