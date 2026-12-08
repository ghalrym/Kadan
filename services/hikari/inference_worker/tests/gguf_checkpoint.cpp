#include "kadan/gguf_checkpoint.hpp"

#include <array>
#include <atomic>
#include <bit>
#include <filesystem>
#include <fstream>
#include <future>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <tuple>
#include <utility>
#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <cstring>
#include <mutex>
#include <windows.h>
#else
#include <cerrno>
#include <fcntl.h>
#include <unistd.h>
#endif

#include "kadan/platform.hpp"

namespace {
struct MetadataReads {
    std::uint64_t header_end = 0, requested_end = 0;
    std::size_t calls = 0, windows = 0, maximum_request = 0;
    std::uint64_t trigger_offset = 0;
    bool crossed_header = false, triggered = false;
    std::atomic_bool* cancel_after_refill = nullptr;
    const char* append_after_refill = nullptr;
    int mutation_error = 0;
#ifdef _WIN32
    BY_HANDLE_FILE_INFORMATION target{};
    bool has_target = false;
    std::filesystem::path append_path;
    bool sharing_denied = false;
#endif
};

thread_local MetadataReads* active_metadata_reads = nullptr;
}  // namespace

#ifdef _WIN32
namespace {
using ReadFileFn = BOOL(WINAPI*)(HANDLE, LPVOID, DWORD, LPDWORD, LPOVERLAPPED);
ReadFileFn original_read_file = nullptr;

BOOL WINAPI observed_read_file(
    HANDLE file,
    LPVOID buffer,
    DWORD bytes_to_read,
    LPDWORD bytes_read,
    LPOVERLAPPED overlapped
) {
    auto* observed = active_metadata_reads;
    bool matches = false;
    if (observed && observed->has_target && overlapped != nullptr) {
        const DWORD saved_error = GetLastError();
        BY_HANDLE_FILE_INFORMATION info{};
        matches = GetFileInformationByHandle(file, &info)
                  && info.dwVolumeSerialNumber == observed->target.dwVolumeSerialNumber
                  && info.nFileIndexHigh == observed->target.nFileIndexHigh
                  && info.nFileIndexLow == observed->target.nFileIndexLow;
        SetLastError(saved_error);
    }
    if (!matches)
        return original_read_file(file, buffer, bytes_to_read, bytes_read, overlapped);
    const std::uint64_t offset =
        (std::uint64_t(overlapped->OffsetHigh) << 32) | overlapped->Offset;
    const std::size_t count = bytes_to_read;
    ++observed->calls;
    observed->maximum_request = std::max(observed->maximum_request, count);
    if (offset > observed->header_end || count > observed->header_end - offset) {
        observed->crossed_header = true;
    } else {
        observed->requested_end = std::max(observed->requested_end, offset + count);
        if (offset % 65536 == 0 && count > 0
            && count == std::min<std::uint64_t>(65536, observed->header_end - offset))
            ++observed->windows;
    }
    const BOOL result =
        original_read_file(file, buffer, bytes_to_read, bytes_read, overlapped);
    const DWORD saved_error = GetLastError();
    if ((result || saved_error == ERROR_IO_PENDING)
        && offset == observed->trigger_offset && count == 65536
        && !observed->triggered) {
        observed->triggered = true;
        if (observed->cancel_after_refill)
            observed->cancel_after_refill->store(true);
        if (!observed->append_path.empty()) {
            const HANDLE writer = CreateFileW(
                observed->append_path.c_str(),
                FILE_APPEND_DATA,
                FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                nullptr,
                OPEN_EXISTING,
                FILE_ATTRIBUTE_NORMAL,
                nullptr
            );
            const DWORD open_error = GetLastError();
            if (writer != INVALID_HANDLE_VALUE)
                CloseHandle(writer);
            observed->sharing_denied =
                writer == INVALID_HANDLE_VALUE && open_error == ERROR_SHARING_VIOLATION;
        }
    }
    SetLastError(saved_error);
    return result;
}

void install_read_file_hook() {
    static std::once_flag once;
    std::call_once(once, [] {
        auto* base = reinterpret_cast<std::uint8_t*>(GetModuleHandleW(nullptr));
        if (base == nullptr)
            throw std::runtime_error("win_module_handle");
        auto* dos = reinterpret_cast<const IMAGE_DOS_HEADER*>(base);
        auto* nt = reinterpret_cast<const IMAGE_NT_HEADERS*>(base + dos->e_lfanew);
        const auto& dir =
            nt->OptionalHeader.DataDirectory[IMAGE_DIRECTORY_ENTRY_IMPORT];
        auto* desc =
            reinterpret_cast<const IMAGE_IMPORT_DESCRIPTOR*>(base + dir.VirtualAddress);
        std::size_t patched = 0;
        for (; desc->Name != 0; ++desc) {
            auto* lookup = reinterpret_cast<const IMAGE_THUNK_DATA*>(
                base
                + (desc->OriginalFirstThunk ? desc->OriginalFirstThunk
                                            : desc->FirstThunk)
            );
            auto* iat = reinterpret_cast<IMAGE_THUNK_DATA*>(base + desc->FirstThunk);
            for (; lookup->u1.AddressOfData != 0; ++lookup, ++iat) {
                if (IMAGE_SNAP_BY_ORDINAL(lookup->u1.Ordinal))
                    continue;
                auto* by_name = reinterpret_cast<const IMAGE_IMPORT_BY_NAME*>(
                    base + lookup->u1.AddressOfData
                );
                if (std::strcmp(by_name->Name, "ReadFile") != 0)
                    continue;
                DWORD old_protect = 0;
                if (!VirtualProtect(
                        &iat->u1.Function,
                        sizeof(iat->u1.Function),
                        PAGE_READWRITE,
                        &old_protect
                    ))
                    throw std::runtime_error("win_iat_protect");
                if (original_read_file == nullptr)
                    original_read_file = reinterpret_cast<ReadFileFn>(iat->u1.Function);
                iat->u1.Function = reinterpret_cast<ULONG_PTR>(&observed_read_file);
                DWORD ignored = 0;
                VirtualProtect(
                    &iat->u1.Function, sizeof(iat->u1.Function), old_protect, &ignored
                );
                ++patched;
            }
        }
        if (patched == 0 || original_read_file == nullptr)
            throw std::runtime_error("win_iat_readfile");
    });
}
}  // namespace
#else
#ifdef __APPLE__
#include <dlfcn.h>

extern "C" ssize_t pread(int fd, void* output, size_t count, off_t offset) {
    static auto original_pread =
        reinterpret_cast<ssize_t (*)(int, void*, size_t, off_t)>(
            dlsym(RTLD_NEXT, "pread")
        );
#else
extern "C" ssize_t original_pread(int, void*, size_t, off_t) asm("__real_pread");
extern "C" ssize_t observed_pread(int, void*, size_t, off_t) asm("__wrap_pread");

extern "C" ssize_t observed_pread(int fd, void* output, size_t count, off_t offset) {
#endif
    auto* observed = active_metadata_reads;
    if (!observed)
        return original_pread(fd, output, count, offset);
    ++observed->calls;
    observed->maximum_request = std::max(observed->maximum_request, count);
    if (offset < 0 || std::uint64_t(offset) > observed->header_end
        || count > observed->header_end - std::uint64_t(offset)) {
        observed->crossed_header = true;
    } else {
        observed->requested_end =
            std::max(observed->requested_end, std::uint64_t(offset) + count);
        if (std::uint64_t(offset) % 65536 == 0 && count > 0
            && count
                   == std::min<std::uint64_t>(
                       65536, observed->header_end - std::uint64_t(offset)
                   ))
            ++observed->windows;
    }
    const auto result = original_pread(fd, output, count, offset);
    const int saved_errno = errno;
    if (result > 0 && offset >= 0 && std::uint64_t(offset) == observed->trigger_offset
        && count == 65536 && !observed->triggered) {
        observed->triggered = true;
        if (observed->cancel_after_refill)
            observed->cancel_after_refill->store(true);
        if (observed->append_after_refill) {
            const int changed =
                ::open(observed->append_after_refill, O_WRONLY | O_APPEND | O_CLOEXEC);
            if (changed < 0) {
                observed->mutation_error = errno;
            } else {
                const char byte = 0;
                if (::write(changed, &byte, 1) != 1)
                    observed->mutation_error = errno ? errno : EIO;
                if (::close(changed) != 0 && !observed->mutation_error)
                    observed->mutation_error = errno;
            }
        }
    }
    errno = saved_errno;
    return result;
}
#endif

using namespace kadan::checkpoint;

namespace {
void check(bool ok) {
    if (!ok)
        throw std::runtime_error("check_failed");
}

#ifdef _WIN32
void check_sharing_denied(const std::filesystem::path& path) {
    const HANDLE handle = CreateFileW(
        path.c_str(),
        FILE_APPEND_DATA,
        FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
        nullptr,
        OPEN_EXISTING,
        FILE_ATTRIBUTE_NORMAL,
        nullptr
    );
    const DWORD error = GetLastError();
    if (handle != INVALID_HANDLE_VALUE)
        CloseHandle(handle);
    check(handle == INVALID_HANDLE_VALUE && error == ERROR_SHARING_VIOLATION);
}
#endif

template <class F> void fails(F fn, std::string_view expected) {
    bool rejected = false;
    try {
        fn();
    } catch (const std::exception& e) {
        if (e.what() != expected)
            throw std::runtime_error(std::string(expected) + ": " + e.what());
        rejected = true;
    }
    check(rejected);
}

using Bytes = std::vector<std::uint8_t>;

void append(Bytes& b, std::uint64_t value, unsigned width) {
    for (unsigned i = 0; i < width; ++i)
        b.push_back(static_cast<std::uint8_t>(value >> (8 * i)));
}

void text(Bytes& b, std::string_view value) {
    append(b, value.size(), 8);
    b.insert(b.end(), value.begin(), value.end());
}

struct Tensor {
    std::string name;
    std::uint32_t type;
    std::vector<std::uint64_t> shape;
    Bytes data;
};

class Fixture {
public:
    std::filesystem::path root;

    Fixture() {
        static std::atomic<std::uint64_t> counter{0};
        root = std::filesystem::temp_directory_path()
               / ("kadan-gguf-unit-" + std::to_string(kadan::platform::process_id())
                  + "-" + std::to_string(++counter));
        std::filesystem::create_directories(root);
    }

    ~Fixture() {
        std::error_code e;
        std::filesystem::remove_all(root, e);
    }

    std::filesystem::path file(unsigned split) const {
        return root
               / (split == 0 ? "muse-00001-of-00002.gguf" : "muse-00002-of-00002.gguf");
    }

    // An unsplit file has no split keys and its own, unnumbered name.
    void write(
        unsigned split,
        const std::vector<Tensor>& tensors,
        std::uint32_t total = 4,
        bool single = false
    ) {
        Bytes b;
        append(b, 0x46554747, 4);
        append(b, 3, 4);
        append(b, tensors.size(), 8);
        append(b, single ? 8 : 11, 8);
        auto integer = [&](std::string_view key, std::uint32_t value) {
            text(b, key);
            append(b, 4, 4);
            append(b, value, 4);
        };
        if (!single) {
            integer("split.no", split);
            integer("split.count", 2);
            integer("split.tensors.count", total);
        }
        text(b, "muse-spark.hash_offsets");
        append(b, 9, 4);
        append(b, 10, 4);
        append(b, 2, 8);
        append(b, 0, 8);
        append(b, 300001275, 8);
        text(b, "general.architecture");
        append(b, 8, 4);
        text(b, "muse-spark");
        text(b, "muse-spark.expert_weights_norm");
        append(b, 7, 4);
        append(b, 1, 1);
        text(b, "muse-spark.temperature");
        append(b, 6, 4);
        append(b, std::bit_cast<std::uint32_t>(.5f), 4);
        text(b, "muse-spark.attention_swa");
        append(b, 9, 4);
        append(b, 7, 4);
        append(b, 3, 8);
        b.insert(b.end(), {1, 0, 1});
        text(b, "tokenizer.ggml.tokens");
        append(b, 9, 4);
        append(b, 8, 4);
        append(b, 2, 8);
        text(b, "a");
        text(b, "b");
        text(b, "tokenizer.ggml.token_type");
        append(b, 9, 4);
        append(b, 5, 4);
        append(b, 2, 8);
        append(b, 1, 4);
        append(b, 3, 4);
        integer("general.alignment", 32);
        std::uint64_t offset = 0;
        for (const auto& t : tensors) {
            text(b, t.name);
            append(b, t.shape.size(), 4);
            for (auto d : t.shape)
                append(b, d, 8);
            append(b, t.type, 4);
            append(b, offset, 8);
            offset = (offset + t.data.size() + 31) / 32 * 32;
        }
        if (!tensors.empty())
            while (b.size() % 32)
                b.push_back(0);
        const auto begin = b.size();
        for (const auto& t : tensors) {
            b.insert(b.end(), t.data.begin(), t.data.end());
            while ((b.size() - begin) % 32)
                b.push_back(0);
        }
        std::ofstream out(single ? root / "model.gguf" : file(split), std::ios::binary);
        out.write(reinterpret_cast<const char*>(b.data()), b.size());
    }
};

Bytes f32(std::initializer_list<float> values) {
    Bytes b;
    for (auto v : values)
        append(b, std::bit_cast<std::uint32_t>(v), 4);
    return b;
}

void write_bytes(const std::filesystem::path& path, const Bytes& bytes) {
    std::ofstream output(path, std::ios::binary | std::ios::trunc);
    output.write(reinterpret_cast<const char*>(bytes.data()), bytes.size());
    check(bool(output));
}

class ObserveMetadataReads {
public:
    ObserveMetadataReads(MetadataReads& reads, const std::filesystem::path& target) {
        check(active_metadata_reads == nullptr);
#ifdef _WIN32
        install_read_file_hook();
        const HANDLE handle = CreateFileW(
            target.c_str(),
            FILE_READ_ATTRIBUTES,
            FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
            nullptr,
            OPEN_EXISTING,
            FILE_ATTRIBUTE_NORMAL,
            nullptr
        );
        check(handle != INVALID_HANDLE_VALUE);
        reads.has_target = GetFileInformationByHandle(handle, &reads.target) != 0;
        CloseHandle(handle);
        check(reads.has_target);
#else
        (void)target;
#endif
        active_metadata_reads = &reads;
    }

    ~ObserveMetadataReads() {
        active_metadata_reads = nullptr;
    }

    ObserveMetadataReads(const ObserveMetadataReads&) = delete;
    ObserveMetadataReads& operator=(const ObserveMetadataReads&) = delete;
};

struct LargeMetadata {
    Bytes header;
    std::string large_string;
    std::vector<std::string> strings;
    std::vector<std::int64_t> integers;
};

LargeMetadata large_metadata(bool has_tensor = true) {
    LargeMetadata fixture;
    auto& data = fixture.header;
    append(data, 0x46554747, 4);
    append(data, 3, 4);
    append(data, has_tensor ? 1 : 0, 8);
    append(data, 4, 8);
    text(data, "padding");
    append(data, 8, 4);
    // The following key's eight-byte length straddles the first 64 KiB boundary.
    text(data, std::string(65532 - data.size() - 8, 'p'));
    check(data.size() == 65532);
    text(data, "crossing");
    append(data, 8, 4);
    fixture.large_string.resize(2 * 65536 + 37);
    for (std::size_t i = 0; i < fixture.large_string.size(); ++i)
        fixture.large_string[i] = char('a' + i % 26);
    text(data, fixture.large_string);
    text(data, "numbers");
    append(data, 9, 4);
    append(data, 5, 4);
    append(data, 20003, 8);
    for (std::int32_t i = 0; i < 20003; ++i) {
        const auto value = i % 97 - 48;
        fixture.integers.push_back(value);
        append(data, std::bit_cast<std::uint32_t>(value), 4);
    }
    text(data, "strings");
    append(data, 9, 4);
    append(data, 8, 4);
    fixture.strings = {"left", std::string(65536 + 19, 'z'), "right"};
    append(data, fixture.strings.size(), 8);
    for (const auto& value : fixture.strings)
        text(data, value);
    if (has_tensor) {
        text(data, "described_but_unread");
        append(data, 1, 4);
        append(data, 4, 8);
        append(data, 0, 4);
        append(data, 0, 8);
    }
    check(data.size() % 65536 != 0);
    return fixture;
}

void buffered_metadata_boundaries() {
    Fixture fixture;
    const auto serialized = large_metadata();
    const auto header_end = serialized.header.size();
    const auto path = fixture.file(0).string();
    std::atomic_bool cancel = false;
    auto header_only = serialized.header;
    // GGUF seeks to the aligned data offset even with no payload allocation.
    // Keep its padding available while bounding actual reads at header_end.
    while (header_only.size() % 32)
        header_only.push_back(0);
    for (const bool payload_present : {false, true}) {
        auto bytes = header_only;
        if (payload_present)
            bytes.resize(bytes.size() + 128 * 1024, 0xa5);
        write_bytes(fixture.file(0), bytes);
        MetadataReads reads{.header_end = header_end};
        {
            ObserveMetadataReads observe(reads, fixture.file(0));
            GgufMetadata metadata(path, cancel);
            check(metadata.tensor_count() == 1);
            check(metadata.string("crossing") == serialized.large_string);
            check(metadata.integers("numbers") == serialized.integers);
            check(metadata.strings("strings") == serialized.strings);
        }
        // A real payload follows one variant, but even the final short refill
        // must stop exactly at the preflight header end rather than file EOF.
        check(!reads.crossed_header && reads.requested_end == header_end);
        check(reads.windows == (header_end + 65535) / 65536);
        check(reads.calls > reads.windows && reads.calls <= reads.windows + 36);
    }
    write_bytes(fixture.file(0), header_only);
    MetadataReads cancelled{.header_end = header_end};
    cancelled.cancel_after_refill = &cancel;
    {
        ObserveMetadataReads observe(cancelled, fixture.file(0));
        fails([&] { GgufMetadata metadata(path, cancel); }, "gguf_cancelled");
    }
    check(cancelled.triggered && cancelled.windows == 1 && !cancelled.crossed_header);
    cancel = false;
    MetadataReads changed{.header_end = header_end};
#ifdef _WIN32
    changed.append_path = fixture.file(0);
    {
        ObserveMetadataReads observe(changed, fixture.file(0));
        GgufMetadata metadata(path, cancel);
        check(metadata.tensor_count() == 1);
    }
    check(changed.triggered && changed.sharing_denied && !changed.crossed_header);
#else
    changed.append_after_refill = path.c_str();
    {
        ObserveMetadataReads observe(changed, fixture.file(0));
        fails([&] { GgufMetadata metadata(path, cancel); }, "gguf_checkpoint_changed");
    }
    check(changed.triggered && !changed.mutation_error && !changed.crossed_header);
#endif
    auto truncated = serialized.header;
    truncated.resize(65536 - 1);
    write_bytes(fixture.file(0), truncated);
    fails([&] { GgufMetadata metadata(path, cancel); }, "gguf_read_bounds");
}

void zero_tensor_metadata_buffering() {
    Fixture fixture;
    const auto serialized = large_metadata(false);
    const auto header_end = serialized.header.size();
    const auto path = fixture.file(0).string();
    write_bytes(path, serialized.header);
    std::atomic_bool cancel = false;
    MetadataReads reads{.header_end = header_end};
    {
        ObserveMetadataReads observe(reads, fixture.file(0));
        GgufMetadata metadata(path, cancel);
        check(metadata.tensor_count() == 0);
        check(metadata.string("crossing") == serialized.large_string);
        check(metadata.integers("numbers") == serialized.integers);
        check(metadata.strings("strings") == serialized.strings);
    }
    // There is no tensor payload, and this file ends at its exact metadata end.
    // Four fixed preflight reads precede two independent bounded window passes.
    const auto maximum_windows = (header_end + 65535) / 65536;
    check(!reads.crossed_header && reads.requested_end == header_end);
    check(reads.maximum_request <= 65536 && reads.windows == maximum_windows);
    check(reads.calls <= 4 + 2 * maximum_windows);

    MetadataReads cancelled{.header_end = header_end};
    cancelled.trigger_offset = 24;
    cancelled.cancel_after_refill = &cancel;
    {
        ObserveMetadataReads observe(cancelled, fixture.file(0));
        fails([&] { GgufMetadata metadata(path, cancel); }, "gguf_cancelled");
    }
    check(cancelled.triggered && cancelled.calls == 5 && !cancelled.crossed_header);
    cancel = false;
    MetadataReads changed{.header_end = header_end};
    changed.trigger_offset = 24;
#ifdef _WIN32
    changed.append_path = fixture.file(0);
    {
        ObserveMetadataReads observe(changed, fixture.file(0));
        GgufMetadata metadata(path, cancel);
        check(metadata.tensor_count() == 0);
    }
    check(changed.triggered && changed.sharing_denied && !changed.crossed_header);
    check(changed.maximum_request <= 65536);
#else
    changed.append_after_refill = path.c_str();
    {
        ObserveMetadataReads observe(changed, fixture.file(0));
        fails([&] { GgufMetadata metadata(path, cancel); }, "gguf_checkpoint_changed");
    }
    check(changed.triggered && !changed.mutation_error && !changed.crossed_header);
    check(changed.maximum_request <= 65536);
#endif
}

void reader_rows() {
    Fixture f;
    Bytes q3, q4, q8;
    // Literal GGML blocks, independent of the production dequantizer. Each
    // expert has two rows with a different positive FP16 multiplier.
    for (auto d : {0x3c00, 0x4000, 0x4200, 0x4400}) {
        Bytes b3(110, 0);
        b3[108] = d & 255;
        b3[109] = d >> 8;
        // Q3_K: zero six-bit subscales represent -32; zero hmask and
        // two-bit codes represent -4, so all weights are 128*d.
        q3.insert(q3.end(), b3.begin(), b3.end());
        Bytes b4(144, 0);
        b4[0] = d & 255;
        b4[1] = d >> 8;
        std::fill(b4.begin() + 4, b4.begin() + 16, 1);
        std::fill(b4.begin() + 16, b4.end(), 0x21);
        q4.insert(q4.end(), b4.begin(), b4.end());
        for (unsigned block = 0; block < 8; ++block) {
            append(q8, d, 2);
            for (int value = -16; value < 16; ++value)
                q8.push_back(std::uint8_t(value));
        }
    }
    f.write(0, {});
    f.write(
        1,
        {{"vector", 0, {4}, f32({1, -2, 3, -4})},
         {"q3", 11, {256, 2, 2}, q3},
         {"q4", 12, {256, 2, 2}, q4},
         {"q8", 8, {256, 2, 2}, q8}}
    );
    const std::atomic_bool cancel{false};
    GgufMetadata metadata(f.file(0).string(), cancel);
    check(
        metadata.tensor_count() == 0
        && metadata.string("general.architecture") == "muse-spark"
    );
    check(
        metadata.integer("split.count") == 2
        && metadata.number("muse-spark.temperature") == .5
    );
    check(metadata.boolean("muse-spark.expert_weights_norm"));
    check(
        metadata.booleans("muse-spark.attention_swa")
        == std::vector<bool>({true, false, true})
    );
    check(
        metadata.strings("tokenizer.ggml.tokens")
        == std::vector<std::string>({"a", "b"})
    );
    check(
        metadata.integers("tokenizer.ggml.token_type")
        == std::vector<std::int64_t>({1, 3})
    );
    fails([&] { metadata.integer("general.architecture"); }, "gguf_metadata_integer");
    fails([&] { metadata.string("missing"); }, "gguf_missing_metadata");
    GgufCheckpoint checkpoint(f.root.string(), cancel);
    check(checkpoint.tensor_count() == 4 && checkpoint.tensor("q3").bytes == 440);
    check(checkpoint.tensor("q3").shape == std::array<std::uint64_t, 4>{256, 2, 2, 1});
    const auto id0 = checkpoint.identity("q3", 0), id1 = checkpoint.identity("q3", 1);
    check(
        id0.payload_end == id1.payload_begin
        && id0.payload_end - id0.payload_begin == 220
    );
    std::array<float, 256> output{};
    checkpoint.read_rows("q3", 1, 1, output, cancel);
    for (auto value : output)
        check(value == 512);
    checkpoint.read_rows("q4", 1, 0, output, cancel);
    for (std::size_t i = 0; i < output.size(); ++i)
        check(output[i] == (i % 64 < 32 ? 3.f : 6.f));
    checkpoint.read_rows("q8", 0, 1, output, cancel);
    for (std::size_t i = 0; i < output.size(); ++i)
        check(output[i] == 2.f * (int(i % 32) - 16));
    for (const auto& [name, bytes] :
         std::array<std::pair<std::string_view, const Bytes*>, 3>{
             {{"q3", &q3}, {"q4", &q4}, {"q8", &q8}}
         }) {
        const auto row_bytes = bytes->size() / 4;
        std::vector<std::byte> packed(row_bytes * 2);
        checkpoint.read_packed_rows(name, 1, 0, packed, cancel);
        for (std::size_t i = 0; i < packed.size(); ++i)
            check(
                std::to_integer<std::uint8_t>(packed[i]) == (*bytes)[2 * row_bytes + i]
            );
        packed.resize(row_bytes);
        checkpoint.read_packed_rows(name, 0, 1, packed, cancel);
        for (std::size_t i = 0; i < packed.size(); ++i)
            check(std::to_integer<std::uint8_t>(packed[i]) == (*bytes)[row_bytes + i]);
        checkpoint.read_packed_rows(name, 0, 2, {}, cancel);
        fails(
            [&] { checkpoint.read_packed_rows(name, 2, 0, packed, cancel); },
            "gguf_row_range"
        );
        fails(
            [&] { checkpoint.read_packed_rows(name, 0, 2, packed, cancel); },
            "gguf_row_range"
        );
        fails(
            [&] { checkpoint.read_packed_rows(name, 0, SIZE_MAX, {}, cancel); },
            "gguf_row_range"
        );
        fails(
            [&] {
                checkpoint.read_packed_rows(
                    name, 0, 0, std::span(packed).first(row_bytes - 1), cancel
                );
            },
            "gguf_row_range"
        );
    }
    std::array<float, 4> vector{};
    checkpoint.read_vector("vector", vector, cancel);
    check(vector == std::array<float, 4>{1, -2, 3, -4});
    fails([&] { checkpoint.read_rows("q3", 2, 0, output, cancel); }, "gguf_row_range");
    fails([&] { checkpoint.read_rows("q3", 0, 2, output, cancel); }, "gguf_row_range");
    fails(
        [&] { checkpoint.read_rows("q3", 0, 0, std::span(output).first(255), cancel); },
        "gguf_row_range"
    );
    const std::atomic_bool cancelled{true};
    std::array<std::byte, 110> packed{};
    fails(
        [&] { checkpoint.read_packed_rows("q3", 0, 0, packed, cancelled); },
        "gguf_cancelled"
    );
    fails(
        [&] { checkpoint.read_packed_rows("vector", 0, 0, {}, cancel); },
        "gguf_row_range"
    );
    fails(
        [&] { checkpoint.read_rows("q3", 0, 0, output, cancelled); }, "gguf_cancelled"
    );
    fails([&] { GgufCheckpoint bad(f.root.string(), cancelled); }, "gguf_cancelled");
#ifdef _WIN32
    // Windows GgufCheckpoint opens with FILE_SHARE_READ, denying concurrent writers.
    check_sharing_denied(f.file(1));
#else
    std::ofstream(f.file(1), std::ios::app).put(0);
    fails([&] { checkpoint.check_unchanged(); }, "gguf_checkpoint_changed");
    fails(
        [&] { checkpoint.read_packed_rows("q3", 0, 0, packed, cancel); },
        "gguf_checkpoint_changed"
    );
#endif
}

void reader_batched_rows() {
    Fixture f;
    Bytes dense, quantized;
    for (unsigned expert = 0; expert < 2; ++expert) {
        for (unsigned row = 0; row < 260; ++row)
            for (unsigned column = 0; column < 1024; ++column)
                append(
                    dense,
                    std::bit_cast<std::uint32_t>(
                        float(expert * 1000 + row + column % 16)
                    ),
                    4
                );
        for (unsigned row = 0; row < 600; ++row) {
            Bytes block(110, 0);
            const auto scale =
                expert == 0 ? (row % 2 ? 0x4000 : 0x3c00) : (row % 2 ? 0x4400 : 0x4200);
            block[108] = scale & 255;
            block[109] = scale >> 8;
            for (unsigned i = 0; i < 16; ++i)
                quantized.insert(quantized.end(), block.begin(), block.end());
        }
    }
    f.write(0, {}, 2);
    f.write(
        1,
        {{"dense", 0, {1024, 260, 2}, dense},
         {"quantized", 11, {4096, 600, 2}, quantized}},
        2
    );
    const std::atomic_bool cancel{false};
    GgufCheckpoint checkpoint(f.root.string(), cancel);
    // Both selections cross a 1 MiB packed-read boundary and leave a partial
    // final batch. Values also distinguish the selected expert and first row.
    std::vector<float> dense_output(258 * 1024);
    checkpoint.read_rows("dense", 1, 1, dense_output, cancel);
    for (unsigned row = 0; row < 258; ++row)
        for (unsigned column = 0; column < 1024; ++column)
            check(dense_output[row * 1024 + column] == 1001.f + row + column % 16);
    const std::array<std::uint64_t, 3> dense_indices{259, 0, 128};
    std::vector<float> dense_indexed(dense_indices.size() * 1024);
    checkpoint.read_indexed_rows("dense", 1, dense_indices, dense_indexed, cancel);
    for (std::size_t k = 0; k < dense_indices.size(); ++k)
        for (unsigned column = 0; column < 1024; ++column)
            check(
                dense_indexed[k * 1024 + column]
                == 1000.f + static_cast<float>(dense_indices[k]) + column % 16
            );
    std::vector<float> quantized_output(598 * 4096);
    checkpoint.read_rows("quantized", 1, 1, quantized_output, cancel);
    for (unsigned row = 0; row < 598; ++row)
        for (unsigned column = 0; column < 4096; ++column)
            check(quantized_output[row * 4096 + column] == (row % 2 ? 384.f : 512.f));
    for (const auto& [name, bytes, row_bytes, rows] : std::array<
             std::tuple<std::string_view, const Bytes*, std::size_t, std::size_t>,
             2>{{{"dense", &dense, 4096, 260}, {"quantized", &quantized, 1760, 600}}}) {
        std::vector<std::byte> packed((rows - 2) * row_bytes);
        checkpoint.read_packed_rows(name, 1, 1, packed, cancel);
        const auto begin = (rows + 1) * row_bytes;
        for (std::size_t i = 0; i < packed.size(); ++i)
            check(std::to_integer<std::uint8_t>(packed[i]) == (*bytes)[begin + i]);
    }
    std::array<std::vector<std::byte>, 2> concurrent{
        std::vector<std::byte>(dense.size() / 2),
        std::vector<std::byte>(dense.size() / 2)
    };
    auto first = std::async(std::launch::async, [&] {
        checkpoint.read_packed_rows("dense", 0, 0, concurrent[0], cancel);
    });
    checkpoint.read_packed_rows("dense", 1, 0, concurrent[1], cancel);
    first.get();
    for (std::size_t expert = 0; expert < concurrent.size(); ++expert)
        for (std::size_t i = 0; i < concurrent[expert].size(); ++i)
            check(
                std::to_integer<std::uint8_t>(concurrent[expert][i])
                == dense[expert * concurrent[expert].size() + i]
            );
}

void metadata_failures() {
    Fixture f;
    const std::atomic_bool cancel{false};
    f.write(0, {}, 0);
    fails([&] { GgufCheckpoint bad(f.root.string(), cancel); }, "gguf_split_name");
    f.write(1, {{"vector", 0, {4}, f32({1, 2, 3, 4})}}, 1);
    fails([&] { GgufCheckpoint bad(f.root.string(), cancel); }, "gguf_split_metadata");
    f.write(0, {}, 1);
    f.write(1, {{"unsupported", 2, {4}, Bytes(18)}}, 1);
    fails([&] { GgufCheckpoint bad(f.root.string(), cancel); }, "gguf_tensor_type");
    f.write(1, {{"unaligned", 11, {255, 1}, Bytes(110)}}, 1);
    fails(
        [&] { GgufCheckpoint bad(f.root.string(), cancel); },
        "gguf_tensor_block_alignment"
    );
    f.write(1, {{"rank", 0, {1, 1, 1, 1, 1}, f32({1})}}, 1);
    fails([&] { GgufCheckpoint bad(f.root.string(), cancel); }, "gguf_tensor_rank");
    f.write(
        1,
        {{"vector", 0, {4}, f32({1, 2, 3, std::numeric_limits<float>::infinity()})}},
        1
    );
    // Metadata construction succeeds without interpreting any tensor payload.
    {
        GgufCheckpoint checkpoint(f.root.string(), cancel);
        std::array<float, 4> output{};
        fails(
            [&] { checkpoint.read_vector("vector", output, cancel); },
            "gguf_nonfinite_weight"
        );
    }
    // A corrupted tensor count is rejected before upstream allocations.
    {
        std::fstream out(f.file(0), std::ios::binary | std::ios::in | std::ios::out);
        out.seekp(8);
        const char bytes[8] = {-1, -1, -1, -1, -1, -1, -1, 127};
        out.write(bytes, 8);
    }
    fails([&] { GgufMetadata bad(f.file(0).string(), cancel); }, "gguf_header_count");
}

void single_file_tensors() {
    Fixture f;
    // Q6_K, IQ4_NL and BF16 rows; payload values are decoded by ggml.
    Bytes q6(210), iq4(18), bf16;
    q6[208] = 0x00;
    q6[209] = 0x3c;  // d = 1
    q6[192] = 2;     // scales for elements 0-15 and 64-79
    q6[196] = 2;
    q6[0] = 0x21;  // codes 1 and 2 before the -32 offset
    iq4[0] = 0x00;
    iq4[1] = 0x3c;
    for (float v : {1.f, -2.f})
        append(bf16, std::bit_cast<std::uint32_t>(v) >> 16, 2);
    f.write(
        0,
        {{"q6", 14, {256, 1}, q6},
         {"iq4", 20, {32, 1}, iq4},
         {"bf16", 30, {2, 1}, bf16},
         {"conv", 0, {2, 1, 2}, f32({1, 2, 3, 4})},
         {"patch", 0, {2, 2, 1, 1}, f32({5, 6, 7, 8})}},
        4,
        true
    );
    // Companion mmproj GGUF files are skipped on directory open and loaded directly.
    std::filesystem::copy_file(f.root / "model.gguf", f.root / "mmproj-vision.gguf");
    const std::atomic_bool cancel{false};
    GgufCheckpoint checkpoint(f.root.string(), cancel);
    check(checkpoint.tensor_count() == 5);
    check(checkpoint.has("muse-spark.hash_offsets") && !checkpoint.has("split.no"));
    const auto offsets = checkpoint.integers("muse-spark.hash_offsets");
    check(offsets.size() == 2 && offsets[1] == 300001275);
    std::array<float, 256> q6_row{};
    checkpoint.read_rows("q6", 0, 0, q6_row, cancel);
    check(q6_row[0] == 2.f * float(1 - 32) && q6_row[64] == 2.f * float(2 - 32));
    std::array<float, 32> iq4_row{};
    checkpoint.read_rows("iq4", 0, 0, iq4_row, cancel);
    check(iq4_row[0] == -127.f);
    std::array<float, 2> bf16_row{};
    checkpoint.read_rows("bf16", 0, 0, bf16_row, cancel);
    check(bf16_row[0] == 1.f && bf16_row[1] == -2.f);
    // Small F32 tensors of up to 4 dimensions are read whole.
    std::array<float, 4> conv{};
    checkpoint.read_vector("conv", conv, cancel);
    check(conv[0] == 1.f && conv[3] == 4.f);
    std::array<float, 4> patch{};
    checkpoint.read_vector("patch", patch, cancel);
    check(patch[0] == 5.f && patch[3] == 8.f);
    GgufCheckpoint direct((f.root / "mmproj-vision.gguf").string(), cancel);
    check(direct.tensor_count() == 5);
    std::array<float, 3> wrong{};
    fails([&] { checkpoint.read_vector("conv", wrong, cancel); }, "gguf_vector_shape");
}

void write_companion_shard(
    const std::filesystem::path& path,
    const std::vector<Tensor>& tensors,
    std::uint32_t stale_split_tensors = 882
) {
    Bytes b;
    append(b, 0x46554747, 4);
    append(b, 3, 4);
    append(b, tensors.size(), 8);
    append(b, 4, 8);
    auto integer = [&](std::string_view key, std::uint32_t value) {
        text(b, key);
        append(b, 4, 4);
        append(b, value, 4);
    };
    integer("split.no", 0);
    integer("split.count", 1);
    integer("split.tensors.count", stale_split_tensors);
    integer("general.alignment", 32);
    std::uint64_t offset = 0;
    for (const auto& t : tensors) {
        text(b, t.name);
        append(b, t.shape.size(), 4);
        for (auto d : t.shape)
            append(b, d, 8);
        append(b, t.type, 4);
        append(b, offset, 8);
        offset = (offset + t.data.size() + 31) / 32 * 32;
    }
    if (!tensors.empty())
        while (b.size() % 32)
            b.push_back(0);
    const auto begin = b.size();
    for (const auto& t : tensors) {
        b.insert(b.end(), t.data.begin(), t.data.end());
        while ((b.size() - begin) % 32)
            b.push_back(0);
    }
    write_bytes(path, b);
}

void companion_ple_and_q5k_f16() {
    // Construct Q5_K (type 13, 176B), F16 (type 1, 2B/elem), and companion
    // Q8_0 PLE table (128 cols x 5 rows, 136B/row) with distinct per-row values.
    Bytes q5(176, 0);
    q5[0] = 0x00;
    q5[1] = 0x3c;                                   // d = 1.0
    std::fill(q5.begin() + 4, q5.begin() + 16, 1);  // scales = 1, mins = 0/1
    for (unsigned i = 16; i < 48; ++i)
        q5[i] = 0xaa;  // +16 on odd groups
    for (unsigned i = 48; i < 176; ++i)
        q5[i] = 0x21;  // low=1 on even, 2 on odd -> 18 on odd with qh

    Bytes f16;
    append(f16, 0x3c00, 2);  // 1.0
    append(f16, 0xc000, 2);  // -2.0
    append(f16, 0x3800, 2);  // 0.5
    append(f16, 0xbc00, 2);  // -1.0

    Bytes ple_q8;
    for (unsigned row = 0; row < 5; ++row) {
        for (unsigned blk = 0; blk < 4; ++blk) {
            append(ple_q8, 0x3c00, 2);  // d = 1.0
            for (unsigned j = 0; j < 32; ++j)
                ple_q8.push_back(std::uint8_t(int(row * 10 + blk + 1)));
        }
    }

    const std::atomic_bool cancel{false};

    // Case 1: Split backbone (00001-of-00002.gguf declaring 3 total tensors) +
    // companion .gguf_file in the same directory supplying the 3rd tensor.
    {
        Fixture f;
        f.write(0, {{"q5", 13, {256, 1}, q5}, {"conv_f16", 1, {4, 1}, f16}}, 3);
        const auto companion_path = f.root / "model-engram-Q8_0.gguf_file";
        write_companion_shard(
            companion_path, {{"per_layer_token_embd.weight", 8, {128, 5}, ple_q8}}
        );

        GgufCheckpoint ckpt(f.root.string(), cancel);
        check(ckpt.tensor_count() == 3);
        check(ckpt.has_tensor("q5") && !ckpt.is_companion_tensor("q5"));
        check(ckpt.has_tensor("conv_f16") && !ckpt.is_companion_tensor("conv_f16"));
        check(
            ckpt.has_tensor("per_layer_token_embd.weight")
            && ckpt.is_companion_tensor("per_layer_token_embd.weight")
        );
        check(!ckpt.has_tensor("missing"));

        std::array<float, 256> q5_out{};
        ckpt.read_rows("q5", 0, 0, q5_out, cancel);
        check(q5_out[0] == 1.f && q5_out[32] == 18.f);

        std::array<float, 4> f16_out{};
        ckpt.read_rows("conv_f16", 0, 0, f16_out, cancel);
        check(
            f16_out[0] == 1.f && f16_out[1] == -2.f && f16_out[2] == 0.5f
            && f16_out[3] == -1.f
        );

        // Batched non-contiguous row gather on companion PLE table.
        const std::array<std::uint64_t, 3> indices{4, 1, 3};
        std::vector<float> gathered(indices.size() * 128);
        ckpt.read_indexed_rows(
            "per_layer_token_embd.weight", 0, indices, gathered, cancel
        );
        for (std::size_t k = 0; k < indices.size(); ++k) {
            for (std::size_t c = 0; c < 128; ++c) {
                const std::uint64_t expected_int = indices[k] * 10 + (c / 32) + 1;
                const float expected = static_cast<float>(expected_int);
                check(gathered[k * 128 + c] == expected);
            }
        }

        // Out-of-range index rejection.
        const std::array<std::uint64_t, 1> bad_idx{5};
        std::vector<float> bad_out(128);
        fails(
            [&] {
                ckpt.read_indexed_rows(
                    "per_layer_token_embd.weight", 0, bad_idx, bad_out, cancel
                );
            },
            "gguf_row_range"
        );

#ifdef _WIN32
        // Windows GgufCheckpoint opens with FILE_SHARE_READ, denying concurrent
        // writers.
        check_sharing_denied(companion_path);
#else
        // Companion file mutation is detected by check_unchanged and reads.
        std::ofstream(companion_path, std::ios::app).put(0);
        fails([&] { ckpt.check_unchanged(); }, "gguf_checkpoint_changed");
        fails(
            [&] {
                ckpt.read_indexed_rows(
                    "per_layer_token_embd.weight", 0, indices, gathered, cancel
                );
            },
            "gguf_checkpoint_changed"
        );
#endif
    }

    // Case 2: Auto-discovery inside engram/ subdirectory + direct file + explicit
    // companion_ple_path.
    {
        Fixture f;
        f.write(0, {{"q5", 13, {256, 1}, q5}}, 2);
        std::filesystem::create_directory(f.root / "engram");
        const auto sub_companion = f.root / "engram" / "model-engram-Q8_0.gguf_file";
        write_companion_shard(
            sub_companion, {{"per_layer_token_embd.weight", 8, {128, 5}, ple_q8}}
        );
        GgufCheckpoint via_dir(f.root.string(), cancel);
        check(
            via_dir.tensor_count() == 2
            && via_dir.is_companion_tensor("per_layer_token_embd.weight")
        );
        GgufCheckpoint via_explicit(f.file(0).string(), cancel, sub_companion.string());
        check(
            via_explicit.tensor_count() == 2
            && via_explicit.is_companion_tensor("per_layer_token_embd.weight")
        );
        std::array<float, 128> row2{};
        via_explicit.read_rows("per_layer_token_embd.weight", 0, 2, row2, cancel);
        check(row2[0] == 21.f && row2[96] == 24.f);

        // Duplicate companion shard in same directory is rejected.
        write_companion_shard(
            f.root / "engram" / "model-engram-IQ4_NL.gguf_file",
            {{"per_layer_token_embd.weight", 8, {128, 5}, ple_q8}}
        );
        fails(
            [&] { GgufCheckpoint dup(f.root.string(), cancel); }, "gguf_companion_count"
        );
    }

    // Case 3: Duplicate tensor name across backbone and companion is rejected.
    {
        Fixture f;
        f.write(0, {{"q5", 13, {256, 1}, q5}}, 1, true);
        const auto dup_companion = f.root / "ple-dup.gguf_file";
        write_companion_shard(dup_companion, {{"q5", 13, {256, 1}, q5}});
        fails(
            [&] { GgufCheckpoint dup(f.root.string(), cancel); },
            "gguf_duplicate_tensor"
        );
    }
}

void packed_f32_payload() {
    Fixture f;
    const auto bytes = f32({1, -2, std::numeric_limits<float>::infinity(), 4});
    f.write(0, {}, 1);
    f.write(1, {{"dense", 0, {2, 2}, bytes}}, 1);
    const std::atomic_bool cancel{false};
    GgufCheckpoint checkpoint(f.root.string(), cancel);
    std::array<std::byte, 16> packed{};
    checkpoint.read_packed_rows("dense", 0, 0, packed, cancel);
    for (std::size_t i = 0; i < packed.size(); ++i)
        check(std::to_integer<std::uint8_t>(packed[i]) == bytes[i]);
    std::array<float, 4> decoded{};
    fails(
        [&] { checkpoint.read_rows("dense", 0, 0, decoded, cancel); },
        "gguf_nonfinite_weight"
    );
}
}  // namespace

int main() {
    try {
        buffered_metadata_boundaries();
        zero_tensor_metadata_buffering();
        reader_rows();
        reader_batched_rows();
        packed_f32_payload();
        companion_ple_and_q5k_f16();
        single_file_tensors();
        metadata_failures();
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
