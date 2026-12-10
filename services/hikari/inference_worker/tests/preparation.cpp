#include "kadan/preparation.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <barrier>
#include <bit>
#include <cassert>
#include <cerrno>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <future>
#include <iostream>
#include <limits>
#include <memory>
#include <mutex>
#include <thread>
#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

#include "kadan/gguf_checkpoint.hpp"
#include "kadan/platform.hpp"
#include "kadan/worker_compute.hpp"

using namespace kadan::serving;

#ifdef _WIN32
namespace {
struct MetadataReads;
thread_local MetadataReads* metadata_reads = nullptr;

using ReadFileFn = BOOL(WINAPI*)(HANDLE, LPVOID, DWORD, LPDWORD, LPOVERLAPPED);
ReadFileFn original_read_file = nullptr;

BOOL WINAPI observed_read_file(
    HANDLE file,
    LPVOID buffer,
    DWORD bytes_to_read,
    LPDWORD bytes_read,
    LPOVERLAPPED overlapped
);

struct MetadataReads {
    std::size_t calls = 0;
    BY_HANDLE_FILE_INFORMATION source{};
    bool present = false;

    static void install_read_file_hook() {
        static std::once_flag once;
        std::call_once(once, [] {
            auto* base = reinterpret_cast<std::uint8_t*>(GetModuleHandleW(nullptr));
            assert(base != nullptr);
            auto* dos = reinterpret_cast<const IMAGE_DOS_HEADER*>(base);
            assert(dos->e_magic == IMAGE_DOS_SIGNATURE);
            auto* nt = reinterpret_cast<const IMAGE_NT_HEADERS*>(base + dos->e_lfanew);
            assert(nt->Signature == IMAGE_NT_SIGNATURE);
            const auto& dir =
                nt->OptionalHeader.DataDirectory[IMAGE_DIRECTORY_ENTRY_IMPORT];
            assert(dir.VirtualAddress != 0);
            auto* desc = reinterpret_cast<const IMAGE_IMPORT_DESCRIPTOR*>(
                base + dir.VirtualAddress
            );
            std::size_t patched = 0;
            for (; desc->Name != 0; ++desc) {
                auto* lookup = reinterpret_cast<const IMAGE_THUNK_DATA*>(
                    base
                    + (desc->OriginalFirstThunk ? desc->OriginalFirstThunk
                                                : desc->FirstThunk)
                );
                auto* iat =
                    reinterpret_cast<IMAGE_THUNK_DATA*>(base + desc->FirstThunk);
                for (; lookup->u1.AddressOfData != 0; ++lookup, ++iat) {
                    if (IMAGE_SNAP_BY_ORDINAL(lookup->u1.Ordinal))
                        continue;
                    auto* by_name = reinterpret_cast<const IMAGE_IMPORT_BY_NAME*>(
                        base + lookup->u1.AddressOfData
                    );
                    if (std::strcmp(by_name->Name, "ReadFile") != 0)
                        continue;
                    DWORD old_protect = 0;
                    assert(VirtualProtect(
                        &iat->u1.Function,
                        sizeof(iat->u1.Function),
                        PAGE_READWRITE,
                        &old_protect
                    ));
                    if (original_read_file == nullptr)
                        original_read_file =
                            reinterpret_cast<ReadFileFn>(iat->u1.Function);
                    iat->u1.Function = reinterpret_cast<ULONG_PTR>(&observed_read_file);
                    DWORD ignored = 0;
                    assert(VirtualProtect(
                        &iat->u1.Function,
                        sizeof(iat->u1.Function),
                        old_protect,
                        &ignored
                    ));
                    ++patched;
                }
            }
            assert(patched > 0 && original_read_file != nullptr);
        });
    }

    explicit MetadataReads(const fs::path& path) {
        install_read_file_hook();
        const HANDLE handle = CreateFileW(
            path.c_str(),
            FILE_READ_ATTRIBUTES,
            FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
            nullptr,
            OPEN_EXISTING,
            FILE_ATTRIBUTE_NORMAL,
            nullptr
        );
        if (handle != INVALID_HANDLE_VALUE) {
            present = GetFileInformationByHandle(handle, &source) != 0;
            CloseHandle(handle);
        }
        assert(!metadata_reads);
        metadata_reads = this;
    }

    ~MetadataReads() {
        metadata_reads = nullptr;
    }
};

BOOL WINAPI observed_read_file(
    HANDLE file,
    LPVOID buffer,
    DWORD bytes_to_read,
    LPDWORD bytes_read,
    LPOVERLAPPED overlapped
) {
    if (metadata_reads && metadata_reads->present) {
        const DWORD saved_error = GetLastError();
        BY_HANDLE_FILE_INFORMATION info{};
        if (GetFileInformationByHandle(file, &info)
            && info.dwVolumeSerialNumber == metadata_reads->source.dwVolumeSerialNumber
            && info.nFileIndexHigh == metadata_reads->source.nFileIndexHigh
            && info.nFileIndexLow == metadata_reads->source.nFileIndexLow)
            ++metadata_reads->calls;
        SetLastError(saved_error);
    }
    return original_read_file(file, buffer, bytes_to_read, bytes_read, overlapped);
}
}  // namespace
#else
namespace {
struct MetadataReads;
thread_local MetadataReads* metadata_reads = nullptr;

struct MetadataReads {
    std::size_t calls = 0;
    struct stat source{};
    bool present;

    explicit MetadataReads(const fs::path& path)
        : present(::stat(path.c_str(), &source) == 0) {
        assert(!metadata_reads);
        metadata_reads = this;
    }

    ~MetadataReads() {
        metadata_reads = nullptr;
    }
};
}  // namespace

#ifdef __APPLE__
#include <dlfcn.h>

extern "C" ssize_t pread(int fd, void* output, size_t count, off_t offset) {
    static auto real_pread = reinterpret_cast<ssize_t (*)(int, void*, size_t, off_t)>(
        dlsym(RTLD_NEXT, "pread")
    );
    if (metadata_reads && metadata_reads->present) {
        const auto saved_errno = errno;
        struct stat file{};
        if (::fstat(fd, &file) == 0 && file.st_dev == metadata_reads->source.st_dev
            && file.st_ino == metadata_reads->source.st_ino)
            ++metadata_reads->calls;
        errno = saved_errno;
    }
    return real_pread(fd, output, count, offset);
}
#else
extern "C" ssize_t original_pread(int, void*, size_t, off_t) asm("__real_pread");
extern "C" ssize_t observed_pread(int, void*, size_t, off_t) asm("__wrap_pread");

extern "C" ssize_t observed_pread(int fd, void* output, size_t count, off_t offset) {
    if (metadata_reads && metadata_reads->present) {
        const auto saved_errno = errno;
        struct stat file{};
        if (::fstat(fd, &file) == 0 && file.st_dev == metadata_reads->source.st_dev
            && file.st_ino == metadata_reads->source.st_ino)
            ++metadata_reads->calls;
        errno = saved_errno;
    }
    return original_pread(fd, output, count, offset);
}
#endif
#endif

namespace {
const std::atomic_bool running{false};

void set_env(const char* name, const char* value) {
#ifdef _WIN32
    assert(_putenv_s(name, value) == 0);
#else
    assert(setenv(name, value, 1) == 0);
#endif
}

void unset_env(const char* name) {
#ifdef _WIN32
    assert(_putenv_s(name, "") == 0);
#else
    assert(unsetenv(name) == 0);
#endif
}

#ifdef _WIN32
bool symlinks_required() {
    const char* value = std::getenv("KADAN_REQUIRE_SYMLINKS");
    return value != nullptr && std::string_view(value) == "1";
}
#endif

bool try_create_symlink(const fs::path& target, const fs::path& link) {
#ifdef _WIN32
    std::error_code ec;
    fs::create_symlink(target, link, ec);
    if (!ec)
        return true;
    assert(!symlinks_required() && ec.value() == ERROR_PRIVILEGE_NOT_HELD);
    return false;
#else
    fs::create_symlink(target, link);
    return true;
#endif
}

bool try_create_directory_symlink(const fs::path& target, const fs::path& link) {
#ifdef _WIN32
    std::error_code ec;
    fs::create_directory_symlink(target, link, ec);
    if (!ec)
        return true;
    assert(!symlinks_required() && ec.value() == ERROR_PRIVILEGE_NOT_HELD);
    return false;
#else
    fs::create_directory_symlink(target, link);
    return true;
#endif
}

struct Directory {
    fs::path path;

    Directory() {
        static std::atomic<std::uint64_t> counter{0};
        path =
            fs::temp_directory_path()
            / ("kadan-preparation-unit-" + std::to_string(kadan::platform::process_id())
               + "-" + std::to_string(counter.fetch_add(1, std::memory_order_relaxed)));
        fs::remove_all(path);
        fs::create_directories(path);
    }

    ~Directory() {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
};

void bytes(const fs::path& path, std::string_view value) {
    fs::create_directories(path.parent_path());
    std::ofstream out(path, std::ios::binary);
    out.write(value.data(), value.size());
    assert(out.good());
}

void rejects(const std::function<void()>& action) {
    bool failed = false;
    try {
        action();
    } catch (const std::exception&) {
        failed = true;
    }
    assert(failed);
}

Json entry(const std::string& id, const Json& manifest) {
    Json required = Json::array();
    for (const auto& item : manifest)
        required.push_back(item.at("name"));
    return {
        {"id", id},
        {"revision", "revision"},
        {"repo_id", "test/model"},
        {"kind", (id == "small" || id.starts_with("inkling-")) ? "llm" : "image"},
        {"layout", "composite"},
        {"inference_available", true},
        {"required_files", required},
        {"manifest", manifest}
    };
}

Json local_manifest(
    const fs::path& directory, const std::map<std::string, std::string>& content
) {
    Json manifest = Json::array();
    for (const auto& [name, value] : content) {
        bytes(directory / name, value);
        manifest.push_back(
            {{"name", name},
             {"size", value.size()},
             {"digest", file_digest(directory / name, running)},
             {"algorithm", "sha256"},
             {"url", "https://unit.invalid/" + name}}
        );
    }
    return manifest;
}

void catalog(const fs::path& data, const Json& models) {
    fs::create_directories(data);
    write_document(
        data / "catalog.json", {{"models", models}, {"assets", Json::array()}}
    );
}

InferenceRequest request(
    const std::string& id, const Json& body, const std::string& operation = "generate"
) {
    auto result = parse_request(
        {{"id", std::string(32, 'a')},
         {"command", "submit"},
         {"operation", operation},
         {"input", body}}
    );
    result.id = id;
    return result;
}

void runtime_weight_requirement_units() {
    Directory tmp;
    const auto data = tmp.path / "data", root = tmp.path / "models";
    auto asr = entry("qwen3-asr-1.7b", Json::array());
    asr["kind"] = "transcription";
    asr["estimated_bytes"] = kadan::Bytes(0);
    constexpr kadan::Bytes gib = 1024ULL * 1024 * 1024;
    constexpr kadan::Bytes floor = kadan::kMediaDeviceHeadroom;
    constexpr kadan::Bytes runtime_bytes = 4703051961ULL;
    unsigned transfers = 0;
    auto fetch = [&](
                     const auto&, const auto&, const auto&, bool, std::uint64_t
                 ) -> std::int64_t {
        ++transfers;
        throw RequestError("Memory requirements must not transfer a checkpoint");
    };
    assert(!CatalogEntry::parse(asr).runtime_weight_bytes);
    for (const Json& invalid :
         {Json(), Json(false), Json(0u), Json(-1), Json(1.5), Json("10")}) {
        auto bad = asr;
        bad["runtime_weight_bytes"] = invalid;
        rejects([&] { CatalogEntry::parse(bad); });
    }
    asr["runtime_weight_bytes"] = runtime_bytes;
    assert(CatalogEntry::parse(asr).runtime_weight_bytes == runtime_bytes);
    catalog(data, Json::array({asr}));
    ModelStore declared(root, data, fetch);
    const auto need =
        worker_requirement(kadan::Workload::speech, "qwen3-asr-1.7b", declared);
    assert(need["minimum"] == Json::array({gib, floor}));
    assert(need["preferred"] == Json::array({gib, floor + runtime_bytes}));
    assert(need["device_floor"] == floor);
    assert(worker_requirement(kadan::Workload::speech, std::nullopt, declared) == need);
    const auto status = declared.status().at("models").at(0);
    assert(status["status"] == "not_downloaded" && status["estimated_bytes"] == 0);
    assert(!status.contains("runtime_weight_bytes"));
    assert(!fs::exists(root) && transfers == 0);

    // Download estimates still control host policy and undeclared checkpoints.
    asr["estimated_bytes"] = kadan::Bytes(123);
    catalog(data, Json::array({asr}));
    ModelStore host(root, data, fetch);
    const auto host_need =
        worker_requirement(kadan::Workload::speech, "qwen3-asr-1.7b", host);
    assert(host_need["preferred"] == Json::array({gib + 123, floor + runtime_bytes}));
    asr.erase("runtime_weight_bytes");
    catalog(data, Json::array({asr}));
    ModelStore legacy(root, data, fetch);
    assert(
        worker_requirement(
            kadan::Workload::speech, "qwen3-asr-1.7b", legacy
        )["preferred"]
        == Json::array({gib + 123, floor + 123})
    );

    const auto maximum = std::numeric_limits<kadan::Bytes>::max();
    asr["runtime_weight_bytes"] = maximum - floor;
    catalog(data, Json::array({asr}));
    ModelStore boundary(root, data, fetch);
    assert(
        worker_requirement(
            kadan::Workload::speech, "qwen3-asr-1.7b", boundary
        )["preferred"][1]
        == maximum
    );
    for (const auto too_large : {maximum - floor + 1, maximum}) {
        asr["runtime_weight_bytes"] = too_large;
        catalog(data, Json::array({asr}));
        ModelStore overflow(root, data, fetch);
        rejects([&] {
            worker_requirement(kadan::Workload::speech, "qwen3-asr-1.7b", overflow);
        });
    }
    asr["runtime_weight_bytes"] = runtime_bytes;
    asr["estimated_bytes"] = maximum;
    catalog(data, Json::array({asr}));
    ModelStore host_overflow(root, data, fetch);
    rejects([&] {
        worker_requirement(kadan::Workload::speech, "qwen3-asr-1.7b", host_overflow);
    });

    auto image = entry("flux.2-klein-4b", Json::array());
    image["estimated_bytes"] = kadan::Bytes(123);
    image["runtime_weight_bytes"] = runtime_bytes;
    catalog(data, Json::array({image}));
    ModelStore unchanged(root, data, fetch);
    const auto image_need =
        worker_requirement(kadan::Workload::image, std::nullopt, unchanged);
    assert(image_need["minimum"] == Json::array({4 * gib, floor}));
    assert(image_need["preferred"] == Json::array({4 * gib + 2 * 123, floor + 123}));
    image["estimated_bytes"] = maximum / 2;
    catalog(data, Json::array({image}));
    ModelStore image_overflow(root, data, fetch);
    rejects([&] {
        worker_requirement(kadan::Workload::image, std::nullopt, image_overflow);
    });
    assert(!fs::exists(root) && transfers == 0);
}

void completed_checkpoint_size_units() {
    for (const std::string layout :
         {"composite", "components", "single_file", "gguf"}) {
        Directory tmp;
        const auto data = tmp.path / "data", root = tmp.path / "models";
        const auto content =
            layout == "single_file"
                ? std::map<std::string, std::string>{{"test.pt", "metadata-only"}}
            : layout == "gguf"
                ? std::map<std::string, std::string>{{"model.gguf", "metadata-only"}}
                : std::map<std::string, std::string>{
                      {"config.json", "{}"}, {"model.safetensors", "local-bytes"}
                  };
        const auto files = local_manifest(tmp.path / "source", content);
        auto model = entry("test", files);
        model["layout"] = layout;
        model["estimated_bytes"] = layout == "components" ? 0 : 999;
        if (layout == "single_file") {
            model["revision"] = files[0].at("digest");
            model["asset_name"] = "test.pt";
            model["asset_url"] = "https://unit.invalid/test.pt";
        } else if (layout == "gguf") {
            model["kind"] = "llm";
            model["asset_name"] = "model.gguf";
        } else if (layout == "components") {
            model["component_paths"] = Json::array({"."});
            model["weight_paths"] = Json::array({""});
        }
        catalog(data, Json::array({model}));
        const auto checkpoint = root / ("test-" + model["revision"].get<std::string>());
        std::uint64_t total = 0;
        for (const auto& [name, value] : content) {
            bytes(checkpoint / name, value);
            total += value.size();
        }
        // Neither derived assets nor the completion marker are downloaded artifacts.
        bytes(checkpoint / "derived.cache", "unrelated-derived-bytes");
        if (layout == "gguf")
            bytes(checkpoint / "config.json", "{}");
        const Json marker{{"revision", model["revision"]}, {"files", files}};
        write_document(checkpoint / "complete.json", marker);
        unsigned transfers = 0;
        const auto fetch = [&](const auto&,
                               const auto&,
                               const auto&,
                               bool,
                               std::uint64_t) -> std::int64_t {
            ++transfers;
            throw RequestError("Status must not transfer checkpoint data");
        };
        ModelStore store(root, data, fetch);
        const auto status = store.status().at("models").at(0);
        assert(store.complete(store.entry("test")));
        assert(status.at("status") == "complete");
        assert(status.at("downloaded_bytes") == total);
        assert(status.at("total_bytes") == total);
        assert(status.at("estimated_bytes") == model["estimated_bytes"]);
        ModelStore reopened(root, data, fetch);
        assert(reopened.status().at("models").at(0) == status);

        const auto first = checkpoint / files[0].at("name").get<std::string>();
        for (const std::string invalid :
             {"revision",
              "size",
              "missing-file",
              "missing-marker",
              "symlink",
              "manifest"}) {
            write_document(checkpoint / "complete.json", marker);
            if (invalid == "revision") {
                auto changed = marker;
                changed["revision"] = "wrong-revision";
                write_document(checkpoint / "complete.json", changed);
            } else if (invalid == "size")
                bytes(first, "");
            else if (invalid == "missing-file")
                fs::remove(first);
            else if (invalid == "missing-marker")
                fs::remove(checkpoint / "complete.json");
            else if (invalid == "symlink") {
                fs::remove(first);
                if (!try_create_symlink(
                        tmp.path / "source" / first.filename(), first
                    )) {
                    bytes(first, content.at(first.filename().string()));
                    continue;
                }
            } else {
                auto changed = marker;
                if (layout == "composite" || layout == "gguf"
                    || layout == "single_file")
                    changed["files"][0]["digest"] = std::string(64, 'a');
                else
                    changed["files"][0]["name"] = "../outside";
                write_document(checkpoint / "complete.json", changed);
            }
            assert(!store.complete(store.entry("test")));
            const auto incomplete = store.status().at("models").at(0);
            assert(incomplete.at("status") == "not_downloaded");
            assert(incomplete.at("downloaded_bytes") == 0);
            assert(incomplete.at("total_bytes") == 0);
            fs::remove(first);
            bytes(first, content.at(first.filename().string()));
        }
        write_document(checkpoint / "complete.json", marker);
        fs::rename(checkpoint, tmp.path / "relocated");
        if (try_create_directory_symlink(tmp.path / "relocated", checkpoint)) {
            assert(!store.complete(store.entry("test")));
            const auto linked = store.status().at("models").at(0);
            assert(linked.at("status") == "not_downloaded");
            assert(linked.at("downloaded_bytes") == 0);
            assert(linked.at("total_bytes") == 0);
        }
        assert(transfers == 0);
    }
}

void pinned_catalog_units() {
    Directory tmp;
    const auto retired = tmp.path / "laya-retired-revision";
    const auto retained = retired / "model.safetensors";
    bytes(retained, "existing-owner-model-data");
    write_document(retired / "complete.json", {{"revision", "retired-revision"}});
    ModelStore store(tmp.path, worker_data_directory());
    const auto status = store.status();
    for (const auto& model : status.at("models"))
        assert(model.at("id") != "laya");
    rejects([&] { store.entry("laya"); });
    ModelStore reopened(tmp.path, worker_data_directory());
    assert(reopened.status() == status);
    assert(read_bytes(retained, 32) == "existing-owner-model-data");
    assert(
        read_document(retired / "complete.json").at("revision") == "retired-revision"
    );
    write_document(tmp.path / "tier.json", {{"tier", "obsolete"}});
    assert(
        worker_requirement(kadan::Workload::speech, std::nullopt, store)["model"]
        == "qwen3-asr-1.7b"
    );
    assert(
        worker_requirement(kadan::Workload::tts, std::nullopt, store)["model"]
        == "qwen-tts-1.7b-custom"
    );
    rejects([&] { worker_requirement(kadan::Workload::speech, "unknown", store); });
    assert(read_document(tmp.path / "tier.json").at("tier") == "obsolete");
    const auto speech_need =
        worker_requirement(kadan::Workload::speech, "qwen3-asr-1.7b", store);
    assert(speech_need["minimum"][1] == speech_need["device_floor"]);
    const auto& asr = store.entry("qwen3-asr-1.7b");
    assert(asr.repo_id == "Qwen/Qwen3-ASR-1.7B" && asr.kind == "transcription");
    assert(asr.license == "apache-2.0");
    assert(asr.revision == "7278e1e70fe206f11671096ffdd38061171dd6e5");
    store.validate_files(asr, asr.manifest);
    const auto& speech = store.entry("qwen-tts-1.7b-custom");
    Json files = Json::array();
    for (const auto& name : speech.required_files) {
        assert(store.allowed(name, speech));
        files.push_back(
            {{"name", name},
             {"size", std::uint64_t(1)},
             {"digest", std::string(64, 'a')},
             {"algorithm", "sha256"}}
        );
    }
    store.validate_files(speech, parse_manifest(files));
    for (const auto* missing :
         {"model.safetensors", "speech_tokenizer/model.safetensors"}) {
        Json incomplete = Json::array();
        for (const auto& file : files)
            if (file.at("name") != missing)
                incomplete.push_back(file);
        rejects([&] { store.validate_files(speech, parse_manifest(incomplete)); });
    }
    for (const auto* model : {"inkling-2-mini-iq4-nl", "qwen-tts-1.7b-custom"})
        for (const auto* path :
             {"../config.json", "/config.json", "model.py", "speech_tokenizer/run.py"})
            assert(!store.allowed(path, store.entry(model)));
}

void shared_settings_units() {
    Directory tmp;
    const auto shared_root = tmp.path / fs::path(u8"shared-\u00e9-\u65e5\u672c");
    fs::create_directories(shared_root);
    ModelStore store(shared_root, worker_data_directory());
    const std::array<std::string, 2> models{
        "inkling-2-mini-iq4-nl", "inkling-2-mini-q8-0"
    };
#ifdef _WIN32
    static std::atomic<std::uint64_t> event_seq{0};
    const auto seq = event_seq.fetch_add(1, std::memory_order_relaxed);
    std::wstring exe_path(MAX_PATH, L'\0');
    for (;;) {
        const DWORD len = GetModuleFileNameW(
            nullptr, exe_path.data(), static_cast<DWORD>(exe_path.size())
        );
        assert(len > 0);
        if (len < exe_path.size()) {
            exe_path.resize(len);
            break;
        }
        assert(exe_path.size() < 32768);
        exe_path.resize(exe_path.size() * 2);
    }
    const std::wstring prefix = L"Local\\kadan-prep-shared-"
                                + std::to_wstring(GetCurrentProcessId()) + L"-"
                                + std::to_wstring(seq);
    const std::wstring start_name = prefix + L"-start";
    const HANDLE start_event = CreateEventW(nullptr, TRUE, FALSE, start_name.c_str());
    assert(start_event != nullptr);
    std::array<HANDLE, 2> ready_events{nullptr, nullptr};
    std::vector<HANDLE> children;
    for (std::size_t index = 0; index < models.size(); ++index) {
        const std::wstring ready_name = prefix + L"-ready-" + std::to_wstring(index);
        ready_events[index] = CreateEventW(nullptr, TRUE, FALSE, ready_name.c_str());
        assert(ready_events[index] != nullptr);
        const std::wstring model_w(models[index].begin(), models[index].end());
        std::wstring cmd = L"\"" + exe_path + L"\" --shared-settings-worker \""
                           + shared_root.wstring() + L"\" " + model_w + L" "
                           + std::to_wstring(index) + L" " + ready_name + L" "
                           + start_name;
        STARTUPINFOW si{};
        si.cb = sizeof(si);
        PROCESS_INFORMATION pi{};
        assert(CreateProcessW(
            exe_path.c_str(),
            cmd.data(),
            nullptr,
            nullptr,
            FALSE,
            0,
            nullptr,
            nullptr,
            &si,
            &pi
        ));
        CloseHandle(pi.hThread);
        children.push_back(pi.hProcess);
    }
    assert(
        WaitForMultipleObjects(
            static_cast<DWORD>(ready_events.size()), ready_events.data(), TRUE, 30000
        )
        == WAIT_OBJECT_0
    );
    assert(SetEvent(start_event));
    bool succeeded = true;
    for (const HANDLE child : children) {
        const DWORD waited = WaitForSingleObject(child, 30000);
        DWORD exit_code = 1;
        succeeded &= waited == WAIT_OBJECT_0 && GetExitCodeProcess(child, &exit_code)
                     && exit_code == 0;
        CloseHandle(child);
    }
    for (const HANDLE ev : ready_events)
        CloseHandle(ev);
    CloseHandle(start_event);
    assert(succeeded);
#else
    int start[2];
    assert(pipe(start) == 0);
    std::vector<pid_t> children;
    for (std::size_t index = 0; index < models.size(); ++index) {
        const auto child = fork();
        assert(child >= 0);
        if (child == 0) {
            close(start[1]);
            char signal = 0;
            if (read(start[0], &signal, 1) != 1)
                _exit(1);
            close(start[0]);
            try {
                ModelStore worker(shared_root, worker_data_directory());
                const auto& model = models[index];
                for (int repeat = 0; repeat < 10; ++repeat) {
                    worker.set_context(model, 4096 + index);
                }
                _exit(0);
            } catch (const std::exception&) {
                _exit(1);
            }
        }
        children.push_back(child);
    }
    close(start[0]);
    assert(write(start[1], "xx", models.size()) == ssize_t(models.size()));
    close(start[1]);
    bool succeeded = true;
    for (const auto child : children) {
        int status = 0;
        const auto waited = waitpid(child, &status, 0);
        succeeded &= waited == child && WIFEXITED(status) && WEXITSTATUS(status) == 0;
    }
    assert(succeeded);
#endif
    for (std::size_t index = 0; index < models.size(); ++index) {
        const auto& model = models[index];
        assert(store.context(model) == 4096 + index);
    }
}

void transcription_response_units() {
    auto transcription = request("asr", {{"feature", "stt"}, {"audio", "unused"}});
    transcription.model = "qwen3-asr-1.7b";
    const auto result =
        present_transcription(transcription, "Hello, world.", "English");
    assert(result.at("text") == "Hello, world.");
    assert(result.at("language") == "English");
    assert(result.at("model") == "qwen3-asr-1.7b");
    const auto unknown_lang = present_transcription(transcription, "", std::nullopt);
    assert(unknown_lang.at("language").is_null());
}

void checkpoint_catalog_units() {
    Directory tmp;
    unsigned transfers = 0;
    ModelStore store(
        tmp.path,
        worker_data_directory(),
        [&](const auto&, const auto&, const auto&, bool, std::uint64_t)
            -> std::int64_t {
            ++transfers;
            throw RequestError("Unexpected checkpoint transfer");
        }
    );
    const auto& klein = store.entry("flux.2-klein-4b");
    assert(klein.kind == "image" && klein.inference_available);
    assert(klein.repo_id == "black-forest-labs/FLUX.2-klein-4B");
    assert(klein.revision == "e7b7dc27f91deacad38e78976d1f2b499d76a294");
    assert(klein.license == "apache-2.0" && !klein.license_notice);
    assert(
        klein.license_url
        == "https://huggingface.co/" + klein.repo_id + "/blob/" + klein.revision
               + "/LICENSE.md"
    );
    assert(store.allowed("text_encoder/model-00001-of-00002.safetensors", klein));
    assert(store.allowed("tokenizer/tokenizer.json", klein));
    assert(!store.allowed("tokenizer/run.py", klein));
    assert(
        std::find(
            klein.required_files.begin(),
            klein.required_files.end(),
            "text_encoder/model.safetensors.index.json"
        )
        != klein.required_files.end()
    );
    // Inkling 2 Mini standard Apache 2.0 checkpoints (GGUF + mmproj + official
    // Thinking Machines DSpark mtp.safetensors).
    for (const auto* id : {"inkling-2-mini-iq4-nl", "inkling-2-mini-q8-0"}) {
        const auto& model = store.entry(id);
        assert(
            model.kind == "llm" && model.layout == "gguf" && model.inference_available
        );
        assert(model.license == "apache-2.0");
        assert(model.manifest.size() == 3);
        assert(model.manifest[0].name == model.asset_name);
        assert(model.manifest[1].name.starts_with("mmproj-"));
        assert(model.manifest[2].name == "mtp.safetensors");
        assert(model.manifest[2].size == 635801416ULL);
        assert(
            model.manifest[2].digest
            == "7c3b651317f01f73bcf4e1dceba66ef8b7e1a1eac6bc171e882e690a4b10a1d2"
        );
        assert(
            model.manifest[2].url
            == "https://huggingface.co/thinkingmachines/Inkling-2-Mini/resolve/"
               "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9/mtp.safetensors"
        );
        store.validate_files(model, model.manifest);
        std::uint64_t bytes = 0;
        for (const auto& file : model.manifest) {
            bytes += file.size;
            if (file.name != "mtp.safetensors") {
                assert(file.url.starts_with(
                    "https://huggingface.co/" + model.repo_id + "/resolve/"
                ));
            }
        }
        assert(bytes == model.estimated_bytes);
        assert(store.allowed("mtp.safetensors", model));
        assert(!store.allowed("config.json", model));
        assert(!store.allowed("model.safetensors", model));
    }
    // Qwen 4 35B-A3B: 6 pinned Apache 2.0 GGUF + Engram + mmproj manifests.
    for (const auto& [id, expected_bytes] :
         std::vector<std::pair<const char*, std::uint64_t>>{
             {"qwen4-35b-q2-engram-q4", 26443156000ULL},
             {"qwen4-35b-q2-engram-q8", 36683385376ULL},
             {"qwen4-35b-q4-engram-q4", 37142186528ULL},
             {"qwen4-35b-q4-engram-q8", 47382415904ULL},
             {"qwen4-35b-q8-engram-q4", 52953250336ULL},
             {"qwen4-35b-q8-engram-q8", 63193479712ULL}
         }) {
        const auto& model = store.entry(id);
        assert(
            model.kind == "llm" && model.layout == "gguf" && model.inference_available
        );
        assert(model.repo_id == "unsloth/Qwen4-35B-A3B-GGUF");
        assert(model.revision == "3260a77d6f04ad2a5b227b1915b6a1d148140fad");
        assert(model.license == "apache-2.0");
        assert(
            model.license_url
            == "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/blob/"
                   + model.revision + "/LICENSE"
        );
        assert(model.manifest.size() == 3);
        assert(model.manifest[0].name == model.asset_name);
        assert(model.manifest[1].name.ends_with(".gguf_file"));
        assert(model.manifest[2].name == "mmproj-BF16.gguf");
        store.validate_files(model, model.manifest);
        std::uint64_t bytes = 0;
        for (const auto& file : model.manifest) {
            bytes += file.size;
            assert(file.algorithm == "sha256");
            assert(file.url.starts_with(
                "https://huggingface.co/" + model.repo_id + "/resolve/" + model.revision
                + "/"
            ));
        }
        assert(bytes == expected_bytes && bytes == model.estimated_bytes);
        assert(store.remaining_download_bytes(id) == expected_bytes);
        assert(!store.allowed("config.json", model));
    }
    for (const auto* removed :
         {"small",
          "gpt-oss-20b",
          "medium",
          "large",
          "muse-spark-open-q3-xl",
          "qwen-image-2.1",
          "qwen-image-2.1-turbo",
          "qwen3.6-35b-a3b-q4-k-m",
          "qwen3.8-flash-next-ud-iq3-xxs",
          "qwen3.8-flash-next-q3-k-xl"})
        rejects([&] { store.entry(removed); });
    assert(!store.status().contains("tiers"));
    assert(!store.status().contains("selected_tier"));
    assert(transfers == 0);
    unset_env("HIKARI_LLM_QUANT");
    unset_env("HIKARI_LLM_CONTEXT_LIMIT");
    assert(store.selected_llm_id() == "inkling-2-mini-iq4-nl");
    assert(store.default_llm_context() == 65536);
    assert(store.status().at("selected_model_id") == "inkling-2-mini-iq4-nl");
    set_env("HIKARI_LLM_QUANT", "Q8_0");
    set_env("HIKARI_LLM_CONTEXT_LIMIT", "131072");
    assert(store.selected_llm_id() == "inkling-2-mini-q8-0");
    assert(store.default_llm_context() == 131072);
    assert(store.status().at("selected_model_id") == "inkling-2-mini-q8-0");
    set_env("HIKARI_LLM_QUANT", "invalid");
    rejects([&] { (void)store.selected_llm_id(); });
    set_env("HIKARI_LLM_CONTEXT_LIMIT", "1024");
    rejects([&] { (void)store.default_llm_context(); });
    unset_env("HIKARI_LLM_QUANT");
    unset_env("HIKARI_LLM_CONTEXT_LIMIT");
}

void manifest_model_units() {
    const Json source = {
        {"name", "config.json"},
        {"size", std::uint64_t(2)},
        {"digest", std::string(64, 'a')},
        {"algorithm", "sha256"},
        {"url", "https://unit.invalid/config.json"}
    };
    const auto file = ManifestFile::parse(source);
    assert(Json(file) == source);
    for (const auto& replacement : {Json(-1), Json(1.5), Json("2")}) {
        auto invalid = source;
        invalid["size"] = replacement;
        rejects([&] { ManifestFile::parse(invalid); });
    }
    auto invalid = source;
    invalid["digest"] = "invalid";
    rejects([&] { ManifestFile::parse(invalid); });
    invalid = source;
    invalid["name"] = "../config.json";
    rejects([&] { ManifestFile::parse(invalid); });
    auto model = entry("test", Json::array({source}));
    model["layout"] = "unknown";
    rejects([&] { CatalogEntry::parse(model); });
    model["layout"] = "composite";
    model["id"] = "../test";
    rejects([&] { CatalogEntry::parse(model); });
}

void codec_units() {
    assert(base64_encode("hello") == "aGVsbG8=");
    assert(base64_decode("aGVsbG8=") == "hello");
    assert(
        base64_decode(base64_encode(std::string("\0\xff", 2)))
        == std::string("\0\xff", 2)
    );
    for (const auto* invalid : {"a", "=AAA", "AA=A", "AA!A", "===="})
        rejects([&] { base64_decode(invalid); });
    std::string wav = "RIFF";
    auto put = [&](std::uint32_t value, unsigned n) {
        for (unsigned i = 0; i < n; ++i)
            wav += char(value >> (8 * i));
    };
    put(40, 4);
    wav += "WAVEfmt ";
    put(16, 4);
    put(1, 2);
    put(1, 2);
    put(16000, 4);
    put(32000, 4);
    put(2, 2);
    put(16, 2);
    wav += "data";
    put(4, 4);
    put(32768, 2);
    put(16384, 2);
    const auto values = pcm_audio("data:audio/wav;base64," + base64_encode(wav));
    assert(values[0] == -1.0f && values[1] == 0.5f);
    wav.pop_back();
    rejects([&] { pcm_audio("data:audio/wav;base64," + base64_encode(wav)); });
}

void acquisition_units() {
    Directory tmp;
    const auto data = tmp.path / "data", root = tmp.path / "models";
    const auto manifest = local_manifest(
        tmp.path / "source", {{"weights.safetensors", "verified-bytes"}}
    );
    catalog(data, Json::array({entry("test", manifest)}));
    unsigned calls = 0;
    std::vector<std::pair<std::uint64_t, std::uint64_t>> progress;
    ModelStore store(
        root,
        data,
        [&](const auto&, const auto& write, const auto&, bool head, std::uint64_t) {
            assert(!head);
            ++calls;
            write("verified-bytes");
            return 14;
        },
        [&](const auto& model, auto received, auto total) {
            assert(model == "test");
            progress.emplace_back(received, total);
        }
    );
    rejects([&] { store.require_local("test", running); });
    assert(calls == 0);
    const auto checkpoint = store.acquire("test", running);
    assert(store.require_local("test", running) == checkpoint);
    assert(calls == 1 && store.complete(store.entry("test")));
    assert(
        progress.front().first == 0 && progress.back().first == 14
        && progress.back().second == 14
    );
    assert(read_bytes(checkpoint / "weights.safetensors", 32) == "verified-bytes");
    assert(store.acquire("test", running) == checkpoint && calls == 1);
    assert(!store.allowed("../weights.safetensors", store.entry("test")));
    fs::remove_all(checkpoint);
    ModelStore corrupt(
        root,
        data,
        [](const auto&, const auto& write, const auto&, bool, std::uint64_t) {
            write("corrupt--bytes");
            return 14;
        }
    );
    rejects([&] { corrupt.acquire("test", running); });
    assert(fs::exists(root / ".test.partial") && !fs::exists(checkpoint));
    std::atomic_bool cancel{false};
    ModelStore cancelled(
        root,
        data,
        [&](const auto&, const auto& write, const auto&, bool, std::uint64_t) {
            write("verified-bytes");
            cancel = true;
            return 14;
        }
    );
    rejects([&] { cancelled.acquire("test", cancel); });
    assert(fs::exists(root / ".test.partial") && !fs::exists(checkpoint));
    cancel = false;
    assert(store.acquire("test", cancel) == checkpoint);  // writer lock was released
    fs::remove(checkpoint / "weights.safetensors");
    if (try_create_symlink(
            tmp.path / "source/weights.safetensors", checkpoint / "weights.safetensors"
        ))
        assert(!store.complete(store.entry("test")));
}

void recovery_units() {
    for (const bool cancellation : {false, true}) {
        Directory tmp;
        const auto data = tmp.path / "data", root = tmp.path / "models";
        const std::map<std::string, std::string> contents{
            {"a.safetensors", "verified"}, {"b.safetensors", "remaining"}
        };
        const auto files = local_manifest(tmp.path / "source", contents);
        catalog(data, Json::array({entry("test", files)}));
        std::atomic_bool cancel{false};
        ModelStore interrupted(
            root,
            data,
            [&](const std::string& url,
                const auto& write,
                const auto&,
                bool head,
                std::uint64_t offset) {
                assert(!head && offset == 0);
                const auto name = fs::path(url).filename().string();
                if (name == "a.safetensors") {
                    write(contents.at(name));
                    return 0;
                }
                write("rema");
                if (cancellation) {
                    cancel = true;
                    return 0;
                }
                throw RequestError("Unit connection interrupted", 503);
            }
        );
        rejects([&] { interrupted.acquire("test", cancel); });
        const auto stage = root / ".test.partial";
        assert(read_bytes(stage / "a.safetensors", 32) == "verified");
        assert(read_bytes(stage / "b.safetensors", 32) == "rema");
        assert(!fs::exists(stage / "complete.json"));
        assert(!interrupted.complete(interrupted.entry("test")));
        unsigned calls = 0;
        std::uint64_t progress = 0;
        // Metadata ordering is not part of artifact identity.
        auto reordered = files;
        std::reverse(reordered.begin(), reordered.end());
        catalog(data, Json::array({entry("test", reordered)}));
        // A new store simulates retry after a worker restart.
        ModelStore resumed(
            root,
            data,
            [&](const std::string& url,
                const auto& write,
                const auto&,
                bool head,
                std::uint64_t offset) {
                ++calls;
                assert(
                    !head && fs::path(url).filename() == "b.safetensors" && offset == 4
                );
                write("ining");
                return 5;
            },
            [&](const auto&, auto value, auto total) {
                assert(value <= total && value >= progress);
                progress = value;
            }
        );
        cancel = false;
        const auto path = resumed.acquire("test", cancel);
        assert(calls == 1 && progress == 17);
        assert(read_bytes(path / "b.safetensors", 32) == "remaining");
        assert(resumed.complete(resumed.entry("test")));
    }
}

struct PartialDownload {
    Directory tmp;
    fs::path data = tmp.path / "data", root = tmp.path / "models";
    fs::path stage = root / ".test.partial", artifact = stage / "weights.safetensors";
    Json model;

    PartialDownload() {
        const auto files =
            local_manifest(tmp.path / "source", {{"weights.safetensors", "verified"}});
        model = entry("test", files);
        catalog(data, Json::array({model}));
        ModelStore interrupted(
            root,
            data,
            [](const auto&, const auto& write, const auto&, bool, std::uint64_t)
                -> std::int64_t {
                write("veri");
                throw RequestError("Unit interruption", 503);
            }
        );
        rejects([&] { interrupted.acquire("test", running); });
        assert(read_bytes(artifact, 32) == "veri");
    }
};

void partial_identity_units() {
    for (const auto* field : {"revision", "repo_id", "digest", "size", "url"}) {
        PartialDownload partial;
        auto changed = partial.model;
        if (std::string(field) == "digest")
            changed["manifest"][0][field] = std::string(64, 'a');
        else if (std::string(field) == "size")
            changed["manifest"][0][field] = std::uint64_t(10);
        else if (std::string(field) == "url")
            changed["manifest"][0][field] = "https://unit.invalid/changed";
        else
            changed[field] = "changed";
        catalog(partial.data, Json::array({changed}));
        unsigned calls = 0;
        ModelStore mismatch(
            partial.root,
            partial.data,
            [&](const auto&, const auto&, const auto&, bool, std::uint64_t)
                -> std::int64_t {
                ++calls;
                return 0;
            }
        );
        rejects([&] { mismatch.acquire("test", running); });
        assert(calls == 0 && read_bytes(partial.artifact, 32) == "veri");
    }
}

void partial_path_units() {
    for (const bool symlink : {false, true}) {
        PartialDownload partial;
        fs::remove(partial.artifact);
        if (symlink) {
            if (!try_create_symlink(
                    partial.tmp.path / "source/weights.safetensors", partial.artifact
                ))
                continue;
        } else {
            bytes(partial.artifact, "oversized");
        }
        unsigned calls = 0;
        ModelStore store(
            partial.root,
            partial.data,
            [&](const auto&, const auto&, const auto&, bool, std::uint64_t)
                -> std::int64_t {
                ++calls;
                return 0;
            }
        );
        rejects([&] { store.acquire("test", running); });
        assert(calls == 0);
        assert(
            read_bytes(partial.tmp.path / "source/weights.safetensors", 32)
            == "verified"
        );
    }
}

void partial_marker_units() {
    PartialDownload partial;
    const auto outside = partial.tmp.path / "unrelated.json";
    bytes(outside, "untouched");
    if (!try_create_symlink(outside, partial.stage / "complete.json"))
        return;
    unsigned calls = 0;
    ModelStore store(
        partial.root,
        partial.data,
        [&](const auto&, const auto&, const auto&, bool, std::uint64_t)
            -> std::int64_t {
            ++calls;
            return 0;
        }
    );
    rejects([&] { store.acquire("test", running); });
    assert(calls == 0 && read_bytes(outside, 32) == "untouched");
}

void partial_integrity_units() {
    for (const bool complete : {false, true}) {
        PartialDownload partial;
        bytes(partial.artifact, complete ? "tampered" : "xxxx");
        unsigned calls = 0;
        ModelStore store(
            partial.root,
            partial.data,
            [&](
                const auto&, const auto& write, const auto&, bool, std::uint64_t offset
            ) {
                ++calls;
                assert(offset == 4);
                write("fied");
                return 4;
            }
        );
        rejects([&] { store.acquire("test", running); });
        assert(calls == (complete ? 0U : 1U) && !fs::exists(partial.artifact));
        assert(!store.complete(store.entry("test")));
    }
}

void partial_range_units() {
    for (const bool ignored : {false, true}) {
        PartialDownload partial;
        ModelStore store(
            partial.root,
            partial.data,
            [&](
                const auto&, const auto& write, const auto&, bool, std::uint64_t offset
            ) {
                assert(offset == 4);
                if (!ignored)
                    throw RequestError("Range unavailable", 503);
                write("verified");
                return 8;
            }
        );
        rejects([&] { store.acquire("test", running); });
        assert(read_bytes(partial.artifact, 32) == "veri");
        assert(!store.complete(store.entry("test")));
    }
}

void partial_initialization_units() {
    for (const auto* leftover : {"", "resume.json.worker.tmp", "weights.safetensors"}) {
        Directory tmp;
        const auto data = tmp.path / "data", root = tmp.path / "models";
        const auto stage = root / ".test.partial";
        const auto files =
            local_manifest(tmp.path / "source", {{"weights.safetensors", "verified"}});
        catalog(data, Json::array({entry("test", files)}));
        fs::create_directories(stage);
        if (*leftover)
            bytes(stage / leftover, "unfinished");
        unsigned calls = 0;
        ModelStore store(
            root,
            data,
            [&](
                const auto&, const auto& write, const auto&, bool, std::uint64_t offset
            ) {
                ++calls;
                assert(offset == 0);
                write("verified");
                return 8;
            }
        );
        if (std::string(leftover) == "weights.safetensors") {
            rejects([&] { store.acquire("test", running); });
            assert(calls == 0 && read_bytes(stage / leftover, 32) == "unfinished");
        } else {
            assert(fs::exists(store.acquire("test", running) / "complete.json"));
            assert(calls == 1);
        }
    }
}

void single_file_acquisition_units() {
    Directory tmp;
    const auto data = tmp.path / "data", root = tmp.path / "models";
    const auto files =
        local_manifest(tmp.path / "source", {{"test.pt", "metadata-only"}});
    auto model = entry("whisper-test", files);
    model["layout"] = "single_file";
    model["asset_name"] = "test.pt";
    model["asset_url"] = "https://unit.invalid/test.pt";
    model["revision"] = files[0].at("digest");
    catalog(data, Json::array({model}));
    unsigned bodies = 0, heads = 0;
    bool missing_size = true, corrupt = false;
    ModelStore store(
        root,
        data,
        [&](const auto&, const auto& write, const auto&, bool head, std::uint64_t) {
            if (head) {
                ++heads;
                return missing_size ? -1 : 13;
            }
            ++bodies;
            write(corrupt ? "corrupt-bytes" : "metadata-only");
            return 13;
        }
    );
    rejects([&] { store.acquire("whisper-test", running); });
    assert(heads == 1 && bodies == 0);
    missing_size = false;
    corrupt = true;
    rejects([&] { store.acquire("whisper-test", running); });
    assert(fs::exists(root / ".whisper-test.partial"));
    corrupt = false;
    const auto checkpoint = store.acquire("whisper-test", running);
    assert(
        store.complete(CatalogEntry::parse(model))
        && read_bytes(checkpoint / "test.pt", 32) == "metadata-only"
    );
    auto marker = read_document(checkpoint / "complete.json");
    marker["files"][0]["digest"] = std::string(64, 'a');
    write_document(checkpoint / "complete.json", marker);
    assert(!store.complete(CatalogEntry::parse(model)));
}

void upstream_manifest_units() {
    Directory tmp;
    const auto data = tmp.path / "data", root = tmp.path / "models";
    std::map<std::string, std::string> contents{
        {"config.json", "{}"},
        {"tokenizer_config.json", "{}"},
        {"model.safetensors.index.json",
         R"({"weight_map":{"weight":"model.safetensors"}})"},
        {"model.safetensors", "metadata-only"}
    };
    const auto files = local_manifest(tmp.path / "source", contents);
    auto model = entry("test", files);
    model["layout"] = "root";
    catalog(data, Json::array({model}));
    auto document = read_document(data / "catalog.json");
    document["assets"] = {
        "config.json", "tokenizer_config.json", "model.safetensors.index.json"
    };
    write_document(data / "catalog.json", document);
    Json siblings = Json::array();
    for (const auto& file : files)
        siblings.push_back(
            {{"rfilename", file.at("name")},
             {"lfs", {{"size", file.at("size")}, {"sha256", file.at("digest")}}}}
        );
    // Exercise git-blob integrity as well as LFS SHA256 without fetching weights.
    siblings[0].erase("lfs");
    siblings[0]["size"] = 2;
    siblings[0]["blobId"] = "9e26dfeeb6e641a33dae4961196235bdb965b21b";
    Json upstream{{"sha", "wrong-revision"}, {"siblings", siblings}};
    unsigned bodies = 0;
    std::vector<std::string> fetched;
    bool interrupt_config = true;
    ModelStore store(
        root,
        data,
        [&](const std::string& url,
            const auto& write,
            const auto&,
            bool head,
            std::uint64_t offset) {
            assert(!head);
            if (url.find("/api/models/") != std::string::npos)
                write(upstream.dump());
            else {
                ++bodies;
                fetched.push_back(fs::path(url).filename().string());
                const auto name = fetched.back();
                if (name == "config.json" && interrupt_config) {
                    interrupt_config = false;
                    write("{");
                    throw RequestError("Unit connection interrupted", 503);
                }
                write(contents.at(name).substr(offset));
            }
            return 0;
        }
    );
    rejects([&] { store.acquire("test", running); });
    assert(bodies == 0);
    upstream["sha"] = "revision";
    upstream["siblings"].push_back(siblings[0]);
    rejects([&] { store.acquire("test", running); });
    assert(bodies == 0);
    upstream["siblings"] = siblings;
    rejects([&] { store.acquire("test", running); });
    assert(read_bytes(root / ".test.partial/config.json", 32) == "{");
    const auto checkpoint = store.acquire("test", running);
    assert(store.require_local("test", running) == checkpoint);
    assert(bodies == 5 && store.complete(CatalogEntry::parse(model)));
    assert(fetched.front() == "model.safetensors.index.json");
    assert(store.acquire("test", running) == checkpoint && bodies == 5);
    fs::remove_all(checkpoint);
    // Authenticate and validate index metadata before any tensor transfer.
    for (const Json& map :
         {Json::object(),
          Json::array({"model.safetensors"}),
          Json("model.safetensors"),
          Json{{"weight", 1}},
          Json{{"weight", "missing.safetensors"}},
          Json{{"weight", "../outside.safetensors"}},
          Json{{"weight", "/outside.safetensors"}},
          Json{{"weight", "config.json"}}}) {
        contents["model.safetensors.index.json"] = Json{{"weight_map", map}}.dump();
        const auto changed = local_manifest(tmp.path / "source", contents);
        for (std::size_t i = 0; i < changed.size(); ++i)
            if (changed[i].at("name") == "model.safetensors.index.json")
                upstream["siblings"][i]["lfs"] = {
                    {"size", changed[i].at("size")}, {"sha256", changed[i].at("digest")}
                };
        fetched.clear();
        rejects([&] { store.acquire("test", running); });
        assert(fetched == std::vector<std::string>{"model.safetensors.index.json"});
        assert(!fs::exists(checkpoint) && fs::exists(root / ".test.partial"));
        // Each changed upstream index is an independent fixture.
        fs::remove_all(root / ".test.partial");
    }
    for (auto& item : upstream["siblings"])
        if (item["rfilename"] == "model.safetensors.index.json")
            item["lfs"]["size"] = 32 * 1024 * 1024 + 1;
    fetched.clear();
    rejects([&] { store.acquire("test", running); });
    assert(fetched.empty());

    for (const bool valid : {false, true}) {
        contents = {
            {"transformer/model.safetensors", "payload"},
            {"text_encoder/model.safetensors", "payload"},
            {"transformer/model.safetensors.index.json",
             R"({"weight_map":{"weight":"model.safetensors"}})"},
            {"text_encoder/model.safetensors.index.json",
             Json{
                 {"weight_map",
                  {{"weight", valid ? "model.safetensors" : "missing.safetensors"}}}
             }.dump()}
        };
        auto component_files = local_manifest(tmp.path / "source", contents);
        // Interleave payloads and indexes to exercise download ordering.
        std::reverse(component_files.begin(), component_files.end());
        const auto component = entry("components", component_files);
        catalog(data, Json::array({component}));
        fetched.clear();
        ModelStore components(
            root,
            data,
            [&](const std::string& url,
                const auto& write,
                const auto&,
                bool head,
                std::uint64_t) {
                assert(!head);
                const auto name =
                    url.substr(std::string("https://unit.invalid/").size());
                fetched.push_back(name);
                write(contents.at(name));
                return 0;
            }
        );
        if (valid) {
            const auto path = components.acquire("components", running);
            assert(components.complete(components.entry("components")));
            assert(components.acquire("components", running) == path);
            assert(fetched.size() == 4);
            // Composite completion comparison requires the original manifest order.
            assert(
                read_document(path / "complete.json").at("files") == component_files
            );
        } else {
            rejects([&] { components.acquire("components", running); });
            assert(fetched.size() == 2);
            assert(fs::exists(root / ".components.partial"));
            fs::remove_all(root / ".components.partial");
        }
        assert(fetched[0] == "transformer/model.safetensors.index.json");
        assert(fetched[1] == "text_encoder/model.safetensors.index.json");
    }
}

// Minimal metadata-only GGUF v3 writer; acquisition never reads tensors.
class GgufWriter {
public:
    void string(std::string_view key, std::string_view value) {
        name(key, 8);
        text(value);
    }

    void u32(std::string_view key, std::uint32_t value) {
        name(key, 4);
        integer(value, 4);
    }

    void f32(std::string_view key, float value) {
        name(key, 6);
        integer(std::bit_cast<std::uint32_t>(value), 4);
    }

    void booleans(std::string_view key, const std::vector<bool>& values) {
        array(key, 7, values.size());
        for (const bool value : values)
            body_.push_back(char(value));
    }

    void integers(std::string_view key, const std::vector<std::int32_t>& values) {
        array(key, 5, values.size());
        for (const auto value : values)
            integer(std::uint32_t(value), 4);
    }

    void int64s(std::string_view key, const std::vector<std::int64_t>& values) {
        array(key, 11, values.size());
        for (const auto value : values)
            integer(std::uint64_t(value), 8);
    }

    void strings(std::string_view key, const std::vector<std::string>& values) {
        array(key, 8, values.size());
        for (const auto& value : values)
            text(value);
    }

    void f32_tensor(std::string_view name, std::string payload) {
        assert(payload.size() % 4 == 0);
        tensors_.push_back({std::string(name), std::move(payload)});
    }

    std::string finish() const {
        std::string out = "GGUF";
        const auto append = [&](std::uint64_t value, unsigned width) {
            for (unsigned i = 0; i < width; ++i)
                out.push_back(char((value >> (8 * i)) & 255));
        };
        const auto append_str = [&](std::string_view s) {
            append(s.size(), 8);
            out.append(s.data(), s.size());
        };
        append(3, 4);
        append(tensors_.size(), 8);
        append(count_, 8);
        out += body_;
        std::uint64_t rel_off = 0;
        for (const auto& t : tensors_) {
            append_str(t.name);
            append(1, 4);
            append(t.payload.size() / 4, 8);
            append(0, 4);  // GGML_TYPE_F32
            append(rel_off, 8);
            const std::uint64_t padded = (t.payload.size() + 31ULL) & ~31ULL;
            rel_off += padded;
        }
        while (out.size() % 32)
            out.push_back('\0');
        for (const auto& t : tensors_) {
            out += t.payload;
            while (out.size() % 32)
                out.push_back('\0');
        }
        return out;
    }

private:
    struct TensorEntry {
        std::string name;
        std::string payload;
    };

    std::string body_;
    std::uint64_t count_ = 0;
    std::vector<TensorEntry> tensors_;

    void integer(std::uint64_t value, unsigned width) {
        for (unsigned i = 0; i < width; ++i)
            body_.push_back(char((value >> (8 * i)) & 255));
    }

    void text(std::string_view value) {
        integer(value.size(), 8);
        body_ += value;
    }

    void name(std::string_view key, std::uint32_t type) {
        ++count_;
        text(key);
        integer(type, 4);
    }

    void array(std::string_view key, std::uint32_t element, std::size_t count) {
        name(key, 9);
        integer(element, 4);
        integer(count, 8);
    }
};

// The inkling2_loop metadata contract with a tiny tokenizer: three normal tokens,
// one control token and one unused slot.
std::string inkling2_loop_metadata(bool valid) {
    GgufWriter w;
    w.string("general.architecture", "inkling2_loop");
    for (const auto& [key, value] :
         std::initializer_list<std::pair<const char*, std::uint32_t>>{
             {"inkling2_loop.block_count", valid ? 24 : 23},
             {"inkling2_loop.context_length", 1048576},
             {"inkling2_loop.embedding_length", 2304},
             {"inkling2_loop.attention.key_length", 128},
             {"inkling2_loop.attention.value_length", 128},
             {"inkling2_loop.attention.relative_length", 16},
             {"inkling2_loop.attention.relative_extent", 1024},
             {"inkling2_loop.attention.log_scale_floor", 8192},
             {"inkling2_loop.attention.sliding_window", 1024},
             {"inkling2_loop.attn_res.block_size", 6},
             {"inkling2_loop.shortconv.l_cache", 4},
             {"inkling2_loop.vocab_size", 201024},
             {"inkling2_loop.vocab_size_unpadded", 200058},
             {"inkling2_loop.expert_count", 128},
             {"inkling2_loop.expert_used_count", 8},
             {"inkling2_loop.expert_feed_forward_length", 1152},
             {"inkling2_loop.loop.start", 6},
             {"inkling2_loop.loop.end", 18},
             {"inkling2_loop.loop.count", 3},
             {"inkling2_loop.loop.gate_rank", 64},
             {"tokenizer.ggml.eos_token_id", 200006}
         })
        w.u32(key, value);
    w.integers("inkling2_loop.attention.head_count", std::vector<std::int32_t>(24, 24));
    w.integers(
        "inkling2_loop.attention.head_count_kv", std::vector<std::int32_t>(24, 8)
    );
    std::vector<bool> swa(24, true);
    for (std::size_t i = 0; i < 24; ++i)
        swa[i] = (i % 6) != 5;
    w.booleans("inkling2_loop.attention.sliding_window_pattern", swa);
    w.f32("inkling2_loop.attention.layer_norm_rms_epsilon", 1e-6f);
    w.f32("inkling2_loop.attention.qk_clip", 22.627417f);
    w.f32("inkling2_loop.attention.relative_clip", 8.0f);
    w.f32("inkling2_loop.attention.log_scale_alpha", 0.1f);
    w.f32("inkling2_loop.expert_weights_scale", 8.0f);
    w.f32("inkling2_loop.activation.situ_beta", 4.0f);
    w.f32("inkling2_loop.activation.situ_linear_beta", 25.0f);
    w.f32("inkling2_loop.final_logit_softcapping", 30.0f);
    w.string("tokenizer.ggml.model", "gpt2");
    w.string("tokenizer.ggml.pre", "inkling2");
    w.strings(
        "tokenizer.ggml.tokens",
        {"a", "b", "ab", "<|content_model_end_sampling|>", "<|unused|>"}
    );
    w.integers("tokenizer.ggml.token_type", {1, 1, 1, 3, 5});
    w.strings("tokenizer.ggml.merges", {"a b"});
    return w.finish();
}

struct GgufAcquisitionFixture {
    Directory temporary;
    const fs::path root = temporary.path / "models/text-revision";
    const fs::path metadata = root / "model.gguf";
    const std::string valid_metadata = inkling2_loop_metadata(true);
    std::unique_ptr<ModelStore> store;

    GgufAcquisitionFixture() {
        const auto files = local_manifest(root, {{"model.gguf", valid_metadata}});
        auto model = entry("text", files);
        model["kind"] = "llm";
        model["layout"] = "gguf";
        model["asset_name"] = "model.gguf";
        catalog(temporary.path / "data", Json::array({model}));
        write_document(
            root / "complete.json", {{"revision", "revision"}, {"files", files}}
        );
        prepare_gguf_assets(root, "model.gguf", running);
        store = std::make_unique<ModelStore>(
            temporary.path / "models",
            temporary.path / "data",
            [](const auto&, const auto&, const auto&, bool, auto) -> std::int64_t {
                throw std::runtime_error("Unexpected metadata fixture download");
            }
        );
    }

    std::size_t acquire_reads(const std::atomic_bool& cancel = running) {
        MetadataReads reads(metadata);
        assert(store->acquire("text", cancel) == root);
        return reads.calls;
    }
};

void gguf_validation_reuse_unit() {
    GgufAcquisitionFixture fixture;
    assert(fixture.acquire_reads() > 0);
    assert(fixture.acquire_reads() == 0);
}

void gguf_validation_changed_metadata_unit() {
    GgufAcquisitionFixture fixture;
    fixture.acquire_reads();
    const auto modified = fs::last_write_time(fixture.metadata);
#ifdef _WIN32
    const auto before =
        kadan::checkpoint::GgufMetadata::file_identity(fixture.metadata.string());
#else
    struct stat before{};
    assert(::stat(fixture.metadata.c_str(), &before) == 0);
#endif
    const auto invalid = inkling2_loop_metadata(false);
    assert(invalid.size() == fixture.valid_metadata.size());
    bytes(fixture.metadata, invalid);
#ifdef _WIN32
    auto after = before;
    for (int attempt = 0; attempt < 250; ++attempt) {
        fs::last_write_time(fixture.metadata, modified);
        after =
            kadan::checkpoint::GgufMetadata::file_identity(fixture.metadata.string());
        if (after.changed_seconds != before.changed_seconds
            || after.changed_nanoseconds != before.changed_nanoseconds)
            break;
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    assert(after.file_size == before.file_size);
    assert(
        after.modified_seconds == before.modified_seconds
        && after.modified_nanoseconds == before.modified_nanoseconds
    );
    assert(
        after.changed_seconds != before.changed_seconds
        || after.changed_nanoseconds != before.changed_nanoseconds
    );
#else
    struct stat after{};
    const auto same_mtime = [&](const struct stat& st) {
#ifdef __APPLE__
        return st.st_mtimespec.tv_sec == before.st_mtimespec.tv_sec
               && st.st_mtimespec.tv_nsec == before.st_mtimespec.tv_nsec;
#else
        return st.st_mtim.tv_sec == before.st_mtim.tv_sec
               && st.st_mtim.tv_nsec == before.st_mtim.tv_nsec;
#endif
    };
    const auto ctime_changed = [&](const struct stat& st) {
#ifdef __APPLE__
        return st.st_ctimespec.tv_sec != before.st_ctimespec.tv_sec
               || st.st_ctimespec.tv_nsec != before.st_ctimespec.tv_nsec;
#else
        return st.st_ctim.tv_sec != before.st_ctim.tv_sec
               || st.st_ctim.tv_nsec != before.st_ctim.tv_nsec;
#endif
    };
    for (int attempt = 0; attempt < 250; ++attempt) {
        fs::last_write_time(fixture.metadata, modified);
        assert(::stat(fixture.metadata.c_str(), &after) == 0);
        if (ctime_changed(after))
            break;
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    assert(after.st_size == before.st_size);
    assert(same_mtime(after));
    assert(ctime_changed(after));
#endif
    {
        MetadataReads reads(fixture.metadata);
        bool rejected = false;
        try {
            (void)fixture.store->acquire("text", running);
        } catch (const RequestError& error) {
            assert(error.status == 422);
            assert(
                std::string(error.what()).find("gguf_text_metadata")
                != std::string::npos
            );
            rejected = true;
        }
        assert(rejected && reads.calls > 0);
    }
    // A failed validation must not prevent a corrected checkpoint from loading.
    bytes(fixture.metadata, fixture.valid_metadata);
#ifdef _WIN32
    fs::last_write_time(fixture.metadata, modified + std::chrono::seconds(4));
#endif
    assert(fixture.acquire_reads() > 0);
    assert(fixture.acquire_reads() == 0);
}

void gguf_validation_replaced_metadata_unit() {
    GgufAcquisitionFixture fixture;
    fixture.acquire_reads();
    const auto modified = fs::last_write_time(fixture.metadata);
#ifndef _WIN32
    struct stat before{};
    assert(::stat(fixture.metadata.c_str(), &before) == 0);
#endif
    // Replacing the file with same-size invalid metadata and matching mtime must
    // invalidate the cached validation and be rejected.
    const auto invalid = inkling2_loop_metadata(false);
    assert(invalid.size() == fixture.valid_metadata.size());
    const auto bad_replacement = fixture.temporary.path / "bad-replacement.gguf";
    bytes(bad_replacement, invalid);
    fs::last_write_time(bad_replacement, modified);
    fs::rename(bad_replacement, fixture.metadata);
#ifndef _WIN32
    struct stat after_bad{};
    assert(::stat(fixture.metadata.c_str(), &after_bad) == 0);
    assert(after_bad.st_ino != before.st_ino || after_bad.st_dev != before.st_dev);
#endif
    {
        MetadataReads reads(fixture.metadata);
        bool rejected = false;
        try {
            (void)fixture.store->acquire("text", running);
        } catch (const RequestError& error) {
            assert(error.status == 422);
            assert(
                std::string(error.what()).find("gguf_text_metadata")
                != std::string::npos
            );
            rejected = true;
        }
        assert(rejected && reads.calls > 0);
    }

    const auto replacement = fixture.temporary.path / "replacement.gguf";
    bytes(replacement, fixture.valid_metadata);
    fs::last_write_time(replacement, modified);
    fs::rename(replacement, fixture.metadata);
    assert(fixture.acquire_reads() > 0);
    assert(fixture.acquire_reads() == 0);
}

void gguf_validation_metadata_path_units() {
    for (const bool symlink : {false, true}) {
        GgufAcquisitionFixture fixture;
        fixture.acquire_reads();
        const auto outside = fixture.temporary.path / "outside.gguf";
        fs::rename(fixture.metadata, outside);
        if (symlink && !try_create_symlink(outside, fixture.metadata))
            continue;
        rejects([&] { fixture.acquire_reads(); });
    }
}

void gguf_validation_config_units() {
    for (const bool symlink : {false, true}) {
        GgufAcquisitionFixture fixture;
        fixture.acquire_reads();
        const auto path = fixture.root / "config.json";
        const auto expected = read_document(path);
        if (symlink) {
            const auto outside = fixture.temporary.path / "config.json";
            fs::rename(path, outside);
            if (!try_create_symlink(outside, path)) {
                fs::rename(outside, path);
                continue;
            }
        } else {
            auto changed = expected;
            // The text engine's required-field validation alone accepts this.
            changed["unexpected"] = true;
            write_document(path, changed);
        }
        rejects([&] { fixture.acquire_reads(); });
        fs::remove(path);
        fixture.acquire_reads();
        assert(read_document(path) == expected);
    }
}

void gguf_validation_missing_tokenizer_unit() {
    GgufAcquisitionFixture fixture;
    fixture.acquire_reads();
    const auto tokenizer = fixture.root / "tokenizer.json";
    const auto expected = read_document(tokenizer);
    fs::remove(tokenizer);
    assert(fixture.acquire_reads() > 0);
    assert(read_document(tokenizer) == expected);
    assert(fixture.acquire_reads() == 0);
}

void gguf_validation_cancelled_unit() {
    GgufAcquisitionFixture fixture;
    fixture.acquire_reads();
    const std::atomic_bool cancelled{true};
    try {
        fixture.acquire_reads(cancelled);
        assert(false);
    } catch (const RequestError& error) {
        assert(error.status == 499);
    }
    assert(fixture.acquire_reads() == 0);
}

void gguf_validation_concurrent_unit() {
    GgufAcquisitionFixture fixture;
    // Both lanes see complete assets, but race their first cache publication.
    std::barrier start(2);
    auto acquire = [&] {
        start.arrive_and_wait();
        fixture.acquire_reads();
        for (unsigned i = 0; i < 8; ++i)
            assert(fixture.acquire_reads() == 0);
    };
    auto first = std::async(std::launch::async, acquire);
    auto second = std::async(std::launch::async, acquire);
    first.get();
    second.get();
}

void gguf_acquisition_units() {
    // Metadata-only fixtures: the fetch boundary is fake and no checkpoint
    // tensors exist, so this validates acquisition without inference.
    for (const auto* layout : {"split", "single"}) {
        for (const bool valid : {true, false}) {
            Directory tmp;
            const bool split = std::string_view(layout) == "split";
            const std::string first =
                split ? "model-00001-of-00002.gguf" : "model.gguf";
            std::map<std::string, std::string> content{
                {first, inkling2_loop_metadata(valid)}
            };
            if (split)
                content["model-00002-of-00002.gguf"] = "unread tensor placeholder";
            else
                content["mmproj-model.gguf"] = "unread vision projector placeholder";
            auto files = local_manifest(tmp.path / "source", content);
            std::stable_partition(files.begin(), files.end(), [&](const auto& file) {
                return file.at("name") == first;
            });
            auto model = entry("text", files);
            model["kind"] = "llm";
            model["layout"] = "gguf";
            model["asset_name"] = first;
            catalog(tmp.path / "data", Json::array({model}));
            std::vector<std::string> fetched;
            ModelStore store(
                tmp.path / "models",
                tmp.path / "data",
                [&](const std::string& url,
                    const auto& write,
                    const auto&,
                    bool head,
                    auto offset) {
                    assert(!head && offset == 0);
                    const auto name = fs::path(url).filename().string();
                    fetched.push_back(name);
                    write(content.at(name));
                    return 0;
                }
            );
            store.validate_files(store.entry("text"), parse_manifest(files));
            assert(!store.allowed("config.json", store.entry("text")));
            assert(!store.allowed("../" + first, store.entry("text")));
            if (!valid) {
                try {
                    store.acquire("text", running);
                    assert(false);
                } catch (const RequestError& error) {
                    assert(error.status == 422);
                    assert(
                        std::string(error.what()).find("gguf_text_metadata")
                        != std::string::npos
                    );
                }
                // The invalid first file stops acquisition before any weight split.
                assert(fetched == std::vector<std::string>{first});
                assert(!store.complete(store.entry("text")));
                continue;
            }
            const auto root = store.acquire("text", running);
            assert(fetched.size() == content.size() && fetched[0] == first);
            assert(store.complete(store.entry("text")));
            assert(
                read_document(root / "config.json")
                == Json(
                    {{"model_type", "inkling2_loop"},
                     {"kadan_checkpoint_format", "gguf"},
                     {"max_position_embeddings", 1048576}}
                )
            );
            const auto tokenizer = read_document(root / "tokenizer.json");
            assert(tokenizer.at("normalizer").is_null());
            assert(
                tokenizer.at("model").at("vocab")
                == Json({{"a", 0}, {"b", 1}, {"ab", 2}})
            );
            assert(tokenizer.at("model").at("merges") == Json::array({"a b"}));
            assert(tokenizer.at("model").at("ignore_merges").get<bool>());
            const auto& added = tokenizer.at("added_tokens");
            assert(added.size() == 1 && added[0].at("id") == 3);
            assert(
                added[0].at("content") == "<|content_model_end_sampling|>"
                && added[0].at("special")
            );
            fetched.clear();
            store.acquire("text", running);
            assert(fetched.empty());
            if (split) {
                auto oversized = files;
                oversized[0]["size"] = std::uint64_t(32 * 1024 * 1024 + 1);
                rejects([&] {
                    store.validate_files(
                        store.entry("text"), parse_manifest(oversized)
                    );
                });
            }
        }
    }
}

void job_units() {
    Directory tmp;
    const auto data = tmp.path / "data", root = tmp.path / "models",
               jobs = tmp.path / "jobs";
    const auto config =
        Json{
            {"model_type", "inkling2_loop"},
            {"kadan_checkpoint_format", "gguf"},
            {"max_position_embeddings", 1048576}
        }
            .dump();
    Json models = Json::array();
    for (const auto* id : {"inkling-2-mini-iq4-nl", "flux.2-klein-4b"}) {
        const auto dir = root / (std::string(id) + "-revision");
        const auto manifest = local_manifest(dir, {{"config.json", config}});
        models.push_back(entry(id, manifest));
        write_document(
            dir / "complete.json", {{"revision", "revision"}, {"files", manifest}}
        );
    }
    catalog(data, models);
    write_document(root / "context.json", {{"inkling-2-mini-iq4-nl", 4096}});
    JobWorkspace files(jobs);
    ModelStore store(
        root,
        data,
        [](const auto&, const auto&, const auto&, bool, std::uint64_t) -> std::int64_t {
            throw RequestError("Unexpected network access in preparation unit");
        }
    );
    const auto initial = store.status();
    assert(initial.at("selected_model_id") == "inkling-2-mini-iq4-nl");
    assert(!initial.contains("selected_image"));
    auto context = request(
        "context",
        {{"feature", "model_context"},
         {"model_id", "inkling-2-mini-iq4-nl"},
         {"context_limit", nullptr}},
        "configure"
    );
    prepare_task(context, store, files, running);
    assert(store.context("inkling-2-mini-iq4-nl").is_null());
    files.cleanup(context.id);
    store.set_context("inkling-2-mini-iq4-nl", 4096);
    rejects([&] { store.set_context("inkling-2-mini-iq4-nl", 2000000); });
    for (const auto* removed : {"tier_selection", "whisper_selection"})
        rejects([&] {
            request("removed-selection", {{"feature", removed}}, "configure");
        });
    std::string oversized_prompt;
    for (unsigned index = 0; index < 3000; ++index)
        oversized_prompt += "狐";
    auto oversized_image = request(
        "oversized-image",
        {{"feature", "image"}, {"prompt", oversized_prompt}, {"count", 1}}
    );
    bool prompt_rejected = false;
    try {
        prepare_task(oversized_image, store, files, running);
    } catch (const RequestError& error) {
        prompt_rejected = error.status == 422;
    }
    assert(prompt_rejected);
    files.cleanup(oversized_image.id);
    auto defaulted = request(
        "defaulted-image", {{"feature", "image"}, {"prompt", "mountain"}, {"count", 1}}
    );
    prepare_task(defaulted, store, files, running);
    assert(
        defaulted.model == "flux.2-klein-4b"
        && std::get<ImageRequest>(defaulted.input).steps == 4
    );
    files.cleanup(defaulted.id);
    auto default_image = request(
        "default_image-image",
        {{"feature", "image"}, {"prompt", "mountain"}, {"count", 1}}
    );
    prepare_task(default_image, store, files, running);
    assert(default_image.model == "flux.2-klein-4b");
    files.cleanup(default_image.id);
    // Image selection is unavailable; all image requests use FLUX.2 Klein 4B.
    rejects([&] {
        request(
            "image-selection",
            {{"feature", "image_selection"}, {"model_id", "flux.2-klein-4b"}},
            "configure"
        );
    });
    auto image = request(
        "image",
        {{"feature", "image"},
         {"prompt", "mountain"},
         {"count", 2},
         {"steps", 20},
         {"seed", UINT64_MAX}}
    );
    prepare_task(image, store, files, running);
    assert(
        image.model == "flux.2-klein-4b"
        && std::get<ImageRequest>(image.input).width == 1024
        && std::get<ImageRequest>(image.input).steps == 4
    );
    bytes(jobs / "image/one.png", "image-one");
    bytes(jobs / "image/two.png", "image-two");
    const auto packaged =
        present_image(image, {jobs / "image/one.png", jobs / "image/two.png"})
            .at("image");
    assert(packaged.at("seeds")[0] == UINT64_MAX && packaged.at("seeds")[1] == 0);
    assert(
        packaged.at("images_base64")[0].get<std::string>() == base64_encode("image-one")
    );
    rejects([&] { present_image(image, {"/outside.png", "/outside2.png"}); });
    files.cleanup("image");
    assert(!fs::exists(jobs / "image"));
    for (unsigned steps : {2u, 4u, 50u, 100u}) {
        auto klein = request(
            "klein",
            {{"feature", "image"},
             {"model_id", "flux.2-klein-4b"},
             {"prompt", "mountain"},
             {"count", 1},
             {"steps", steps},
             {"seed", 7}}
        );
        prepare_task(klein, store, files, running);
        const auto& input = std::get<ImageRequest>(klein.input);
        assert(klein.model == "flux.2-klein-4b" && input.steps == 4);
        assert(input.width == 1024 && input.height == 1024 && input.seed == 7);
        assert(klein.configuration.checkpoint == root / "flux.2-klein-4b-revision");
        bytes(jobs / "klein/one.png", "image-one");
        const auto meta = present_image(klein, {jobs / "klein/one.png"})
                              .at("image")
                              .at("meta")
                              .get<std::string>();
        assert(meta.find("4 steps") != std::string::npos);
        files.cleanup("klein");
    }
    const std::string small_source_png =
        "data:image/"
        "png;base64,"
        "iVBORw0KGgoAAAANSUhEUgAAACAAAABACAYAAAB7jnWuAAAAP0lEQVR4nO3OMQEAAAjDsIF/"
        "z0MGT2qgmbbNY/"
        "s5BwAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAEiSA61CBHwO9WIDAAAAAElFTkSuQmCC";
    const std::string source_png =
        "data:image/"
        "png;base64,"
        "iVBORw0KGgoAAAANSUhEUgAAAQAAAAEACAYAAABccqhmAAADHUlEQVR4nO3UMQEAIAzAMMC/"
        "5yFjRxMFvXpnZg6Q9LYDgD0GAGEGAGEGAGEGAGEGAGEGAGEGAGEGAGEGAGEGAGEGAGEGAGEGAGEGAG"
        "EGAGEGAGEGAGEGAGEGAGEGAGEGAGEGAGEGAGEGAGEGAGEGAGEGAGEGAGEGAGEGAGEGAGEGAGEGAGEG"
        "AGEGAGEGAGEGAGEGAGEGAGEGAGEGAGEGAGEGAGEGAGEGAGEGAGEGAGEGAGEGAGEGAGEGAGEGAGEGAG"
        "EGAGEGAGEGAGEGAGEGAGEGAGEGAGEGAGEGAGEGAGEGAGEGAGEGAGEGAGEGAGEGAGEGAGEGAGEGAGEG"
        "AGEGAGEGAGEGAGEGAGEGAGEGAGEGAGEGAGEGAGEGAGEGAGEGAGEGAGEGAGEGAGEGAGEGAGEGAGEGAG"
        "EGAGEGAGEGAGEGAGEGAGEGAGEGAGEGAGEGAGEGAGEGAGEGAGEGAGEGAGEGAGEGAGEGAGEGAGEGAGEG"
        "AGEGAGEGAGEGAGEGAGEGAGEGAGEGAGEGAGEGAGEGAGEGAGEGAGEGAGEGAGEGAGEGAGEGAGEGAGEGAG"
        "EGAGEGAGEGAGEGAGEGAGEGAGEGAGEGAGEGAGEGAGEGAGEGAGEGAGEGAGEGAGEGAGEGAGEGAGEGAGEG"
        "AGEGAGEGAGEGAGEGAGEGAGEGAGEGAGEGAGEGAGEGAGEGAGEGAGEGAGEGAGEGAGEGAGEGAGEGAGEGAG"
        "EGAGEGAGEGAGEGAGEGAGEGAGEGAGEGAGEGAGEGAGEGAGEGAGEGAGEGAGEGAGEGAGEGAGEGAGEGAGEG"
        "AGEGAGEGAGEGAGEGAGEGAGEGAGEGAGEGAGEGAGEGAGEGAGEGAGEGAGEGAGEGAGEGAGEGAGEGAGEGAG"
        "EGAGEGAGEGAGEGAGEGAGEGAGEGAGEGAGEGAGEGAGEGAGEGAGEGAGEGAGEGAGEGAGEGAGEGAGEGAGEG"
        "AGEGAGEGAGEGAGEGAGEGAGEGAGEGAGEGAGEGAGEGAGEGAGEGAGEGAGEGAGEGAGEGAGEGAGEGAGEGAG"
        "EGAGEGAGEGAGEGAGEGAGEGAGEfHrAF/LZ/lzEAAAAASUVORK5CYII=";
    for (bool explicit_size : {false, true}) {
        Json body = {
            {"feature", "image"},
            {"prompt", "fox jumping"},
            {"image", source_png},
            {"mode", "reference"},
            {"count", 1}
        };
        if (explicit_size) {
            body["width"] = 384;
            body["height"] = 416;
        }
        auto reference = request("reference-image", body);
        prepare_task(reference, store, files, running);
        const auto& input = std::get<ImageRequest>(reference.input);
        assert(
            input.reference && input.source_width == 256 && input.source_height == 256
        );
        assert(input.width == (explicit_size ? 384u : 256u));
        assert(input.height == (explicit_size ? 416u : 256u));
        assert(input.steps == 4);
        bytes(jobs / "reference-image/one.png", "image-one");
        const auto meta = present_image(reference, {jobs / "reference-image/one.png"})
                              .at("image")
                              .at("meta")
                              .get<std::string>();
        assert(meta.find("4 steps") != std::string::npos);
        files.cleanup("reference-image");
    }
    {
        auto multi_ref = request(
            "multi-reference-image",
            {{"feature", "image"},
             {"prompt", "pose transfer"},
             {"image", source_png},
             {"reference_images", Json::array({source_png})},
             {"mode", "reference"},
             {"width", 1536},
             {"height", 512},
             {"count", 1}}
        );
        prepare_task(multi_ref, store, files, running);
        const auto& input = std::get<ImageRequest>(multi_ref.input);
        assert(input.reference && input.reference_sources.size() == 1);
        assert(
            input.reference_sources[0].width == 256
            && input.reference_sources[0].height == 256
        );
        files.cleanup("multi-reference-image");
    }
    rejects([&] {
        auto small = request(
            "small-reference",
            {{"feature", "image"},
             {"prompt", "fox"},
             {"image", small_source_png},
             {"mode", "reference"}}
        );
        prepare_task(small, store, files, running);
    });
    for (const auto& invalid : std::vector<Json>{
             {{"mode", "unknown"}},
             {{"mode", "reference"}, {"strength", .65}},
             {{"mode", "reference"}, {"mask", source_png}},
             {{"mode", "reference"}, {"width", 384}},
             {{"mode", "reference"}, {"width", 0}, {"height", 416}},
             {{"mode", "reference"}, {"width", 385}, {"height", 416}},
             {{"mode", "reference"}, {"width", 3072}, {"height", 3072}},
             {{"width", 384}, {"height", 416}}
         }) {
        Json body = {{"feature", "image"}, {"prompt", "fox"}, {"image", source_png}};
        body.update(invalid);
        rejects([&] { request("invalid-reference", body); });
    }
    rejects([&] {
        request(
            "missing-reference",
            {{"feature", "image"}, {"prompt", "fox"}, {"mode", "reference"}}
        );
    });
    auto unsupported = request(
        "unsupported-image",
        {{"feature", "image"},
         {"model_id", "inkling-2-mini-iq4-nl"},
         {"prompt", "mountain"}}
    );
    rejects([&] { prepare_task(unsupported, store, files, running); });
    auto chat = request(
        "chat",
        {{"feature", "llm"},
         {"model_id", "inkling-2-mini-iq4-nl"},
         {"messages", Json::array({{{"role", "user"}, {"text", "Hello"}}})}},
        "completion"
    );
    prepare_task(chat, store, files, running);
    assert(fs::is_empty(chat.workspace));
    assert(std::get<ChatRequest>(chat.input).messages[0].text == "Hello");
    files.cleanup(chat.id);
    auto load = request(
        "load", {{"feature", "llm"}, {"model_id", "inkling-2-mini-iq4-nl"}}, "load"
    );
    prepare_task(load, store, files, running);
    assert(load.context->effective == 4096);
    files.cleanup("load");
    load = request(
        "override",
        {{"feature", "llm"},
         {"model_id", "inkling-2-mini-iq4-nl"},
         {"context_limit", 8192}},
        "load"
    );
    prepare_task(load, store, files, running);
    assert(load.context->effective == 8192);
    assert(load.context->configured == 8192);
    files.cleanup("override");
    // Temporary per-load override does not mutate the saved 4096 context setting.
    load = request(
        "saved", {{"feature", "llm"}, {"model_id", "inkling-2-mini-iq4-nl"}}, "load"
    );
    prepare_task(load, store, files, running);
    assert(load.context->effective == 4096);
    files.cleanup("saved");
    load = request(
        "maximum",
        {{"feature", "llm"},
         {"model_id", "inkling-2-mini-iq4-nl"},
         {"context_limit", nullptr}},
        "load"
    );
    prepare_task(load, store, files, running);
    assert(load.context->effective == 65536);
    assert(!load.context->configured);
    files.cleanup("maximum");
    load = request(
        "bad",
        {{"feature", "llm"},
         {"model_id", "inkling-2-mini-iq4-nl"},
         {"context_limit", 2000000}},
        "load"
    );
    rejects([&] { prepare_task(load, store, files, running); });
    files.cleanup("bad");
    std::atomic_bool cancel{true};
    rejects([&] { prepare_task(image, store, files, cancel); });
    assert(!fs::exists(jobs / "image"));
}

void tokenizer_asset_units() {
    Directory tmp;
    const auto checkpoint = tmp.path / "speech";
    fs::create_directory(checkpoint);
    write_document(checkpoint / "vocab.json", {{"a", 0}, {"b", 1}, {"ab", 2}});
    write_document(
        checkpoint / "tokenizer_config.json",
        {{"added_tokens_decoder",
          {{"3",
            {{"content", "<special>"},
             {"single_word", false},
             {"lstrip", false},
             {"rstrip", false},
             {"normalized", false},
             {"special", true}}}}}}
    );
    bytes(checkpoint / "merges.txt", "#version: 0.2\na b\n");
    export_speech_tokenizer(checkpoint, tmp.path / "tokenizer", running);
    const auto tokenizer = read_document(tmp.path / "tokenizer/tokenizer.json");
    assert(tokenizer.at("model").at("merges")[0] == Json::array({"a", "b"}));
    assert(tokenizer.at("added_tokens")[0].at("id") == 3);
}

std::string qwen4exp_metadata(
    std::uint32_t nextn_layers = 1,
    std::uint32_t hc_count = 4,
    std::vector<std::int32_t> rope_sections = {11, 11, 10, 0},
    bool flip_recurrent = false,
    bool bad_compress_ratio = false
) {
    const std::uint32_t block_count = 40 + nextn_layers;
    GgufWriter w;
    w.string("general.architecture", "qwen4exp");
    for (const auto& [key, value] :
         std::initializer_list<std::pair<const char*, std::uint32_t>>{
             {"qwen4exp.block_count", block_count},
             {"qwen4exp.nextn_predict_layers", nextn_layers},
             {"qwen4exp.context_length", 1048576},
             {"qwen4exp.embedding_length", 2048},
             {"qwen4exp.attention.head_count", 16},
             {"qwen4exp.attention.head_count_kv", 2},
             {"qwen4exp.attention.key_length", 256},
             {"qwen4exp.attention.value_length", 256},
             {"qwen4exp.full_attention_interval", 4},
             {"qwen4exp.rope.dimension_count", 64},
             {"qwen4exp.expert_count", 256},
             {"qwen4exp.expert_used_count", 8},
             {"qwen4exp.expert_feed_forward_length", 512},
             {"qwen4exp.expert_shared_feed_forward_length", 512},
             {"qwen4exp.ssm.conv_kernel", 4},
             {"qwen4exp.ssm.state_size", 128},
             {"qwen4exp.ssm.group_count", 16},
             {"qwen4exp.ssm.time_step_rank", 32},
             {"qwen4exp.ssm.inner_size", 4096},
             {"qwen4exp.hyper_connection.count", hc_count},
             {"qwen4exp.hyper_connection.low_rank", 256},
             {"qwen4exp.attention.indexer.head_count", 4},
             {"qwen4exp.attention.indexer.key_length", 128},
             {"qwen4exp.attention.indexer.top_k", 2048},
             {"qwen4exp.ple.ngram_size", 3},
             {"qwen4exp.ple.heads_per_ngram", 8},
             {"qwen4exp.ple.conv_kernel", 4},
             {"qwen4exp.ple.eos_token_id", 248044},
             {"qwen4exp.ple.image_token_id", 248056},
             {"qwen4exp.embedding_length_per_layer_input", 128},
             {"tokenizer.ggml.eos_token_id", 248046}
         })
        w.u32(key, value);
    w.f32("qwen4exp.attention.layer_norm_rms_epsilon", 1e-6f);
    w.f32("qwen4exp.rope.freq_base", 10000000.0f);
    w.integers("qwen4exp.rope.dimension_sections", rope_sections);
    std::vector<bool> recr(block_count, false);
    std::vector<std::int32_t> ratios(block_count, 0);
    for (std::size_t il = 0; il < block_count; ++il) {
        const bool is_recr = il < 40 && ((il + 1) % 4 != 0);
        recr[il] = is_recr;
        ratios[il] = is_recr ? 0 : 4;
    }
    if (flip_recurrent)
        recr[3] = true;
    if (bad_compress_ratio)
        ratios[3] = 8;
    w.booleans("qwen4exp.attention.recurrent_layers", recr);
    w.integers("qwen4exp.attention.compress_ratios", ratios);
    w.integers("qwen4exp.ple.layers", {1});
    w.int64s(
        "qwen4exp.ple.layer_multipliers",
        {23703573157769LL, 20109073645365LL, 8052911324071LL}
    );
    w.integers(
        "qwen4exp.ple.head_offsets",
        {0,
         10000019,
         20000098,
         30000201,
         40000322,
         50000461,
         60000602,
         70000771,
         80000960,
         90001183,
         100001412,
         110001659,
         120001912,
         130002173,
         140002444,
         150002747}
    );
    w.integers(
        "qwen4exp.ple.head_vocab_sizes",
        {10000019,
         10000079,
         10000103,
         10000121,
         10000139,
         10000141,
         10000169,
         10000189,
         10000223,
         10000229,
         10000247,
         10000253,
         10000261,
         10000271,
         10000303,
         10000339}
    );
    w.string("tokenizer.ggml.model", "gpt2");
    w.string("tokenizer.ggml.pre", "qwen4");
    w.strings(
        "tokenizer.ggml.tokens",
        {"a",
         "b",
         "ab",
         "<|endoftext|>",
         "<|im_start|>",
         "<|im_end|>",
         "<think>",
         "</think>",
         "<tool_call>",
         "</tool_call>",
         "<|unused|>"}
    );
    w.integers("tokenizer.ggml.token_type", {1, 1, 1, 3, 3, 3, 3, 3, 3, 3, 5});
    w.strings("tokenizer.ggml.merges", {"a b"});
    return w.finish();
}

void qwen4exp_metadata_and_assets_units() {
    // Valid 41-layer (with MTP) and 40-layer (without MTP) checkpoints prepare cleanly.
    for (const std::uint32_t nextn : {1u, 0u}) {
        Directory tmp;
        bytes(tmp.path / "qwen4.gguf", qwen4exp_metadata(nextn));
        prepare_gguf_assets(tmp.path, "qwen4.gguf", running);
        const auto cfg = read_document(tmp.path / "config.json");
        assert(cfg.at("model_type") == "qwen4exp");
        assert(cfg.at("kadan_checkpoint_format") == "gguf");
        assert(cfg.at("max_position_embeddings") == 1048576);
        const auto tok = read_document(tmp.path / "tokenizer.json");
        assert(tok.at("model").at("ignore_merges") == true);
        assert(tok.at("added_tokens").size() == 7);
        assert(tok.at("added_tokens")[3].at("content") == "<think>");
        assert(tok.at("added_tokens")[4].at("content") == "</think>");
        assert(tok.at("added_tokens")[5].at("content") == "<tool_call>");
        assert(tok.at("added_tokens")[6].at("content") == "</tool_call>");
    }

    // Invalid metadata contracts are rejected with HTTP 422.
    const std::vector<std::string> invalid_cases{
        qwen4exp_metadata(2),                            // nextn > 1
        qwen4exp_metadata(1, 2),                         // wrong hc_count
        qwen4exp_metadata(1, 4, {12, 10, 10, 0}),        // wrong rope sections
        qwen4exp_metadata(1, 4, {11, 11, 10, 0}, true),  // wrong recurrent pattern
        qwen4exp_metadata(1, 4, {11, 11, 10, 0}, false, true)  // wrong compress ratio
    };
    for (const auto& payload : invalid_cases) {
        Directory tmp;
        bytes(tmp.path / "bad.gguf", payload);
        bool rejected_422 = false;
        try {
            prepare_gguf_assets(tmp.path, "bad.gguf", running);
        } catch (const RequestError& err) {
            rejected_422 = (err.status == 422);
        }
        assert(rejected_422);
    }
}

void qwen4_shared_file_dedup_and_selection_units() {
    Directory tmp;
    const auto data = tmp.path / "data";
    const auto root = tmp.path / "models";
    const auto upstream = tmp.path / "upstream";

    // Build two synthetic 3-file Qwen4 GGUF catalog entries sharing backbone + mmproj
    // while differing in companion engram-*.gguf_file (metadata-only, no inference).
    const std::string backbone_bytes = qwen4exp_metadata(1);
    const std::string engram_q4_bytes = "synthetic-engram-iq4-nl-payload-1234567890";
    const std::string engram_q8_bytes =
        "synthetic-engram-q8-0-payload-abcdefghijklmnopqrstuvwxyz0123456789";
    const std::string mmproj_bytes = "synthetic-mmproj-bf16-payload-shared-across-6";

    const auto m_v1 = local_manifest(
        upstream / "v1",
        {{"Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf", backbone_bytes},
         {"Qwen4-35B-A3B-engram-IQ4_NL.gguf_file", engram_q4_bytes},
         {"mmproj-BF16.gguf", mmproj_bytes}}
    );
    const auto m_v2 = local_manifest(
        upstream / "v2",
        {{"Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf", backbone_bytes},
         {"Qwen4-35B-A3B-engram-Q8_0.gguf_file", engram_q8_bytes},
         {"mmproj-BF16.gguf", mmproj_bytes}}
    );

    // Ensure backbone is manifest[0] (ModelStore requires manifest.front().name ==
    // asset_name).
    auto make_gguf_entry = [&](const std::string& id, const Json& unsorted) {
        Json ordered = Json::array();
        for (const auto& f : unsorted)
            if (f.at("name") == "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf")
                ordered.push_back(f);
        for (const auto& f : unsorted)
            if (f.at("name") != "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf")
                ordered.push_back(f);
        Json req = Json::array();
        std::uint64_t total = 0;
        for (const auto& f : ordered) {
            req.push_back(f.at("name"));
            total += f.at("size").get<std::uint64_t>();
        }
        return Json{
            {"id", id},
            {"repo_id", "unsloth/Qwen4-35B-A3B-GGUF"},
            {"revision", "3260a77d6f04ad2a5b227b1915b6a1d148140fad"},
            {"license", "apache-2.0"},
            {"estimated_bytes", total},
            {"kind", "llm"},
            {"layout", "gguf"},
            {"inference_available", true},
            {"asset_name", "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"},
            {"required_files", req},
            {"manifest", ordered}
        };
    };

    catalog(
        data,
        Json::array(
            {make_gguf_entry("qwen4-35b-q4-engram-q4", m_v1),
             make_gguf_entry("qwen4-35b-q4-engram-q8", m_v2)}
        )
    );

    const std::map<std::string, std::string> payloads{
        {"https://unit.invalid/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf",
         backbone_bytes},
        {"https://unit.invalid/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file", engram_q4_bytes},
        {"https://unit.invalid/Qwen4-35B-A3B-engram-Q8_0.gguf_file", engram_q8_bytes},
        {"https://unit.invalid/mmproj-BF16.gguf", mmproj_bytes}
    };
    std::vector<std::string> fetched_urls;
    auto fetch = [&](const std::string& url,
                     const std::function<void(std::string_view)>& sink,
                     const std::atomic_bool&,
                     bool,
                     std::uint64_t offset) -> std::int64_t {
        fetched_urls.push_back(url);
        const auto& body = payloads.at(url);
        assert(offset <= body.size());
        sink(std::string_view(body).substr(offset));
        return std::int64_t(body.size() - offset);
    };

    ModelStore store(root, data, fetch);
    const std::uint64_t full_v1 =
        backbone_bytes.size() + engram_q4_bytes.size() + mmproj_bytes.size();
    const std::uint64_t full_v2 =
        backbone_bytes.size() + engram_q8_bytes.size() + mmproj_bytes.size();
    assert(store.remaining_download_bytes("qwen4-35b-q4-engram-q4") == full_v1);
    assert(store.remaining_download_bytes("qwen4-35b-q4-engram-q8") == full_v2);

    // 1. Acquire v1: fetches all 3 files and derives config.json + tokenizer.json.
    const auto p_v1 = store.acquire("qwen4-35b-q4-engram-q4", running);
    assert(fetched_urls.size() == 3);
    assert(store.complete(store.entry("qwen4-35b-q4-engram-q4")));
    assert(store.remaining_download_bytes("qwen4-35b-q4-engram-q4") == 0);
    assert(fs::exists(p_v1 / "config.json") && fs::exists(p_v1 / "tokenizer.json"));

    // 2. Remaining download bytes for v2 must ONLY count the unshared engram_q8 file!
    assert(
        store.remaining_download_bytes("qwen4-35b-q4-engram-q8")
        == engram_q8_bytes.size()
    );
    store.set_selected_llm_id("qwen4-35b-q4-engram-q8");
    const auto status_v2 = store.status();
    assert(status_v2.at("selected_model_id") == "qwen4-35b-q4-engram-q8");
    assert(
        status_v2.at("models").at(0).at("remaining_download_bytes")
        == engram_q8_bytes.size()
    );

    // 3. Acquire v2: MUST reuse backbone + mmproj via hard link (zero symlinks) and
    //    fetch ONLY the unique engram_q8 file!
    fetched_urls.clear();
    const auto p_v2 = store.acquire("qwen4-35b-q4-engram-q8", running);
    assert(fetched_urls.size() == 1);
    assert(
        fetched_urls[0] == "https://unit.invalid/Qwen4-35B-A3B-engram-Q8_0.gguf_file"
    );
    assert(store.complete(store.entry("qwen4-35b-q4-engram-q8")));
    assert(store.remaining_download_bytes("qwen4-35b-q4-engram-q8") == 0);
    assert(fs::exists(p_v2 / "config.json") && fs::exists(p_v2 / "tokenizer.json"));
    for (const auto* shared_name :
         {"Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf", "mmproj-BF16.gguf"}) {
        assert(!fs::is_symlink(p_v1 / shared_name));
        assert(!fs::is_symlink(p_v2 / shared_name));
        assert(fs::equivalent(p_v1 / shared_name, p_v2 / shared_name));
    }

    // 4. Safe deletion/pruning: removing v1 must NOT break hard-linked sibling v2!
    assert(store.remove("qwen4-35b-q4-engram-q4"));
    assert(!store.remove("qwen4-35b-q4-engram-q4"));
    assert(!store.complete(store.entry("qwen4-35b-q4-engram-q4")));
    assert(store.complete(store.entry("qwen4-35b-q4-engram-q8")));
    assert(store.require_local("qwen4-35b-q4-engram-q8", running) == p_v2);
    assert(
        file_digest(p_v2 / "mmproj-BF16.gguf", running)
        == file_digest(upstream / "v2" / "mmproj-BF16.gguf", running)
    );
    assert(
        store.remaining_download_bytes("qwen4-35b-q4-engram-q4")
        == engram_q4_bytes.size()
    );

    // 5. Corrupt sibling safety: if v2's mmproj is tampered with on disk, acquiring
    //    v1 must reject the bad digest and re-download mmproj cleanly via Fetch!
    {
        std::string tampered = mmproj_bytes;
        tampered[0] ^= 0x5a;
        bytes(p_v2 / "mmproj-BF16.gguf", tampered);
        fetched_urls.clear();
        const auto p_v1_again = store.acquire("qwen4-35b-q4-engram-q4", running);
        assert(
            fetched_urls.size() == 2
        );  // engram_q4 + re-fetched mmproj (backbone still deduped!)
        assert(
            file_digest(p_v1_again / "mmproj-BF16.gguf", running)
            == file_digest(upstream / "v1" / "mmproj-BF16.gguf", running)
        );
    }

    // 6. `llm-selection.json`, `HIKARI_LLM_MODEL`, and `HIKARI_LLM_PATH` persistence
    //    across all 6 Qwen 4 IDs and all 4 Inkling IDs using the real catalog!
    {
        Directory sel_tmp;
        unset_env("HIKARI_LLM_MODEL");
        unset_env("HIKARI_LLM_PATH");
        unset_env("HIKARI_LLM_QUANT");

        ModelStore prod(sel_tmp.path / "models", worker_data_directory());
        assert(prod.selected_llm_id() == "inkling-2-mini-iq4-nl");

        // HIKARI_LLM_MODEL selects any Qwen 4 variant when llm-selection.json is
        // absent.
        set_env("HIKARI_LLM_MODEL", "qwen4-35b-q4-engram-q8");
        assert(prod.selected_llm_id() == "qwen4-35b-q4-engram-q8");
        set_env("HIKARI_LLM_MODEL", "unknown-llm-id");
        rejects([&] { (void)prod.selected_llm_id(); });
        unset_env("HIKARI_LLM_MODEL");

        // Persisting via set_selected_llm_id survives reopen for every supported LLM
        // ID.
        for (const auto* id :
             {"qwen4-35b-q2-engram-q4",
              "qwen4-35b-q2-engram-q8",
              "qwen4-35b-q4-engram-q4",
              "qwen4-35b-q4-engram-q8",
              "qwen4-35b-q8-engram-q4",
              "qwen4-35b-q8-engram-q8",
              "inkling-2-mini-iq4-nl",
              "inkling-2-mini-q8-0"}) {
            prod.set_selected_llm_id(id);
            ModelStore reopened(sel_tmp.path / "models", worker_data_directory());
            assert(reopened.selected_llm_id() == id);
            assert(reopened.status().at("selected_model_id") == id);
        }
        rejects([&] { prod.set_selected_llm_id("flux.2-klein-4b"); });
        rejects([&] { prod.set_selected_llm_id("not-a-model"); });

        // HIKARI_LLM_PATH resolves require_local to an external local GGUF directory.
        const auto ext_dir = sel_tmp.path / "external-qwen4";
        bytes(ext_dir / "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf", backbone_bytes);
        prod.set_selected_llm_id("qwen4-35b-q4-engram-q8");
        set_env("HIKARI_LLM_PATH", ext_dir.string().c_str());
        assert(prod.require_local("qwen4-35b-q4-engram-q8", running) == ext_dir);
        assert(
            fs::exists(ext_dir / "config.json")
            && fs::exists(ext_dir / "tokenizer.json")
        );
        unset_env("HIKARI_LLM_PATH");
    }
}

std::string qwen4exp_gguf_with_mtp_payload(
    std::string trunk_payload,
    std::string mtp_a_payload,
    std::string mtp_b_payload,
    std::string tail_payload
) {
    GgufWriter w;
    w.string("general.architecture", "qwen4exp");
    for (const auto& [key, value] : std::vector<std::pair<const char*, std::uint32_t>>{
             {"qwen4exp.block_count", 41u},
             {"qwen4exp.nextn_predict_layers", 1u},
             {"qwen4exp.context_length", 1048576},
             {"qwen4exp.embedding_length", 2048},
             {"qwen4exp.attention.head_count", 16},
             {"qwen4exp.attention.head_count_kv", 2},
             {"qwen4exp.attention.key_length", 256},
             {"qwen4exp.attention.value_length", 256},
             {"qwen4exp.rope.dimension_count", 64},
             {"qwen4exp.expert_count", 256},
             {"qwen4exp.expert_used_count", 8},
             {"qwen4exp.expert_feed_forward_length", 512},
             {"qwen4exp.expert_shared_feed_forward_length", 512},
             {"qwen4exp.ssm.conv_kernel", 4},
             {"qwen4exp.ssm.state_size", 128},
             {"qwen4exp.ssm.group_count", 16},
             {"qwen4exp.ssm.time_step_rank", 32},
             {"qwen4exp.ssm.inner_size", 4096},
             {"qwen4exp.hyper_connection.count", 4},
             {"qwen4exp.hyper_connection.low_rank", 256},
             {"qwen4exp.attention.indexer.head_count", 4},
             {"qwen4exp.attention.indexer.key_length", 128},
             {"qwen4exp.attention.indexer.top_k", 2048},
             {"qwen4exp.ple.ngram_size", 3},
             {"qwen4exp.ple.heads_per_ngram", 8},
             {"qwen4exp.ple.conv_kernel", 4},
             {"qwen4exp.ple.eos_token_id", 248044},
             {"qwen4exp.ple.image_token_id", 248056},
             {"qwen4exp.embedding_length_per_layer_input", 128},
             {"tokenizer.ggml.eos_token_id", 248046}
         })
        w.u32(key, value);
    w.f32("qwen4exp.attention.layer_norm_rms_epsilon", 1e-6f);
    w.f32("qwen4exp.rope.freq_base", 10000000.0f);
    w.integers("qwen4exp.rope.dimension_sections", {11, 11, 10, 0});
    std::vector<bool> recr(41, false);
    std::vector<std::int32_t> ratios(41, 0);
    for (std::size_t il = 0; il < 41; ++il) {
        const bool is_recr = il < 40 && ((il + 1) % 4 != 0);
        recr[il] = is_recr;
        ratios[il] = is_recr ? 0 : 4;
    }
    w.booleans("qwen4exp.attention.recurrent_layers", recr);
    w.integers("qwen4exp.attention.compress_ratios", ratios);
    w.integers("qwen4exp.ple.layers", {1});
    w.int64s(
        "qwen4exp.ple.layer_multipliers",
        {23703573157769LL, 20109073645365LL, 8052911324071LL}
    );
    w.integers(
        "qwen4exp.ple.head_offsets",
        {0,
         10000019,
         20000098,
         30000201,
         40000322,
         50000461,
         60000602,
         70000771,
         80000960,
         90001183,
         100001412,
         110001659,
         120001912,
         130002173,
         140002444,
         150002747}
    );
    w.integers(
        "qwen4exp.ple.head_vocab_sizes",
        {10000019,
         10000079,
         10000103,
         10000121,
         10000139,
         10000141,
         10000169,
         10000189,
         10000223,
         10000229,
         10000247,
         10000253,
         10000261,
         10000271,
         10000303,
         10000339}
    );
    w.string("tokenizer.ggml.model", "gpt2");
    w.string("tokenizer.ggml.pre", "qwen4");
    w.strings(
        "tokenizer.ggml.tokens",
        {"a",
         "b",
         "ab",
         "<|endoftext|>",
         "<|im_start|>",
         "<|im_end|>",
         "<think>",
         "</think>",
         "<tool_call>",
         "</tool_call>",
         "<|unused|>"}
    );
    w.integers("tokenizer.ggml.token_type", {1, 1, 1, 3, 3, 3, 3, 3, 3, 3, 5});
    w.strings("tokenizer.ggml.merges", {"a b"});
    w.f32_tensor("blk.0.attn_q.weight", std::move(trunk_payload));
    w.f32_tensor("blk.40.attn_k.weight", std::move(mtp_a_payload));
    w.f32_tensor("blk.40.nextn.hnorm.weight", std::move(mtp_b_payload));
    w.f32_tensor("output.weight", std::move(tail_payload));
    return w.finish();
}

void qwen4_revision_upgrade_and_mtp_graft_units() {
    Directory tmp;
    const auto data = tmp.path / "data";
    const auto root = tmp.path / "models";
    const auto upstream = tmp.path / "upstream";

    // Make trunk + tail comfortably larger than header + blk.40 so grafting saves
    // bytes.
    const std::string trunk_bytes(8192, 'T');
    const std::string tail_bytes(4096, 'O');
    const std::string old_mtp_a(512, 'A');
    const std::string old_mtp_b(256, 'B');
    const std::string new_mtp_a(512, 'X');
    const std::string new_mtp_b(256, 'Y');

    const std::string old_gguf =
        qwen4exp_gguf_with_mtp_payload(trunk_bytes, old_mtp_a, old_mtp_b, tail_bytes);
    const std::string new_gguf =
        qwen4exp_gguf_with_mtp_payload(trunk_bytes, new_mtp_a, new_mtp_b, tail_bytes);
    assert(old_gguf.size() == new_gguf.size());
    assert(old_gguf != new_gguf);

    const std::string engram_q4 = "engram-iq4-nl-unchanged-bytes-0123456789";
    const std::string engram_q8 = "engram-q8-0-unchanged-bytes-abcdefghijkl";
    const std::string mmproj = "mmproj-bf16-unchanged-bytes-zyxwvutsrqpo";

    const std::string old_rev = "3ef64303abd0e81681d257437fc35d1ab0d49519";
    const std::string new_rev = "3260a77d6f04ad2a5b227b1915b6a1d148140fad";

    auto make_entry =
        [&](const std::string& id, const std::string& rev, const Json& unsorted) {
            Json ordered = Json::array();
            for (const auto& f : unsorted)
                if (f.at("name") == "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf")
                    ordered.push_back(f);
            for (const auto& f : unsorted)
                if (f.at("name") != "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf")
                    ordered.push_back(f);
            Json req = Json::array();
            std::uint64_t total = 0;
            for (const auto& f : ordered) {
                req.push_back(f.at("name"));
                total += f.at("size").get<std::uint64_t>();
            }
            return Json{
                {"id", id},
                {"repo_id", "unsloth/Qwen4-35B-A3B-GGUF"},
                {"revision", rev},
                {"license", "apache-2.0"},
                {"estimated_bytes", total},
                {"kind", "llm"},
                {"layout", "gguf"},
                {"inference_available", true},
                {"asset_name", "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"},
                {"required_files", req},
                {"manifest", ordered}
            };
        };

    const auto old_m_q4 = local_manifest(
        upstream / "old-q4",
        {{"Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf", old_gguf},
         {"Qwen4-35B-A3B-engram-IQ4_NL.gguf_file", engram_q4},
         {"mmproj-BF16.gguf", mmproj}}
    );
    const auto old_m_q8 = local_manifest(
        upstream / "old-q8",
        {{"Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf", old_gguf},
         {"Qwen4-35B-A3B-engram-Q8_0.gguf_file", engram_q8},
         {"mmproj-BF16.gguf", mmproj}}
    );
    const auto new_m_q4 = local_manifest(
        upstream / "new-q4",
        {{"Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf", new_gguf},
         {"Qwen4-35B-A3B-engram-IQ4_NL.gguf_file", engram_q4},
         {"mmproj-BF16.gguf", mmproj}}
    );
    const auto new_m_q8 = local_manifest(
        upstream / "new-q8",
        {{"Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf", new_gguf},
         {"Qwen4-35B-A3B-engram-Q8_0.gguf_file", engram_q8},
         {"mmproj-BF16.gguf", mmproj}}
    );

    // 1. Seed BOTH variants at old_rev.
    catalog(
        data,
        Json::array(
            {make_entry("qwen4-35b-q4-engram-q4", old_rev, old_m_q4),
             make_entry("qwen4-35b-q4-engram-q8", old_rev, old_m_q8)}
        )
    );
    const std::map<std::string, std::string> old_payloads{
        {"https://unit.invalid/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf", old_gguf},
        {"https://unit.invalid/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file", engram_q4},
        {"https://unit.invalid/Qwen4-35B-A3B-engram-Q8_0.gguf_file", engram_q8},
        {"https://unit.invalid/mmproj-BF16.gguf", mmproj}
    };
    auto old_fetch = [&](const std::string& url,
                         const std::function<void(std::string_view)>& sink,
                         const std::atomic_bool&,
                         bool,
                         std::uint64_t offset) -> std::int64_t {
        const auto& body = old_payloads.at(url);
        sink(std::string_view(body).substr(offset));
        return std::int64_t(body.size() - offset);
    };
    ModelStore old_store(root, data, old_fetch);
    const auto old_q4_dir = old_store.acquire("qwen4-35b-q4-engram-q4", running);
    const auto old_q8_dir = old_store.acquire("qwen4-35b-q4-engram-q8", running);
    assert(fs::exists(old_q4_dir / "complete.json"));
    assert(fs::exists(old_q8_dir / "complete.json"));

    // 2. Bump catalog to new_rev.
    catalog(
        data,
        Json::array(
            {make_entry("qwen4-35b-q4-engram-q4", new_rev, new_m_q4),
             make_entry("qwen4-35b-q4-engram-q8", new_rev, new_m_q8)}
        )
    );
    const std::map<std::string, std::string> new_payloads{
        {"https://unit.invalid/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf", new_gguf},
        {"https://unit.invalid/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file", engram_q4},
        {"https://unit.invalid/Qwen4-35B-A3B-engram-Q8_0.gguf_file", engram_q8},
        {"https://unit.invalid/mmproj-BF16.gguf", mmproj}
    };
    std::vector<std::string> full_fetches;
    std::vector<std::pair<std::uint64_t, std::uint64_t>> range_fetches;
    auto new_fetch = [&](const std::string& url,
                         const std::function<void(std::string_view)>& sink,
                         const std::atomic_bool&,
                         bool,
                         std::uint64_t offset) -> std::int64_t {
        full_fetches.push_back(url);
        const auto& body = new_payloads.at(url);
        sink(std::string_view(body).substr(offset));
        return std::int64_t(body.size() - offset);
    };
    auto new_range_fetch = [&](const std::string& url,
                               std::uint64_t start,
                               std::uint64_t end_excl,
                               const std::function<void(std::string_view)>& sink,
                               const std::atomic_bool&) -> bool {
        range_fetches.emplace_back(start, end_excl);
        const auto& body = new_payloads.at(url);
        if (end_excl > body.size() || start >= end_excl)
            return false;
        sink(std::string_view(body).substr(start, end_excl - start));
        return true;
    };

    ModelStore new_store(root, data, new_fetch, {}, new_range_fetch);
    const auto rem_q8 = new_store.remaining_download_bytes("qwen4-35b-q4-engram-q8");
    // Must reuse engram_q8 + mmproj (0 bytes) and estimate only header + blk.40 slice.
    assert(rem_q8 > 0 && rem_q8 < new_gguf.size());

    // Upgrade q4-engram-q8 via verified blk.40 byte-range grafting.
    const auto new_q8_dir = new_store.acquire("qwen4-35b-q4-engram-q8", running);
    assert(full_fetches.empty());
    assert(range_fetches.size() == 2);  // [0, header_end) + [lo, hi)
    assert(range_fetches[0].first == 0);
    assert(
        (range_fetches[0].second - range_fetches[0].first)
            + (range_fetches[1].second - range_fetches[1].first)
        == rem_q8
    );
    assert(
        file_digest(
            new_q8_dir / "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf", running
        )
        == file_digest(
            upstream / "new-q8" / "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf",
            running
        )
    );
    assert(new_store.complete(new_store.entry("qwen4-35b-q4-engram-q8")));
    // Superseded directory of upgraded model ID is pruned; sibling variant stays
    // intact!
    assert(!fs::exists(old_q8_dir));
    assert(fs::exists(old_q4_dir));
    // Old hardlinked shard in untouched sibling variant must NOT be mutated!
    assert(
        file_digest(
            old_q4_dir / "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf", running
        )
        == file_digest(
            upstream / "old-q4" / "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf",
            running
        )
    );

    // 3. Upgrading sibling q4-engram-q4 now downloads 0 bytes (reuses upgraded GGUF
    //    from q4-engram-q8-new + unchanged engram_q4 from q4-engram-q4-old + mmproj)
    //    and prunes old_q4_dir!
    assert(new_store.remaining_download_bytes("qwen4-35b-q4-engram-q4") == 0);
    range_fetches.clear();
    const auto new_q4_dir = new_store.acquire("qwen4-35b-q4-engram-q4", running);
    assert(full_fetches.empty());
    assert(range_fetches.empty());
    assert(new_store.complete(new_store.entry("qwen4-35b-q4-engram-q4")));
    assert(!fs::exists(old_q4_dir));
    assert(
        fs::equivalent(
            new_q4_dir / "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf",
            new_q8_dir / "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"
        )
    );

    // 4. Graft fallback safety: range failure, header mismatch, or trunk mismatch
    //    must cleanly discard .graft.tmp and fall back to full download.
    for (int mode = 0; mode < 3; ++mode) {
        Directory fb_tmp;
        const auto fb_data = fb_tmp.path / "data";
        const auto fb_root = fb_tmp.path / "models";
        catalog(
            fb_data,
            Json::array({make_entry("qwen4-35b-q4-engram-q8", old_rev, old_m_q8)})
        );
        ModelStore seed_store(fb_root, fb_data, old_fetch);
        const auto fb_old_dir = seed_store.acquire("qwen4-35b-q4-engram-q8", running);
        assert(fs::exists(fb_old_dir));

        const std::string changed_trunk_gguf = qwen4exp_gguf_with_mtp_payload(
            std::string(8192, 'Z'), new_mtp_a, new_mtp_b, tail_bytes
        );
        const auto fb_new_gguf = (mode == 2) ? changed_trunk_gguf : new_gguf;
        const auto fb_new_m = local_manifest(
            fb_tmp.path / "up",
            {{"Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf", fb_new_gguf},
             {"Qwen4-35B-A3B-engram-Q8_0.gguf_file", engram_q8},
             {"mmproj-BF16.gguf", mmproj}}
        );
        catalog(
            fb_data,
            Json::array({make_entry("qwen4-35b-q4-engram-q8", new_rev, fb_new_m)})
        );
        std::vector<std::string> fb_full;
        auto fb_fetch = [&](const std::string& url,
                            const std::function<void(std::string_view)>& sink,
                            const std::atomic_bool&,
                            bool,
                            std::uint64_t offset) -> std::int64_t {
            fb_full.push_back(url);
            const std::string& body = url.ends_with(".gguf")        ? fb_new_gguf
                                      : url.ends_with(".gguf_file") ? engram_q8
                                                                    : mmproj;
            sink(std::string_view(body).substr(offset));
            return std::int64_t(body.size() - offset);
        };
        auto fb_range = [&](const std::string&,
                            std::uint64_t start,
                            std::uint64_t end_excl,
                            const std::function<void(std::string_view)>& sink,
                            const std::atomic_bool&) -> bool {
            if (mode == 0)
                return false;  // server refused Range (non-206)
            std::string chunk = fb_new_gguf.substr(start, end_excl - start);
            if (mode == 1 && start == 0 && !chunk.empty())
                chunk[chunk.size() - 1] ^= 0x55;  // header mismatch
            sink(chunk);
            return true;
        };
        ModelStore fb_store(fb_root, fb_data, fb_fetch, {}, fb_range);
        const auto fb_new_dir = fb_store.acquire("qwen4-35b-q4-engram-q8", running);
        // Must have fallen back ONLY for the primary .gguf (engram & mmproj still
        // reused!)
        assert(fb_full.size() == 1);
        assert(fb_full[0].ends_with("Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"));
        assert(fb_store.complete(fb_store.entry("qwen4-35b-q4-engram-q8")));
        assert(!fs::exists(
            fb_new_dir / "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf.graft.tmp"
        ));
        assert(!fs::exists(fb_old_dir));
    }

    // 5. Cancellation during graft discards temporary file cleanly and throws 499.
    {
        Directory c_tmp;
        const auto c_data = c_tmp.path / "data";
        const auto c_root = c_tmp.path / "models";
        catalog(
            c_data,
            Json::array({make_entry("qwen4-35b-q4-engram-q8", old_rev, old_m_q8)})
        );
        ModelStore seed_store(c_root, c_data, old_fetch);
        (void)seed_store.acquire("qwen4-35b-q4-engram-q8", running);
        catalog(
            c_data,
            Json::array({make_entry("qwen4-35b-q4-engram-q8", new_rev, new_m_q8)})
        );
        std::atomic_bool stop{false};
        auto c_range = [&](const std::string&,
                           std::uint64_t start,
                           std::uint64_t end_excl,
                           const std::function<void(std::string_view)>& sink,
                           const std::atomic_bool&) -> bool {
            if (start == 0) {
                sink(std::string_view(new_gguf).substr(0, end_excl));
                return true;
            }
            stop.store(true);
            sink(std::string_view(new_gguf).substr(start, 16));
            return true;
        };
        ModelStore c_store(c_root, c_data, new_fetch, {}, c_range);
        bool cancelled_499 = false;
        try {
            (void)c_store.acquire("qwen4-35b-q4-engram-q8", stop);
        } catch (const RequestError& err) {
            cancelled_499 = (err.status == 499);
        }
        assert(cancelled_499);
        assert(!fs::exists(
            c_root / ".qwen4-35b-q4-engram-q8.partial"
            / "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf.graft.tmp"
        ));
    }
}

void inkling_mtp_upgrade_and_requirement_units() {
    Directory tmp;
    const auto data = tmp.path / "data";
    const auto root = tmp.path / "models";
    const auto upstream = tmp.path / "upstream";

    const std::string backbone_bytes = inkling2_loop_metadata(true);
    const std::string mmproj_bytes = "synthetic-inkling-mmproj-bf16-payload";
    const std::string mtp_bytes(4096, 'M');

    const auto m_v1 = local_manifest(
        upstream / "v1",
        {{"Inkling-2-Mini-IQ4_NL.gguf", backbone_bytes},
         {"mmproj-BF16.gguf", mmproj_bytes}}
    );
    const auto m_v2 = local_manifest(
        upstream / "v2",
        {{"Inkling-2-Mini-IQ4_NL.gguf", backbone_bytes},
         {"mmproj-BF16.gguf", mmproj_bytes},
         {"mtp.safetensors", mtp_bytes}}
    );

    auto make_inkling_entry = [&](const std::string& revision, const Json& unsorted) {
        Json ordered = Json::array();
        for (const auto& f : unsorted)
            if (f.at("name") == "Inkling-2-Mini-IQ4_NL.gguf")
                ordered.push_back(f);
        for (const auto& f : unsorted)
            if (f.at("name") != "Inkling-2-Mini-IQ4_NL.gguf")
                ordered.push_back(f);
        Json req = Json::array();
        std::uint64_t total = 0;
        for (const auto& f : ordered) {
            req.push_back(f.at("name"));
            total += f.at("size").get<std::uint64_t>();
        }
        return Json{
            {"id", "inkling-2-mini-iq4-nl"},
            {"repo_id", "unsloth/Inkling-2-Mini-GGUF"},
            {"revision", revision},
            {"license", "apache-2.0"},
            {"estimated_bytes", total},
            {"kind", "llm"},
            {"layout", "gguf"},
            {"inference_available", true},
            {"asset_name", "Inkling-2-Mini-IQ4_NL.gguf"},
            {"required_files", req},
            {"manifest", ordered}
        };
    };

    const std::map<std::string, std::string> payloads{
        {"https://unit.invalid/Inkling-2-Mini-IQ4_NL.gguf", backbone_bytes},
        {"https://unit.invalid/mmproj-BF16.gguf", mmproj_bytes},
        {"https://unit.invalid/mtp.safetensors", mtp_bytes}
    };
    std::vector<std::string> fetched_urls;
    auto fetch = [&](const std::string& url,
                     const std::function<void(std::string_view)>& sink,
                     const std::atomic_bool&,
                     bool,
                     std::uint64_t offset) -> std::int64_t {
        fetched_urls.push_back(url);
        const auto& body = payloads.at(url);
        assert(offset <= body.size());
        sink(std::string_view(body).substr(offset));
        return std::int64_t(body.size() - offset);
    };

    // 1. Pre-download worker_requirement before vs after adding mtp.safetensors:
    //    minimum host/device requirements stay fixed while preferred bytes grow
    //    by mtp.safetensors (optional drafter never raises minimum admission).
    const std::string old_rev = "e8a2cecf0e78914f07cc27b9be711a9b2c7561d9";
    const std::string new_rev = old_rev + "-mtp1";
    const auto empty_root = tmp.path / "empty-models";
    catalog(data, Json::array({make_inkling_entry(old_rev, m_v1)}));
    ModelStore empty_v1(empty_root, data, fetch);
    const auto req_without_mtp =
        worker_requirement(kadan::Workload::llm, "inkling-2-mini-iq4-nl", empty_v1);

    // 2. Acquire v1 (pre-MTP revision: GGUF + mmproj only).
    ModelStore store_v1(root, data, fetch);
    const auto p_v1 = store_v1.acquire("inkling-2-mini-iq4-nl", running);
    assert(fetched_urls.size() == 2);
    assert(fs::exists(p_v1 / "complete.json"));

    // Place an unrelated directory in `root` to confirm pruning only removes
    // superseded revisions of the same model ID.
    const auto unrelated = root / "other-model-rev1";
    bytes(unrelated / "complete.json", R"({"revision":"rev1","files":[]})");

    // 3. Upgrade catalog to v2 (adds mtp.safetensors): remaining bytes must count
    //    ONLY mtp.safetensors, and acquire must reuse GGUF + mmproj without
    //    re-downloading them, then prune the superseded v1 directory.
    catalog(data, Json::array({make_inkling_entry(new_rev, m_v2)}));
    ModelStore empty_v2(empty_root, data, fetch);
    const auto req_with_mtp =
        worker_requirement(kadan::Workload::llm, "inkling-2-mini-iq4-nl", empty_v2);
    assert(req_with_mtp.at("minimum") == req_without_mtp.at("minimum"));
    assert(
        req_with_mtp.at("preferred").at(0).get<kadan::Bytes>()
        == req_without_mtp.at("preferred").at(0).get<kadan::Bytes>() + mtp_bytes.size()
    );
    assert(
        req_with_mtp.at("preferred").at(1).get<kadan::Bytes>()
        == req_without_mtp.at("preferred").at(1).get<kadan::Bytes>() + mtp_bytes.size()
    );

    ModelStore store_v2(root, data, fetch);
    assert(
        store_v2.remaining_download_bytes("inkling-2-mini-iq4-nl") == mtp_bytes.size()
    );

    fetched_urls.clear();
    const auto p_v2 = store_v2.acquire("inkling-2-mini-iq4-nl", running);
    assert(fetched_urls.size() == 1);
    assert(fetched_urls[0] == "https://unit.invalid/mtp.safetensors");
    assert(p_v2 == root / ("inkling-2-mini-iq4-nl-" + new_rev));
    assert(store_v2.complete(store_v2.entry("inkling-2-mini-iq4-nl")));
    assert(store_v2.remaining_download_bytes("inkling-2-mini-iq4-nl") == 0);
    assert(!fs::is_symlink(p_v2 / "Inkling-2-Mini-IQ4_NL.gguf"));
    assert(!fs::is_symlink(p_v2 / "mmproj-BF16.gguf"));
    assert(!fs::is_symlink(p_v2 / "mtp.safetensors"));
    assert(
        file_digest(p_v2 / "Inkling-2-Mini-IQ4_NL.gguf", running)
        == file_digest(upstream / "v1" / "Inkling-2-Mini-IQ4_NL.gguf", running)
    );
    assert(
        file_digest(p_v2 / "mtp.safetensors", running)
        == file_digest(upstream / "v2" / "mtp.safetensors", running)
    );
    assert(!fs::exists(p_v1));
    assert(fs::exists(unrelated / "complete.json"));
}
}  // namespace

#ifdef _WIN32
int wmain(int argc, wchar_t** argv) {
    if (argc == 7 && std::wstring_view(argv[1]) == L"--shared-settings-worker") {
        const fs::path root(argv[2]);
        const std::wstring model_w(argv[3]);
        const std::string model(model_w.begin(), model_w.end());
        const std::size_t index = std::stoull(argv[4]);
        const HANDLE ready = OpenEventW(EVENT_MODIFY_STATE, FALSE, argv[5]);
        const HANDLE start = OpenEventW(SYNCHRONIZE, FALSE, argv[6]);
        if (ready == nullptr || start == nullptr)
            return 1;
        const bool ok =
            SetEvent(ready) && WaitForSingleObject(start, 30000) == WAIT_OBJECT_0;
        CloseHandle(ready);
        CloseHandle(start);
        if (!ok)
            return 1;
        try {
            ModelStore worker(root, worker_data_directory());
            for (int repeat = 0; repeat < 10; ++repeat) {
                worker.set_context(model, 4096 + index);
            }
            return 0;
        } catch (const std::exception&) {
            return 1;
        }
    }
#else
int main() {
#endif
    manifest_model_units();
    runtime_weight_requirement_units();
    completed_checkpoint_size_units();
    pinned_catalog_units();
    shared_settings_units();
    transcription_response_units();
    checkpoint_catalog_units();
    codec_units();
    acquisition_units();
    recovery_units();
    partial_identity_units();
    partial_path_units();
    partial_marker_units();
    partial_integrity_units();
    partial_range_units();
    partial_initialization_units();
    single_file_acquisition_units();
    upstream_manifest_units();
    gguf_acquisition_units();
    gguf_validation_reuse_unit();
    gguf_validation_changed_metadata_unit();
    gguf_validation_replaced_metadata_unit();
    gguf_validation_metadata_path_units();
    gguf_validation_config_units();
    gguf_validation_missing_tokenizer_unit();
    gguf_validation_cancelled_unit();
    gguf_validation_concurrent_unit();
    job_units();
    tokenizer_asset_units();
    qwen4exp_metadata_and_assets_units();
    qwen4_shared_file_dedup_and_selection_units();
    qwen4_revision_upgrade_and_mtp_graft_units();
    inkling_mtp_upgrade_and_requirement_units();
    std::cout << "C++ preparation units passed; no network or model execution.\n";
}
