#include "kadan/checkpoint.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#ifdef _WIN32
#include <windows.h>
#else
#include <sys/stat.h>
#endif

#include "kadan/checkpoint_cache.hpp"
#include "kadan/platform.hpp"
#include "kadan/weight_inventory.hpp"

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
    bool failed = false;
    try {
        fn();
    } catch (const std::exception& error) {
        if (error.what() != expected)
            throw std::runtime_error(
                std::string("expected ") + std::string(expected) + ", got "
                + error.what()
            );
        failed = true;
    }
    check(failed);
}

class Fixture {
public:
    Fixture() {
        static std::atomic<std::uint64_t> counter{0};
        root = std::filesystem::temp_directory_path()
               / ("kadan-checkpoint-" + std::to_string(kadan::platform::process_id())
                  + "-" + std::to_string(++counter));
        std::filesystem::create_directories(root);
        root_str = root.string();
    }

    ~Fixture() {
        std::error_code error;
        std::filesystem::remove_all(root, error);
    }

    void write(
        std::string header,
        std::vector<std::uint8_t> payload = {},
        std::string_view name = "model.safetensors"
    ) {
        std::ofstream out(root / name, std::ios::binary | std::ios::trunc);
        const auto n = static_cast<std::uint64_t>(header.size());
        for (unsigned i = 0; i < 8; ++i)
            out.put(static_cast<char>(n >> (8 * i)));
        out << header;
        out.write(reinterpret_cast<const char*>(payload.data()), payload.size());
        if (!out)
            throw std::runtime_error("fixture_write_failed");
    }

    std::filesystem::path root;
    std::string root_str;
};

std::string tensor(
    std::string_view name,
    std::string_view dtype,
    std::string_view shape,
    unsigned begin,
    unsigned end
) {
    return "\"" + std::string(name) + "\":{\"dtype\":\"" + std::string(dtype)
           + "\",\"shape\":" + std::string(shape) + ",\"data_offsets\":["
           + std::to_string(begin) + "," + std::to_string(end) + "]}";
}

std::shared_ptr<MemoryBudget> budget(std::size_t bytes = 1024 * 1024) {
    return std::make_shared<MemoryBudget>(bytes);
}

void u32_tensor() {
    Fixture f;
    const std::vector<std::uint8_t> payload{0x88, 0xc6, 0xfa, 0x88, 0xff, 0, 0, 0};
    f.write("{" + tensor("packed", "U32", "[1,2]", 0, 8) + "}", payload);
    {
        Shard shard(f.root_str.c_str(), "model.safetensors", budget());
        const auto info = shard.tensor("packed");
        check(
            info.dtype == Dtype::u32 && info.bytes == 8 && info.rank == 2
            && info.shape[0] == 1 && info.shape[1] == 2
        );
        std::array<std::uint8_t, 4> second{};
        shard.read_tensor("packed", 4, second);
        check((second == std::array<std::uint8_t, 4>{0xff, 0, 0, 0}));
        const std::atomic_bool cancel{false};
        std::array<float, 2> floats{};
        fails(
            [&] { shard.read_float_tensor("packed", 0, floats, cancel); },
            "checkpoint_float_dtype"
        );
    }
    f.write("{" + tensor("packed", "U32", "[2]", 0, 2) + "}", {0, 0});
    fails(
        [&] { Shard bad(f.root_str.c_str(), "model.safetensors", budget()); },
        "tensor_byte_size"
    );
}

void nvfp4_fixture(Fixture& f) {
    // Same dtype/shape convention as the inspected Qwen expert/lm_head tensors.
    const auto header = "{" + tensor("p.weight_scale_2", "F32", "[]", 0, 4) + ","
                        + tensor("p.weight_scale", "F8_E4M3", "[2,1]", 4, 6) + ","
                        + tensor("p.weight", "U8", "[2,8]", 6, 22) + ","
                        + tensor("unused", "BF16", "[1]", 22, 24)
                        + ",\"__metadata__\":{\"format\":\"pt\"}}   ";
    std::vector<std::uint8_t> payload{0, 0, 0, 64, 0x38, 0x40};  // global=2, blocks=1,2
    payload.insert(payload.end(), 16, 0x22);                     // all FP4 values +1
    payload.push_back(0);
    payload.push_back(0);
    f.write(header, payload);
}

void rejection_cases() {
    Fixture f;
    auto q = budget();
    auto reject = [&](std::string header,
                      std::vector<std::uint8_t> data,
                      std::string_view error) {
        f.write(std::move(header), std::move(data));
        fails([&] { Shard s(f.root_str.c_str(), "model.safetensors", q); }, error);
        check(q->used() == 0);
    };
    reject(
        "{" + tensor("x", "U8", "[1]", 0, 1) + "," + tensor("x", "U8", "[1]", 1, 2)
            + "}",
        {0, 0},
        "duplicate_tensor"
    );
    reject("{" + tensor("x", "U8", "[1]", 1, 2) + "}", {0, 0}, "tensor_gap_or_overlap");
    reject(
        "{" + tensor("x", "U8", "[2]", 0, 2) + "," + tensor("y", "U8", "[1]", 1, 2)
            + "}",
        {0, 0},
        "tensor_gap_or_overlap"
    );
    reject("{" + tensor("x", "U8", "[1]", 0, 1) + "}", {0, 0}, "payload_coverage");
    reject("{" + tensor("x", "U8", "[2]", 0, 2) + "}", {0}, "payload_coverage");
    reject("{" + tensor("x", "U8", "[2]", 0, 1) + "}", {0}, "tensor_byte_size");
    reject(
        "{" + tensor("x", "U8", "[18446744073709551615,2]", 0, 0) + "}",
        {},
        "size_overflow"
    );
    reject(
        "{" + tensor("x", "U8", "[1,1,1,1,1,1,1,1,1]", 0, 1) + "}", {0}, "rank_limit"
    );
    reject("{" + tensor("x", "U8", "[-1]", 0, 0) + "}", {}, "json_integer");
    reject("{" + tensor("x", "U8", "[01]", 0, 1) + "}", {0}, "json_integer");
    reject(
        "{" + tensor("x", "U8", "[18446744073709551616]", 0, 0) + "}",
        {},
        "json_integer"
    );
    reject(
        "{" + tensor("x", "I32", "[1]", 0, 4) + "}", {0, 0, 0, 0}, "unsupported_dtype"
    );
    reject(
        "{\"x\":{\"dtype\":\"U8\",\"dtype\":\"U8\",\"shape\":[1],\"data_offsets\":[0,1]"
        "}}",
        {0},
        "duplicate_tensor_field"
    );
    reject("{\"x\":{\"dtype\":\"U8\"}}", {}, "missing_tensor_field");
    reject("{\"x\":{\"bad\":[]}}", {}, "unknown_tensor_field");
    reject("{\"__metadata__\":{\"x\":{}}}", {}, "json_syntax");
    reject(
        "{\"__metadata__\":{\"x\":\"a\",\"x\":\"b\"}}",
        {},
        "metadata_key_limit_or_duplicate"
    );
    reject("{\"__metadata__\":{},\"__metadata__\":{}}", {}, "duplicate_metadata");
    reject("{\"__metadata__\":{\"x\":\"\\u1234\"}}", {}, "non_ascii_json_string");
    reject("{}false", {}, "trailing_json");
    reject(std::string("{}\0", 3), {}, "trailing_json");
    reject("{\"" + std::string(513, 'x') + "\":{}}", {}, "json_string_limit");
    reject(" " + std::string("{}"), {}, "header_start");
    f.write("{}");
    fails(
        [&] { Shard s(f.root_str.c_str(), "model.safetensors", q, {1, 10}); },
        "header_size"
    );
    check(q->used() == 0);
    f.write(
        "{" + tensor("x", "U8", "[0]", 0, 0) + "," + tensor("y", "F32", "[]", 0, 4)
            + "}",
        {0, 0, 0, 0}
    );
    fails(
        [&] { Shard s(f.root_str.c_str(), "model.safetensors", q, {1024, 1}); },
        "tensor_limit_or_name"
    );
    check(q->used() == 0);
    {
        Shard valid_empty_tensor(f.root_str.c_str(), "model.safetensors", q);
        check(valid_empty_tensor.tensor_count() == 2);
    }
    auto tiny = budget(1);
    bool exhausted = false;
    try {
        Shard s(f.root_str.c_str(), "model.safetensors", tiny);
    } catch (const std::bad_alloc&) {
        exhausted = true;
    }
    check(exhausted && tiny->used() == 0);
}

void half_metadata_limits() {
    {
        Fixture signed_fixture;
        auto admitted = budget();
        signed_fixture.write(
            "{" + tensor("signed", "I8", "[3]", 0, 3) + "}", {128, 0, 127}
        );
        Shard shard(signed_fixture.root_str.c_str(), "model.safetensors", admitted);
        check(
            shard.tensor("signed").dtype == Dtype::i8
            && shard.tensor("signed").bytes == 3
        );
        std::array<std::uint8_t, 3> raw{};
        shard.read_tensor("signed", 0, raw);
        check(raw == std::array<std::uint8_t, 3>{128, 0, 127});
    }
    {
        Fixture i64_fixture;
        auto admitted = budget();
        i64_fixture.write(
            "{" + tensor("bn.num_batches_tracked", "I64", "[]", 0, 8) + "}",
            {1, 0, 0, 0, 0, 0, 0, 0}
        );
        {
            Shard shard(i64_fixture.root_str.c_str(), "model.safetensors", admitted);
            const auto info = shard.tensor("bn.num_batches_tracked");
            check(info.dtype == Dtype::i64 && info.rank == 0 && info.bytes == 8);
            WeightInventory inv;
            inv.add(shard);
            check(inv.stored_bytes == 8 && inv.raw_nonfloating_bytes == 8);
        }
        i64_fixture.write(
            "{" + tensor("bad_i64", "I64", "[]", 0, 4) + "}", {1, 0, 0, 0}
        );
        fails(
            [&] {
                Shard s(i64_fixture.root_str.c_str(), "model.safetensors", admitted);
            },
            "tensor_byte_size"
        );
    }

    Fixture f;
    auto q = budget();
    const auto header = "{\"__metadata__\":{\"config\":\"" + std::string(2013, 'a')
                        + "\"}," + tensor("half", "F16", "[1]", 0, 2) + "}";
    f.write(header, {0, 60});
    fails(
        [&] { Shard shard(f.root_str.c_str(), "model.safetensors", q); },
        "json_string_limit"
    );
    {
        Shard shard(f.root_str.c_str(), "model.safetensors", q, {8192, 4, 4096});
        check(
            shard.tensor("half").dtype == Dtype::fp16 && shard.tensor("half").bytes == 2
        );
    }
    check(q->used() == 0);
    f.write("{" + tensor("half", "F16", "[1]", 0, 1) + "}", {0});
    fails(
        [&] { Shard shard(f.root_str.c_str(), "model.safetensors", q); },
        "tensor_byte_size"
    );
    f.write("{" + tensor(std::string(513, 'a'), "F16", "[1]", 0, 2) + "}", {0, 60});
    fails(
        [&] {
            Shard shard(f.root_str.c_str(), "model.safetensors", q, {8192, 4, 4096});
        },
        "json_string_limit"
    );
    check(q->used() == 0);
}

void filesystem_cases() {
    Fixture f;
    nvfp4_fixture(f);
    auto q = budget();
    for (const auto name :
         {"../model.safetensors", "/tmp/model.safetensors", ".", "..", "x/y", ""})
        fails([&] { Shard s(f.root_str.c_str(), name, q); }, "invalid_shard_name");
#ifdef _WIN32
    {
        std::error_code ec;
        std::filesystem::create_symlink(
            f.root / "model.safetensors", f.root / "link.safetensors", ec
        );
        if (ec) {
            const char* required = std::getenv("KADAN_REQUIRE_SYMLINKS");
            const bool must_succeed =
                required != nullptr && std::string(required) == "1";
            check(!must_succeed && ec.value() == ERROR_PRIVILEGE_NOT_HELD);
        } else {
            fails(
                [&] { Shard s(f.root_str.c_str(), "link.safetensors", q); },
                "not_safetensors_file"
            );
        }
    }
    std::filesystem::create_directory(f.root / "directory");
    fails([&] { Shard s(f.root_str.c_str(), "directory", q); }, "open_failed");
    std::filesystem::resize_file(f.root / "model.safetensors", 8);
    fails([&] { Shard s(f.root_str.c_str(), "model.safetensors", q); }, "header_size");
    check(q->used() == 0);
#else
    std::filesystem::create_symlink(
        f.root / "model.safetensors", f.root / "link.safetensors"
    );
    fails([&] { Shard s(f.root_str.c_str(), "link.safetensors", q); }, "open_failed");
    check(::mkfifo((f.root / "fifo").c_str(), 0600) == 0);
    fails([&] { Shard s(f.root_str.c_str(), "fifo", q); }, "not_safetensors_file");
    std::filesystem::create_directory(f.root / "directory");
    fails([&] { Shard s(f.root_str.c_str(), "directory", q); }, "not_safetensors_file");
    {
        Shard shard(f.root_str.c_str(), "model.safetensors", q);
        std::filesystem::resize_file(f.root / "model.safetensors", 8);
        std::array<std::uint8_t, 4> raw{};
        fails([&] { shard.read_tensor("p.weight", 0, raw); }, "checkpoint_changed");
    }
    check(q->used() == 0);
    fails([&] { Shard s(f.root_str.c_str(), "model.safetensors", q); }, "header_size");
    check(q->used() == 0);
#endif
}

void inventory_cases() {
    Fixture f;
    nvfp4_fixture(f);
    auto q = budget();
    Shard shard(f.root_str.c_str(), "model.safetensors", q);
    const auto before = q->used();
    WeightInventory inventory;
    inventory.add(shard);
    check(
        q->used() == before && inventory.stored_bytes == 24
        && inventory.floating_f32_bytes == 8 && inventory.raw_nonfloating_bytes == 18
    );
    check(shard.tensor_at(0).name == "p.weight" && shard.tensor_at(3).name == "unused");
    fails([&] { shard.tensor_at(4); }, "tensor_index");
    fails(
        [&] {
            execution_weight_bytes(shard.tensor("p.weight"), WeightRepresentation::f32);
        },
        "weight_inventory_float_representation"
    );
    TensorInfo t{"half", Dtype::fp16, {2, 3}, 2, 12};
    check(execution_weight_bytes(t, WeightRepresentation::f32) == 24);
    t.bytes = 13;
    fails([&] { inventory.add(t); }, "weight_inventory_shape");
    check(inventory.stored_bytes == 24);
    t.bytes = 12;
    t.shape[0] = std::numeric_limits<std::uint64_t>::max();
    fails([&] { inventory.add(t); }, "weight_inventory_overflow");
    check(inventory.stored_bytes == 24);
#ifdef _WIN32
    // Windows Shard opens with FILE_SHARE_READ, denying concurrent writers.
    check_sharing_denied(f.root / "model.safetensors");
#else
    std::filesystem::resize_file(f.root / "model.safetensors", 8);
    fails([&] { inventory.add(shard); }, "checkpoint_changed");
    check(inventory.stored_bytes == 24);
#endif
}

void cache_retirement() {
    auto resources = std::make_shared<kadan::Resources>(kadan::Footprint{4096});
    ReadCache cache(resources, 4096, kadan::Workload::image);
    ReadCache::Key text{}, denoiser{};
    text.inode = 1;
    denoiser.inode = 2;
    std::array<std::uint8_t, 4> output{};
    auto source = [](auto, auto target) {
        std::fill(target.begin(), target.end(), 7);
    };
    cache.read(text, 4, 0, output, source, nullptr, 0);
    cache.read(text, 4, 0, output, source, nullptr, 1);
    cache.read(denoiser, 4, 0, output, source, nullptr);
    check(cache.stats().entries == 3);
    const auto before = cache.stats();
    cache.release_sources({&text, 1});
    check(cache.stats().entries == 1 && cache.stats().allocated < before.allocated);
    check(cache.reserved_bytes() == 4096 && resources->snapshot().used[0] == 4096);
    cache.read(denoiser, 4, 0, output, source, nullptr);
    check(cache.stats().source_bytes == before.source_bytes);
    cache.read(text, 4, 0, output, source, nullptr);
    check(cache.stats().source_bytes == before.source_bytes + 4);
    check(std::all_of(output.begin(), output.end(), [](auto value) {
        return value == 7;
    }));
}

void converted_cache_cases() {
    Fixture f;
    f.write(
        "{" + tensor("half", "F16", "[4]", 0, 8) + ","
            + tensor("brain", "BF16", "[2]", 8, 12) + ","
            + tensor("single", "F32", "[1]", 12, 16) + "}",
        {0, 0x3c, 0, 0x80, 1, 0, 0, 0xc0, 0x80, 0x3f, 0, 0xc0, 0, 0, 0x60, 0x40}
    );
    auto resources = std::make_shared<kadan::Resources>(kadan::Footprint{4096});
    auto cache = std::make_shared<ReadCache>(resources, 4096, kadan::Workload::image);
    // MSVC's std::pmr::map allocates an empty sentinel node from the budget.
    const auto empty_allocated = cache->stats().allocated;
    std::atomic_bool cancel = false;
    {
        Shard shard(f.root_str.c_str(), "model.safetensors", budget());
        shard.cache_reads(cache, &cancel);
        std::array<std::uint8_t, 2> raw{};
        shard.read_tensor("half", 0, raw);
        std::array<float, 4> values{};
        shard.read_float_tensor("half", 0, values, cancel);
        check(
            values[0] == 1 && std::bit_cast<std::uint32_t>(values[1]) == 0x80000000
            && values[2] == std::ldexp(1.0f, -24) && values[3] == -2
        );
        check(cache->stats().entries == 2);
        const auto read_bytes = cache->stats().source_bytes;
        shard.read_float_tensor("half", 3, {values.data(), 1}, cancel);
        check(values[0] == -2 && cache->stats().source_bytes == read_bytes);
        shard.read_float_tensor("brain", 0, {values.data(), 2}, cancel);
        check(values[0] == 1 && values[1] == -2);
        shard.read_float_tensor("single", 0, {values.data(), 1}, cancel);
        check(values[0] == 3.5f);
        cancel = true;
        fails(
            [&] { shard.read_float_tensor("half", 0, values, cancel); },
            "checkpoint_cache_cancelled"
        );
        cancel = false;
        fails(
            [&] { shard.read_float_tensor("half", 4, {values.data(), 1}, cancel); },
            "checkpoint_float_range"
        );
    }
    // Reopening (including after a GPU park) keeps decoded values, no source reads.
    const auto before = cache->stats().source_bytes;
    {
        Shard shard(f.root_str.c_str(), "model.safetensors", budget());
        shard.cache_reads(cache, &cancel);
        float value = 0;
        shard.read_float_tensor("half", 0, {&value, 1}, cancel);
        check(value == 1 && cache->stats().source_bytes == before);
    }
    cache.reset();
    check(resources->snapshot().used[0] == 0);
    cache = std::make_shared<ReadCache>(
        resources, empty_allocated + 1, kadan::Workload::image
    );
    {
        Shard shard(f.root_str.c_str(), "model.safetensors", budget());
        shard.cache_reads(cache, &cancel);
        float value = 0;
        shard.read_float_tensor("half", 3, {&value, 1}, cancel);
        check(
            value == -2 && cache->stats().entries == 0
            && cache->stats().allocated == empty_allocated
        );
    }
}

void cache_cases() {
    Fixture f;
    nvfp4_fixture(f);
    auto q = budget();
    auto resources = std::make_shared<kadan::Resources>(kadan::Footprint{4096});
    auto cache = std::make_shared<ReadCache>(resources, 4096, kadan::Workload::image);
    // MSVC's std::pmr::map allocates an empty sentinel node from the budget.
    const auto empty_allocated = cache->stats().allocated;
    std::atomic_bool cancel = false;
    std::array<std::uint8_t, 4> out{};
    {
        Shard shard(f.root_str.c_str(), "model.safetensors", q);
        shard.cache_reads(cache, &cancel);
        shard.read_tensor("p.weight", 0, out);
        check(out == std::array<std::uint8_t, 4>{0x22, 0x22, 0x22, 0x22});
        check(
            cache->stats().misses == 1 && cache->stats().source_bytes == 16
            && cache->stats().entries == 1
        );
    }
    {
        Shard shard(f.root_str.c_str(), "model.safetensors", q);
        shard.cache_reads(cache, &cancel);
        shard.read_tensor("p.weight", 4, out);
        check(cache->stats().hits == 1 && cache->stats().source_bytes == 16);
        cancel = true;
        fails(
            [&] { shard.read_tensor("p.weight", 0, out); }, "checkpoint_cache_cancelled"
        );
        cancel = false;
        fails(
            [&] { shard.read_tensor("p.weight", 15, out); }, "checkpoint_cache_range"
        );
#ifdef _WIN32
        // Windows Shard opens with FILE_SHARE_READ, denying concurrent writers.
        check_sharing_denied(f.root / "model.safetensors");
#else
        std::filesystem::resize_file(f.root / "model.safetensors", 8);
        fails([&] { shard.read_tensor("p.weight", 0, out); }, "checkpoint_changed");
#endif
    }
    cache.reset();
    check(resources->snapshot().used[0] == 0);
    // A tensor larger than the cache streams into the caller's destination.
    cache = std::make_shared<ReadCache>(
        resources, empty_allocated + 1, kadan::Workload::image
    );
    std::size_t reads = 0;
    ReadCache::Key key{};
    cache->read(
        key,
        4,
        0,
        out,
        [&](auto, std::span<std::uint8_t> dst) {
            ++reads;
            std::fill(dst.begin(), dst.end(), 7);
        },
        &cancel
    );
    check(
        reads == 1 && cache->stats().allocated == empty_allocated
        && cache->stats().entries == 0 && out[0] == 7
    );
    cache.reset();
    check(resources->snapshot().used[0] == 0);
    cache = std::make_shared<ReadCache>(resources, 4096, kadan::Workload::image);
    fails(
        [&] {
            cache->read(key, 4, 0, out, [&](auto, auto) { cancel = true; }, &cancel);
        },
        "checkpoint_cache_cancelled"
    );
    check(cache->stats().entries == 0 && cache->stats().allocated == empty_allocated);
    cancel = false;
    fails(
        [&] {
            cache->read(
                key,
                4,
                0,
                out,
                [](auto, auto) { throw std::runtime_error("source_failure"); },
                &cancel
            );
        },
        "source_failure"
    );
    check(cache->stats().entries == 0 && cache->stats().allocated == empty_allocated);
    cache.reset();
    // Payload fits exactly, but its map entry does not: stream and retain none.
    cache = std::make_shared<ReadCache>(
        resources, empty_allocated + 4, kadan::Workload::image
    );
    cache->read(
        key,
        4,
        0,
        out,
        [](auto, auto dst) { std::fill(dst.begin(), dst.end(), 3); },
        &cancel
    );
    check(
        cache->stats().allocated == empty_allocated && cache->stats().entries == 0
        && out[0] == 3
    );
    cache.reset();
    resources = std::make_shared<kadan::Resources>(
        kadan::Footprint{3 * ReadCache::chunk_bytes}
    );
    cache = std::make_shared<ReadCache>(
        resources, 3 * ReadCache::chunk_bytes, kadan::Workload::image
    );
    reads = 0;
    fails(
        [&] {
            cache->read(
                key,
                2 * ReadCache::chunk_bytes,
                0,
                out,
                [&](auto offset, auto dst) {
                    check(
                        dst.size() <= ReadCache::chunk_bytes
                        && offset == reads * ReadCache::chunk_bytes
                    );
                    ++reads;
                    std::fill(dst.begin(), dst.end(), 1);
                    if (reads == 2)
                        cancel = true;
                },
                &cancel
            );
        },
        "checkpoint_cache_cancelled"
    );
    check(
        reads == 2 && cache->stats().allocated == empty_allocated
        && cache->stats().entries == 0
    );
    cancel = false;
}
}  // namespace

int main() {
    try {
        u32_tensor();
        cache_retirement();
        converted_cache_cases();
        cache_cases();
        inventory_cases();
        half_metadata_limits();
        rejection_cases();
        filesystem_cases();
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
