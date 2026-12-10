#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <cstdlib>
#include <curl/curl.h>
#include <fstream>
#include <memory>
#include <openssl/evp.h>
#include <regex>
#include <set>
#include <thread>
#include <vector>

#include "../weights/metadata_json.hpp"
#include "kadan/gguf_text.hpp"
#include "kadan/platform.hpp"
#include "kadan/preparation.hpp"

namespace kadan::serving {
namespace {
void validate_text_checkpoint(const fs::path& checkpoint) {
    try {
        const auto doc = read_document(checkpoint / "config.json");
        const auto text = doc.value("text_config", doc);
        const std::string model_type =
            text.value("model_type", doc.value("model_type", std::string{}));
        if (model_type == "lfm3" || model_type == "lfm2") {
            preparation_check(
                text.at("max_position_embeddings").get<std::size_t>() > 0
                    && text.at("hidden_size").get<std::size_t>() > 0
                    && text.at("num_hidden_layers").get<std::size_t>() > 0,
                "Invalid LFM3 checkpoint config.json",
                422
            );
            return;
        }
        auto budget = std::make_shared<checkpoint::MemoryBudget>(4ULL * 1024 * 1024);
        text::validate_config(checkpoint.string().c_str(), budget);
    } catch (const RequestError&) {
        throw;
    } catch (const std::exception& error) {
        throw RequestError(
            std::string("Unsupported text checkpoint: ") + error.what(), 422
        );
    }
}

struct Transfer {
    std::function<void(std::size_t)> progress;
    std::string bytes;
    std::ofstream* output = nullptr;
    EVP_MD_CTX* digest = nullptr;
    std::uint64_t received = 0, maximum = 32 * 1024 * 1024;
};

std::size_t
receive(char* bytes, std::size_t size, std::size_t count, void* context) noexcept {
    auto& target = *static_cast<Transfer*>(context);
    try {
        if (size && count > SIZE_MAX / size)
            return 0;
        const auto length = size * count;
        if (length > target.maximum - target.received)
            return 0;
        if (target.output) {
            target.output->write(bytes, length);
            if (!*target.output || EVP_DigestUpdate(target.digest, bytes, length) != 1)
                return 0;
        } else
            target.bytes.append(bytes, length);
        target.received += length;
        if (target.progress)
            target.progress(length);
        return length;
    } catch (...) {
        return 0;
    }
}

int interrupted(void* context, curl_off_t, curl_off_t, curl_off_t, curl_off_t) {
    return static_cast<const std::atomic_bool*>(context)->load() ? 1 : 0;
}

curl_off_t transfer(
    const std::string& url,
    Transfer& target,
    const std::atomic_bool& cancel,
    bool head = false,
    std::uint64_t offset = 0
) {
    preparation_cancel(cancel);
    static const auto initialized = curl_global_init(CURL_GLOBAL_DEFAULT);
    preparation_check(initialized == CURLE_OK, "Network initialization failed");
    std::unique_ptr<CURL, decltype(&curl_easy_cleanup)> curl(
        curl_easy_init(), curl_easy_cleanup
    );
    preparation_check(bool(curl), "Network initialization failed");
    preparation_check(url.starts_with("https://"), "Checkpoint URL must use HTTPS");
    curl_easy_setopt(curl.get(), CURLOPT_URL, url.c_str());
    curl_easy_setopt(curl.get(), CURLOPT_PROTOCOLS_STR, "https");
    curl_easy_setopt(curl.get(), CURLOPT_REDIR_PROTOCOLS_STR, "https");
    curl_easy_setopt(curl.get(), CURLOPT_FOLLOWLOCATION, 1L);
    curl_easy_setopt(curl.get(), CURLOPT_MAXREDIRS, 8L);
    curl_easy_setopt(curl.get(), CURLOPT_FAILONERROR, 1L);
    curl_easy_setopt(curl.get(), CURLOPT_NOSIGNAL, 1L);
    curl_easy_setopt(curl.get(), CURLOPT_CONNECTTIMEOUT, 30L);
    curl_easy_setopt(curl.get(), CURLOPT_LOW_SPEED_LIMIT, 1L);
    curl_easy_setopt(curl.get(), CURLOPT_LOW_SPEED_TIME, 30L);
    curl_easy_setopt(curl.get(), CURLOPT_WRITEFUNCTION, receive);
    curl_easy_setopt(curl.get(), CURLOPT_WRITEDATA, &target);
    curl_easy_setopt(curl.get(), CURLOPT_NOPROGRESS, 0L);
    curl_easy_setopt(curl.get(), CURLOPT_XFERINFOFUNCTION, interrupted);
    curl_easy_setopt(curl.get(), CURLOPT_XFERINFODATA, &cancel);
    curl_easy_setopt(curl.get(), CURLOPT_NOBODY, head ? 1L : 0L);
    preparation_check(offset <= INT64_MAX, "Checkpoint resume offset exceeds limit");
    curl_easy_setopt(curl.get(), CURLOPT_RESUME_FROM_LARGE, curl_off_t(offset));
    const auto status = curl_easy_perform(curl.get());
    preparation_cancel(cancel);
    preparation_check(
        status != CURLE_RANGE_ERROR,
        "Checkpoint server cannot resume; partial retained",
        503
    );
    preparation_check(
        status == CURLE_OK,
        "Checkpoint download failed; check network and storage.",
        503
    );
    curl_off_t length = -1;
    curl_easy_getinfo(curl.get(), CURLINFO_CONTENT_LENGTH_DOWNLOAD_T, &length);
    return length;
}

bool transfer_range(
    const std::string& url,
    std::uint64_t start,
    std::uint64_t end_exclusive,
    Transfer& target,
    const std::atomic_bool& cancel
) {
    preparation_cancel(cancel);
    if (end_exclusive <= start || !url.starts_with("https://"))
        return false;
    static const auto initialized = curl_global_init(CURL_GLOBAL_DEFAULT);
    if (initialized != CURLE_OK)
        return false;
    std::unique_ptr<CURL, decltype(&curl_easy_cleanup)> curl(
        curl_easy_init(), curl_easy_cleanup
    );
    if (!curl)
        return false;
    const std::string range =
        std::to_string(start) + "-" + std::to_string(end_exclusive - 1);
    std::unique_ptr<curl_slist, decltype(&curl_slist_free_all)> headers(
        curl_slist_append(nullptr, "Accept-Encoding: identity"), curl_slist_free_all
    );
    curl_easy_setopt(curl.get(), CURLOPT_URL, url.c_str());
    curl_easy_setopt(curl.get(), CURLOPT_PROTOCOLS_STR, "https");
    curl_easy_setopt(curl.get(), CURLOPT_REDIR_PROTOCOLS_STR, "https");
    curl_easy_setopt(curl.get(), CURLOPT_FOLLOWLOCATION, 1L);
    curl_easy_setopt(curl.get(), CURLOPT_MAXREDIRS, 8L);
    curl_easy_setopt(curl.get(), CURLOPT_FAILONERROR, 1L);
    curl_easy_setopt(curl.get(), CURLOPT_NOSIGNAL, 1L);
    curl_easy_setopt(curl.get(), CURLOPT_CONNECTTIMEOUT, 30L);
    curl_easy_setopt(curl.get(), CURLOPT_LOW_SPEED_LIMIT, 1L);
    curl_easy_setopt(curl.get(), CURLOPT_LOW_SPEED_TIME, 30L);
    curl_easy_setopt(curl.get(), CURLOPT_HTTPHEADER, headers.get());
    curl_easy_setopt(curl.get(), CURLOPT_RANGE, range.c_str());
    curl_easy_setopt(curl.get(), CURLOPT_WRITEFUNCTION, receive);
    curl_easy_setopt(curl.get(), CURLOPT_WRITEDATA, &target);
    curl_easy_setopt(curl.get(), CURLOPT_NOPROGRESS, 0L);
    curl_easy_setopt(curl.get(), CURLOPT_XFERINFOFUNCTION, interrupted);
    curl_easy_setopt(curl.get(), CURLOPT_XFERINFODATA, &cancel);
    const auto status = curl_easy_perform(curl.get());
    preparation_cancel(cancel);
    if (status != CURLE_OK)
        return false;
    long http_code = 0;
    curl_easy_getinfo(curl.get(), CURLINFO_RESPONSE_CODE, &http_code);
    return http_code == 206L && target.received == (end_exclusive - start);
}

bool fetch_range(
    const ModelStore::Fetch& full_source,
    const ModelStore::RangeFetch& range_source,
    const std::string& url,
    std::uint64_t start,
    std::uint64_t end_exclusive,
    Transfer& target,
    const std::atomic_bool& cancel
) {
    if (end_exclusive <= start)
        return false;
    const auto expected = end_exclusive - start;
    target.received = 0;
    target.maximum = expected;
    if (range_source) {
        preparation_cancel(cancel);
        bool write_ok = true;
        const bool ok = range_source(
            url,
            start,
            end_exclusive,
            [&](std::string_view chunk) {
                preparation_cancel(cancel);
                if (!write_ok)
                    return;
                if (receive(const_cast<char*>(chunk.data()), 1, chunk.size(), &target)
                    != chunk.size()) {
                    write_ok = false;
                }
            },
            cancel
        );
        preparation_cancel(cancel);
        return ok && write_ok && target.received == expected;
    }
    if (full_source)
        return false;
    return transfer_range(url, start, end_exclusive, target, cancel);
}

std::int64_t fetch(
    const ModelStore::Fetch& source,
    const std::string& url,
    Transfer& target,
    const std::atomic_bool& cancel,
    bool head = false,
    std::uint64_t offset = 0
) {
    if (!source)
        return transfer(url, target, cancel, head, offset);
    preparation_cancel(cancel);
    const auto result = source(
        url,
        [&](std::string_view chunk) {
            preparation_cancel(cancel);
            preparation_check(
                receive(const_cast<char*>(chunk.data()), 1, chunk.size(), &target)
                    == chunk.size(),
                "Checkpoint transfer exceeds its bound or could not be written"
            );
        },
        cancel,
        head,
        offset
    );
    preparation_cancel(cancel);
    return result;
}

struct StoreLock {
    platform::FileLock lock;

    StoreLock(
        const fs::path& path, const std::atomic_bool& cancel = std::atomic_bool{false}
    ) {
        for (;;) {
            try {
                if (lock.acquire(path, true))
                    return;
            } catch (const std::exception&) {
                throw RequestError("Cannot lock model storage", 503);
            }
            preparation_cancel(cancel);
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
        }
    }

    StoreLock(const StoreLock&) = delete;
};

bool safe_name(const std::string& name) {
    fs::path path(name);
    if (name.empty() || path.is_absolute() || name.find('\\') != std::string::npos
        || path.lexically_normal().generic_string() != name)
        return false;
    return std::none_of(path.begin(), path.end(), [](const auto& part) {
        return part == "..";
    });
}

bool hex_digest(const std::string& value, std::size_t size) {
    return value.size() == size
           && value.find_first_not_of("0123456789abcdef") == std::string::npos;
}

void download(
    const std::string& url,
    const fs::path& path,
    const ManifestFile& item,
    const std::atomic_bool& cancel,
    const ModelStore::Fetch& source,
    const std::function<void(std::size_t)>& progress
) {
    const auto size = item.size;
    const bool sha256 = item.algorithm == "sha256";
    preparation_check(
        sha256 || item.algorithm == "git-sha1", "Unknown digest algorithm"
    );
    std::unique_ptr<EVP_MD_CTX, decltype(&EVP_MD_CTX_free)> digest(
        EVP_MD_CTX_new(), EVP_MD_CTX_free
    );
    preparation_check(
        digest
            && EVP_DigestInit_ex(
                   digest.get(), sha256 ? EVP_sha256() : EVP_sha1(), nullptr
               ) == 1,
        "Digest initialization failed"
    );
    if (!sha256) {
        const auto header = "blob " + std::to_string(size) + std::string(1, '\0');
        preparation_check(
            EVP_DigestUpdate(digest.get(), header.data(), header.size()) == 1,
            "Digest update failed"
        );
    }
    fs::create_directories(path.parent_path());
    const auto offset = fs::exists(path) ? fs::file_size(path) : 0;
    preparation_check(offset <= size, "Checkpoint partial exceeds expected size");
    if (offset) {
        std::ifstream input(path, std::ios::binary);
        // Windows worker threads have a 1 MiB default stack.
        std::vector<char> buffer(1024 * 1024);
        std::uint64_t remaining = offset;
        while (remaining) {
            preparation_cancel(cancel);
            const auto count = std::min<std::uint64_t>(remaining, buffer.size());
            input.read(buffer.data(), count);
            preparation_check(bool(input), "Cannot read checkpoint partial", 503);
            preparation_check(
                EVP_DigestUpdate(digest.get(), buffer.data(), count) == 1,
                "Digest update failed"
            );
            remaining -= count;
        }
    }
    std::ofstream output(path, std::ios::binary | std::ios::app);
    preparation_check(bool(output), "Cannot write checkpoint", 503);
    Transfer target;
    target.output = &output;
    target.progress = progress;
    target.digest = digest.get();
    target.maximum = size;
    target.received = offset;
    // Report saved bytes only after reading them into the verification digest.
    progress(offset);
    if (offset < size)
        fetch(source, url, target, cancel, false, offset);
    output.close();
    preparation_check(
        !output.fail() && target.received == size, "Checkpoint size mismatch"
    );
    std::array<unsigned char, EVP_MAX_MD_SIZE> bytes{};
    unsigned count = 0;
    preparation_check(
        EVP_DigestFinal_ex(digest.get(), bytes.data(), &count) == 1,
        "Digest finalization failed"
    );
    constexpr char hex[] = "0123456789abcdef";
    std::string actual;
    for (unsigned i = 0; i < count; ++i) {
        actual += hex[bytes[i] >> 4];
        actual += hex[bytes[i] & 15];
    }
    if (actual != item.digest) {
        // Only the corrupt staged artifact is discarded; verified siblings survive.
        fs::remove(path);
        throw RequestError(
            "Checkpoint integrity verification failed: " + path.filename().string()
        );
    }
}

void atomic_document(const fs::path& destination, const Json& value) {
    auto temporary = destination;
    temporary += ".worker.tmp";
    write_document(temporary, value);
    fs::rename(temporary, destination);
}

bool has_no_symlink_ancestors(const fs::path& path, const fs::path& stop_root) {
    std::error_code ec;
    for (auto cur = path; cur != stop_root && !cur.empty(); cur = cur.parent_path()) {
        if (fs::is_symlink(cur, ec) || ec)
            return false;
    }
    return true;
}

bool is_supported_llm_variant(std::string_view model) {
    return model == "inkling-2-mini-iq4-nl" || model == "inkling-2-mini-q8-0"
           || model == "qwen4-35b-q2-engram-q4" || model == "qwen4-35b-q2-engram-q8"
           || model == "qwen4-35b-q4-engram-q4" || model == "qwen4-35b-q4-engram-q8"
           || model == "qwen4-35b-q8-engram-q4" || model == "qwen4-35b-q8-engram-q8";
}

std::optional<fs::path> configured_llm_path_override() {
    const char* raw = std::getenv("HIKARI_LLM_PATH");
    if (!raw || !*raw)
        return std::nullopt;
    fs::path path(raw);
    preparation_check(
        !fs::is_symlink(path) && fs::is_directory(path),
        "HIKARI_LLM_PATH must point to an existing checkpoint directory.",
        422
    );
    return path;
}

std::string first_gguf_in_directory(const fs::path& directory) {
    std::vector<std::string> names;
    for (const auto& item : fs::directory_iterator(directory)) {
        if (item.is_symlink() || !item.is_regular_file())
            continue;
        const auto name = item.path().filename().string();
        if (name.ends_with(".gguf") && !name.starts_with("mmproj-"))
            names.push_back(name);
    }
    std::sort(names.begin(), names.end());
    preparation_check(
        !names.empty(), "HIKARI_LLM_PATH contains no primary .gguf checkpoint.", 422
    );
    return names.front();
}

// Reuses a verified SHA-256 sibling artifact via hard link (Windows NTFS + Linux
// parity, zero symlinks, zero extra disk space) with a safe atomic copy fallback
// when hard linking is unavailable (e.g. cross-device link).
bool materialize_shared_file(
    const fs::path& source,
    const fs::path& target,
    const ManifestFile& item,
    const std::atomic_bool& cancel
) {
    if (item.algorithm != "sha256")
        return false;
    preparation_cancel(cancel);
    if (file_digest(source, cancel) != item.digest)
        return false;
    fs::create_directories(target.parent_path());
    std::error_code rm_ec;
    fs::remove(target, rm_ec);

    std::error_code link_ec;
    fs::create_hard_link(source, target, link_ec);
    if (!link_ec) {
        std::error_code st_ec;
        if (!fs::is_symlink(target, st_ec) && !st_ec
            && fs::is_regular_file(target, st_ec) && !st_ec
            && fs::file_size(target, st_ec) == item.size && !st_ec) {
            return true;
        }
        fs::remove(target, rm_ec);
        return false;
    }

    // Hard link unsupported (e.g. EXDEV across volumes): atomic copy fallback.
    auto temporary = target;
    temporary += ".copy.tmp";
    fs::remove(temporary, rm_ec);
    std::error_code copy_ec;
    fs::copy_file(source, temporary, fs::copy_options::overwrite_existing, copy_ec);
    if (copy_ec) {
        fs::remove(temporary, rm_ec);
        return false;
    }
    preparation_cancel(cancel);
    if (file_digest(temporary, cancel) != item.digest) {
        fs::remove(temporary, rm_ec);
        return false;
    }
    fs::rename(temporary, target);
    return true;
}

bool read_u32_le(const std::string& buf, std::size_t& pos, std::uint32_t& out) {
    if (pos > buf.size() || buf.size() - pos < 4)
        return false;
    const auto* p = reinterpret_cast<const unsigned char*>(buf.data() + pos);
    out = std::uint32_t(p[0]) | (std::uint32_t(p[1]) << 8) | (std::uint32_t(p[2]) << 16)
          | (std::uint32_t(p[3]) << 24);
    pos += 4;
    return true;
}

bool read_u64_le(const std::string& buf, std::size_t& pos, std::uint64_t& out) {
    if (pos > buf.size() || buf.size() - pos < 8)
        return false;
    const auto* p = reinterpret_cast<const unsigned char*>(buf.data() + pos);
    out = std::uint64_t(p[0]) | (std::uint64_t(p[1]) << 8) | (std::uint64_t(p[2]) << 16)
          | (std::uint64_t(p[3]) << 24) | (std::uint64_t(p[4]) << 32)
          | (std::uint64_t(p[5]) << 40) | (std::uint64_t(p[6]) << 48)
          | (std::uint64_t(p[7]) << 56);
    pos += 8;
    return true;
}

std::size_t gguf_fixed_value_size(std::uint32_t type) {
    switch (type) {
    case 0:
    case 1:
    case 7:
        return 1;
    case 2:
    case 3:
        return 2;
    case 4:
    case 5:
    case 6:
        return 4;
    case 10:
    case 11:
    case 12:
        return 8;
    default:
        return 0;
    }
}

bool skip_gguf_value(
    const std::string& buf, std::size_t& pos, std::uint32_t type, unsigned depth = 0
) {
    if (depth > 8)
        return false;
    if (const auto fixed = gguf_fixed_value_size(type)) {
        if (pos > buf.size() || buf.size() - pos < fixed)
            return false;
        pos += fixed;
        return true;
    }
    if (type == 8) {
        std::uint64_t len = 0;
        if (!read_u64_le(buf, pos, len) || len > buf.size() - pos)
            return false;
        pos += std::size_t(len);
        return true;
    }
    if (type == 9) {
        std::uint32_t elem_type = 0;
        std::uint64_t count = 0;
        if (!read_u32_le(buf, pos, elem_type) || !read_u64_le(buf, pos, count)
            || count > 10000000ULL)
            return false;
        if (const auto fixed = gguf_fixed_value_size(elem_type)) {
            if (count > (buf.size() - pos) / fixed)
                return false;
            pos += std::size_t(count) * fixed;
            return true;
        }
        for (std::uint64_t i = 0; i < count; ++i) {
            if (!skip_gguf_value(buf, pos, elem_type, depth + 1))
                return false;
        }
        return true;
    }
    return false;
}

struct ParsedGgufMtpRange {
    std::uint64_t header_end = 0;
    std::uint64_t range_lo = 0;
    std::uint64_t range_hi = 0;
};

// Parses a GGUF v2/v3 header to locate a contiguous `blk.40.*` MTP tensor payload
// slice `[range_lo, range_hi)` for verified byte-range upgrades.
std::optional<ParsedGgufMtpRange>
parse_gguf_mtp_range(const fs::path& path, std::uint64_t file_size) {
    if (file_size < 24)
        return std::nullopt;
    constexpr std::array<std::uint64_t, 2> kCaps = {
        16ULL * 1024 * 1024, 64ULL * 1024 * 1024
    };
    for (const auto cap : kCaps) {
        const auto read_len = std::min(file_size, cap);
        std::ifstream input(path, std::ios::binary);
        if (!input)
            return std::nullopt;
        std::string buf(std::size_t(read_len), '\0');
        input.read(buf.data(), static_cast<std::streamsize>(read_len));
        if (!input)
            return std::nullopt;
        if (buf.compare(0, 4, "GGUF") != 0)
            return std::nullopt;
        std::size_t pos = 4;
        std::uint32_t version = 0;
        std::uint64_t n_tensors = 0;
        std::uint64_t n_kv = 0;
        if (!read_u32_le(buf, pos, version) || !read_u64_le(buf, pos, n_tensors)
            || !read_u64_le(buf, pos, n_kv))
            return std::nullopt;
        if ((version != 2 && version != 3) || n_tensors == 0 || n_tensors > 65536
            || n_kv > 65536)
            return std::nullopt;
        std::uint64_t alignment = 32;
        bool truncated = false;
        for (std::uint64_t i = 0; i < n_kv; ++i) {
            std::uint64_t key_len = 0;
            if (!read_u64_le(buf, pos, key_len) || key_len > buf.size() - pos) {
                truncated = true;
                break;
            }
            const std::string_view key(buf.data() + pos, std::size_t(key_len));
            pos += std::size_t(key_len);
            std::uint32_t val_type = 0;
            if (!read_u32_le(buf, pos, val_type)) {
                truncated = true;
                break;
            }
            if (key == "general.alignment" && val_type == 4) {
                std::size_t peek = pos;
                std::uint32_t parsed_align = 0;
                if (!read_u32_le(buf, peek, parsed_align)) {
                    truncated = true;
                    break;
                }
                if (parsed_align == 0 || parsed_align > 1048576
                    || (parsed_align & (parsed_align - 1)) != 0)
                    return std::nullopt;
                alignment = parsed_align;
            }
            if (!skip_gguf_value(buf, pos, val_type)) {
                truncated = true;
                break;
            }
        }
        if (truncated) {
            if (read_len < file_size)
                continue;
            return std::nullopt;
        }

        struct TensorSlice {
            std::uint64_t offset = 0;
            bool is_mtp = false;
        };

        std::vector<TensorSlice> slices;
        slices.reserve(std::size_t(n_tensors));
        for (std::uint64_t i = 0; i < n_tensors; ++i) {
            std::uint64_t name_len = 0;
            if (!read_u64_le(buf, pos, name_len) || name_len > buf.size() - pos) {
                truncated = true;
                break;
            }
            const std::string_view name(buf.data() + pos, std::size_t(name_len));
            pos += std::size_t(name_len);
            std::uint32_t n_dims = 0;
            if (!read_u32_le(buf, pos, n_dims) || n_dims > 8) {
                truncated = true;
                break;
            }
            const std::uint64_t skip_dims = std::uint64_t(n_dims) * 8ULL + 4ULL;
            if (skip_dims > buf.size() - pos) {
                truncated = true;
                break;
            }
            pos += std::size_t(skip_dims);
            std::uint64_t rel_offset = 0;
            if (!read_u64_le(buf, pos, rel_offset)) {
                truncated = true;
                break;
            }
            slices.push_back({rel_offset, name.starts_with("blk.40.")});
        }
        if (truncated) {
            if (read_len < file_size)
                continue;
            return std::nullopt;
        }
        const std::uint64_t header_end = pos;
        if (header_end == 0 || header_end > file_size)
            return std::nullopt;
        const std::uint64_t rem = header_end % alignment;
        const std::uint64_t pad = rem == 0 ? 0 : (alignment - rem);
        if (pad > file_size - header_end)
            return std::nullopt;
        const std::uint64_t data_start = header_end + pad;
        std::stable_sort(
            slices.begin(),
            slices.end(),
            [](const TensorSlice& a, const TensorSlice& b) {
                return a.offset < b.offset;
            }
        );
        std::vector<std::size_t> mtp_indices;
        for (std::size_t i = 0; i < slices.size(); ++i) {
            if (slices[i].is_mtp)
                mtp_indices.push_back(i);
        }
        if (mtp_indices.empty())
            return std::nullopt;
        if (mtp_indices.back() - mtp_indices.front() + 1 != mtp_indices.size())
            return std::nullopt;
        const auto first_off = slices[mtp_indices.front()].offset;
        if (first_off > file_size - data_start)
            return std::nullopt;
        const std::uint64_t range_lo = data_start + first_off;
        std::uint64_t range_hi = file_size;
        if (mtp_indices.back() + 1 < slices.size()) {
            const auto next_off = slices[mtp_indices.back() + 1].offset;
            if (next_off > file_size - data_start)
                return std::nullopt;
            range_hi = data_start + next_off;
        }
        if (range_lo < data_start || range_hi <= range_lo || range_hi > file_size)
            return std::nullopt;
        const std::uint64_t patch_bytes = range_hi - range_lo;
        if (patch_bytes > file_size - header_end
            || header_end + patch_bytes >= file_size)
            return std::nullopt;
        return ParsedGgufMtpRange{header_end, range_lo, range_hi};
    }
    return std::nullopt;
}

bool stream_local_slice(
    std::ifstream& input,
    std::uint64_t offset,
    std::uint64_t length,
    std::ofstream& output,
    EVP_MD_CTX* digest,
    const std::atomic_bool& cancel,
    const std::function<void(std::size_t)>& progress
) {
    if (length == 0)
        return true;
    input.clear();
    input.seekg(static_cast<std::streamoff>(offset), std::ios::beg);
    if (!input)
        return false;
    // Keep 1 MiB copy buffer off the limited Windows thread stack.
    std::vector<char> buffer(1024 * 1024);
    std::uint64_t remaining = length;
    while (remaining > 0) {
        preparation_cancel(cancel);
        const auto count = std::min<std::uint64_t>(remaining, buffer.size());
        input.read(buffer.data(), static_cast<std::streamsize>(count));
        if (!input)
            return false;
        output.write(buffer.data(), static_cast<std::streamsize>(count));
        if (!output || EVP_DigestUpdate(digest, buffer.data(), count) != 1)
            return false;
        remaining -= count;
        if (progress)
            progress(std::size_t(count));
    }
    return true;
}

// Upgrades a prior-revision GGUF file into a brand-new staged target by fetching
// only its header (for exact layout verification) and contiguous `blk.40.*` byte
// range, streaming all unchanged bytes locally and verifying the full-file SHA-256.
// Never mutates `source`. Returns false on any mismatch/range failure so callers
// can fall back cleanly to a full download.
bool try_graft_gguf_mtp(
    const std::string& url,
    const fs::path& source,
    const fs::path& target,
    const ManifestFile& item,
    std::uint64_t header_end,
    std::uint64_t range_lo,
    std::uint64_t range_hi,
    const std::atomic_bool& cancel,
    const ModelStore::Fetch& full_source,
    const ModelStore::RangeFetch& range_source,
    const std::function<void(std::size_t)>& progress
) {
    if (item.algorithm != "sha256" || header_end == 0 || range_lo < header_end
        || range_hi <= range_lo || range_hi > item.size)
        return false;
    preparation_cancel(cancel);

    std::ifstream input(source, std::ios::binary);
    if (!input)
        return false;
    std::string local_header(std::size_t(header_end), '\0');
    input.read(local_header.data(), static_cast<std::streamsize>(header_end));
    if (!input)
        return false;

    Transfer remote_header;
    if (!fetch_range(
            full_source, range_source, url, 0, header_end, remote_header, cancel
        )
        || remote_header.bytes != local_header) {
        return false;
    }

    std::unique_ptr<EVP_MD_CTX, decltype(&EVP_MD_CTX_free)> digest(
        EVP_MD_CTX_new(), EVP_MD_CTX_free
    );
    if (!digest || EVP_DigestInit_ex(digest.get(), EVP_sha256(), nullptr) != 1)
        return false;

    fs::create_directories(target.parent_path());
    auto temporary = target;
    temporary += ".graft.tmp";
    std::error_code rm_ec;
    fs::remove(temporary, rm_ec);

    auto cleanup = [&]() {
        std::error_code ec;
        fs::remove(temporary, ec);
    };

    try {
        std::ofstream output(temporary, std::ios::binary | std::ios::trunc);
        if (!output) {
            cleanup();
            return false;
        }
        if (!stream_local_slice(
                input, 0, range_lo, output, digest.get(), cancel, progress
            )) {
            output.close();
            cleanup();
            return false;
        }
        Transfer mtp_patch;
        mtp_patch.output = &output;
        mtp_patch.digest = digest.get();
        mtp_patch.progress = progress;
        if (!fetch_range(
                full_source, range_source, url, range_lo, range_hi, mtp_patch, cancel
            )) {
            output.close();
            cleanup();
            return false;
        }
        if (!stream_local_slice(
                input,
                range_hi,
                item.size - range_hi,
                output,
                digest.get(),
                cancel,
                progress
            )) {
            output.close();
            cleanup();
            return false;
        }
        output.close();
        if (output.fail()) {
            cleanup();
            return false;
        }
        std::array<unsigned char, EVP_MAX_MD_SIZE> bytes{};
        unsigned count = 0;
        if (EVP_DigestFinal_ex(digest.get(), bytes.data(), &count) != 1) {
            cleanup();
            return false;
        }
        constexpr char hex[] = "0123456789abcdef";
        std::string actual;
        actual.reserve(count * 2);
        for (unsigned i = 0; i < count; ++i) {
            actual += hex[bytes[i] >> 4];
            actual += hex[bytes[i] & 15];
        }
        if (actual != item.digest) {
            cleanup();
            return false;
        }
        fs::rename(temporary, target);
        return true;
    } catch (...) {
        cleanup();
        throw;
    }
}
}  // namespace

void ManifestFile::validate() const {
    preparation_check(safe_name(name), "Invalid checkpoint filename");
    preparation_check(
        (algorithm == "sha256" || algorithm == "git-sha1")
            && hex_digest(digest, algorithm == "sha256" ? 64 : 40),
        "Invalid checkpoint digest"
    );
}

ManifestFile ManifestFile::parse(const Json& value) {
    preparation_check(
        value.at("size").is_number_unsigned(), "Invalid checkpoint file size"
    );
    ManifestFile file{
        value.at("name").get<std::string>(),
        value.at("size").get<std::uint64_t>(),
        value.at("digest").get<std::string>(),
        value.at("algorithm").get<std::string>(),
        value.value("url", std::string())
    };
    file.validate();
    return file;
}

void to_json(Json& value, const ManifestFile& file) {
    value = {
        {"name", file.name},
        {"size", file.size},
        {"digest", file.digest},
        {"algorithm", file.algorithm}
    };
    if (!file.url.empty())
        value["url"] = file.url;
}

std::vector<ManifestFile> parse_manifest(const Json& value) {
    preparation_check(
        value.is_array() && value.size() <= 10000, "Invalid checkpoint manifest"
    );
    std::vector<ManifestFile> files;
    for (const auto& item : value)
        files.push_back(ManifestFile::parse(item));
    return files;
}

CatalogEntry CatalogEntry::parse(const Json& value) {
    CatalogEntry entry;
    entry.id = value.at("id");
    entry.repo_id = value.at("repo_id");
    entry.revision = value.at("revision");
    entry.kind = value.at("kind");
    entry.layout = value.at("layout");
    preparation_check(
        entry.layout == "root" || entry.layout == "components"
            || entry.layout == "composite" || entry.layout == "single_file"
            || entry.layout == "gguf",
        "Invalid checkpoint layout"
    );
    preparation_check(
        safe_name(entry.id) && !fs::path(entry.id).has_parent_path()
            && safe_name(entry.revision) && !fs::path(entry.revision).has_parent_path(),
        "Invalid checkpoint identity"
    );
    entry.license = value.value("license", std::string());
    entry.estimated_bytes = value.value("estimated_bytes", std::uint64_t(0));
    if (const auto runtime = value.find("runtime_weight_bytes");
        runtime != value.end()) {
        preparation_check(
            runtime->is_number_unsigned() && runtime->get<Bytes>() > 0,
            "Invalid runtime weight byte count"
        );
        entry.runtime_weight_bytes = runtime->get<Bytes>();
    }
    const auto optional_text = [&](const char* name) -> std::optional<std::string> {
        const auto found = value.find(name);
        if (found == value.end() || found->is_null())
            return std::nullopt;
        return found->get<std::string>();
    };
    entry.display_name = optional_text("display_name");
    entry.short_name = optional_text("short_name");
    entry.license_url = optional_text("license_url");
    entry.license_notice = optional_text("license_notice");
    entry.asset_url = optional_text("asset_url").value_or("");
    entry.asset_name = optional_text("asset_name").value_or("");
    entry.inference_available = value.at("inference_available");
    entry.required_files = value.at("required_files").get<std::vector<std::string>>();
    entry.component_paths = value.value("component_paths", std::vector<std::string>());
    entry.weight_paths = value.value("weight_paths", std::vector<std::string>());
    entry.manifest = parse_manifest(value.at("manifest"));
    // The first manifest file carries the GGUF metadata: one unsplit file, or a
    // tensor-free first split acquired before any weight split.
    if (entry.layout == "gguf")
        preparation_check(
            (entry.kind == "llm" || entry.kind == "decision") && !entry.manifest.empty()
                && !fs::path(entry.asset_name).has_parent_path()
                && entry.manifest.front().name == entry.asset_name,
            "Invalid GGUF catalog metadata"
        );
    return entry;
}

ModelStore::ModelStore(
    fs::path root,
    fs::path data,
    Fetch fetch,
    DownloadProgress progress,
    RangeFetch range_fetch
)
    : root_(std::move(root)), data_(std::move(data)), fetch_(std::move(fetch)),
      progress_(std::move(progress)), range_fetch_(std::move(range_fetch)) {
    const auto document = read_document(data_ / "catalog.json");
    assets_ = document.at("assets").get<std::vector<std::string>>();
    std::set<std::string> identities;
    for (const auto& value : document.at("models")) {
        auto model = CatalogEntry::parse(value);
        preparation_check(
            identities.insert(model.id).second, "Duplicate catalog model"
        );
        catalog_.push_back(std::move(model));
    }
}

const CatalogEntry& ModelStore::entry(const std::string& model) const {
    for (const auto& candidate : catalog_)
        if (candidate.id == model)
            return candidate;
    throw RequestError("Unknown catalog model: " + model, 422);
}

bool ModelStore::allowed(const std::string& name, const CatalogEntry& model) const {
    if (!safe_name(name))
        return false;
    const auto layout = model.layout;
    const auto& required = model.required_files;
    const auto contains = [](const std::vector<std::string>& values,
                             const std::string& value) {
        return std::find(values.begin(), values.end(), value) != values.end();
    };
    if (layout == "composite" || layout == "gguf")
        return contains(required, name);
    if (layout == "single_file")
        return model.asset_name == name && fs::path(name).parent_path().empty();
    auto basename = name;
    if (layout == "components") {
        if (contains(required, name) || name == "LICENSE" || name == "LICENSE.txt"
            || name == "NOTICE" || name == "README.md")
            return true;
        auto parent = fs::path(name).parent_path().generic_string();
        if (parent.empty())
            parent = ".";
        if (!contains(model.component_paths, parent))
            return false;
        basename = fs::path(name).filename().string();
    } else if (fs::path(name).has_parent_path())
        return false;
    if (contains(assets_, basename))
        return true;
    static const std::regex root_weights(
        R"((?:model(?:-\d+(?:-of-\d+)?|_mtp)?)\.safetensors)"
    );
    static const std::regex component_weights(
        R"((?:model|diffusion_pytorch_model)(?:-\d+-of-\d+)?\.safetensors(?:\.index\.json)?)"
    );
    return std::regex_match(
        basename, layout == "components" ? component_weights : root_weights
    );
}

void ModelStore::validate_files(
    const CatalogEntry& model, const std::vector<ManifestFile>& files
) const {
    preparation_check(
        !files.empty() && files.size() <= 10000, "Invalid checkpoint manifest"
    );
    std::set<std::string> names;
    for (const auto& file : files) {
        const auto name = file.name;
        preparation_check(
            allowed(name, model) && name != "resume.json" && name != "complete.json"
                && names.insert(name).second,
            "Invalid or duplicate checkpoint filename"
        );
        file.validate();
    }
    const auto layout = model.layout;
    auto required = model.required_files;
    if (layout == "root")
        required = {
            "config.json", "tokenizer_config.json", "model.safetensors.index.json"
        };
    for (const auto& name : required)
        preparation_check(
            names.contains(name), "Checkpoint is missing required assets"
        );
    if (layout == "composite" || layout == "single_file" || layout == "gguf") {
        preparation_check(
            names.size() == required.size(),
            "Checkpoint manifest differs from pinned assets"
        );
        if (layout == "gguf") {
            preparation_check(
                names.contains(model.asset_name), "Invalid GGUF split manifest"
            );
            std::size_t primary_files = 0;
            for (const auto& file : files)
                if (!file.name.starts_with("mmproj-")
                    && !file.name.ends_with(".gguf_file")
                    && file.name != "mtp.safetensors")
                    ++primary_files;
            for (const auto& file : files)
                preparation_check(
                    (file.name.ends_with(".gguf") || file.name.ends_with(".gguf_file")
                     || file.name == "mtp.safetensors")
                        && !fs::path(file.name).has_parent_path()
                        && file.url.starts_with("https://")
                        && (primary_files == 1 || file.name != model.asset_name
                            || file.size <= 32 * 1024 * 1024),
                    "Invalid GGUF split asset"
                );
        }
        return;
    }
    const auto paths =
        layout == "components" ? model.weight_paths : std::vector<std::string>{""};
    for (const auto& prefix : paths) {
        const auto found =
            std::any_of(names.begin(), names.end(), [&](const std::string& name) {
                return fs::path(name).parent_path().generic_string() == prefix
                       && name.ends_with(".safetensors");
            });
        preparation_check(found, "Checkpoint has no weights in required component");
    }
}

std::optional<Bytes> ModelStore::completed_bytes(const CatalogEntry& model) const {
    auto directory = root_ / (model.id + "-" + model.revision);
    bool legacy_experimental = false;
    if (!fs::exists(directory / "complete.json")) {
        const auto legacy = root_ / "experimental" / model.id / model.revision;
        if (fs::exists(legacy / ".verified.json")) {
            directory = legacy;
            legacy_experimental = true;
        } else {
            return std::nullopt;
        }
    }
    try {
        std::vector<ManifestFile> files;
        if (legacy_experimental) {
            const auto marker = read_document(directory / ".verified.json");
            if (marker.value("revision", std::string{}) != model.revision)
                return std::nullopt;
            files = model.manifest;
        } else {
            const auto marker = read_document(directory / "complete.json");
            if (marker.at("revision") != model.revision)
                return std::nullopt;
            files = parse_manifest(marker.at("files"));
            validate_files(model, files);
            if ((model.layout == "composite" || model.layout == "gguf")
                && files != model.manifest)
                return std::nullopt;
            if (model.layout == "single_file"
                && (files.size() != 1 || files.front().algorithm != "sha256"
                    || files.front().digest != model.revision))
                return std::nullopt;
        }
        Bytes total = 0;
        for (const auto& file : files) {
            if (file.size > UINT64_MAX - total)
                return std::nullopt;
            total += file.size;
        }
        for (const auto& file : files) {
            const auto path = directory / file.name;
            for (auto parent = path; parent != root_ && !parent.empty();
                 parent = parent.parent_path())
                if (fs::is_symlink(parent))
                    return std::nullopt;
            if (!fs::is_regular_file(path) || fs::file_size(path) != file.size)
                return std::nullopt;
        }
        return total;
    } catch (const std::exception&) {
        return std::nullopt;
    }
}

bool ModelStore::complete(const CatalogEntry& model) const {
    return completed_bytes(model).has_value();
}

std::optional<fs::path> ModelStore::find_shared_file(
    const ManifestFile& item, const fs::path& exclude_dir
) const {
    if (item.algorithm != "sha256" || !fs::exists(root_))
        return std::nullopt;
    auto check_dir = [&](const fs::path& dir,
                         const std::string& expected_rev) -> std::optional<fs::path> {
        if (dir == exclude_dir || !fs::exists(dir / "complete.json"))
            return std::nullopt;
        try {
            if (!has_no_symlink_ancestors(dir / "complete.json", root_))
                return std::nullopt;
            const auto marker = read_document(dir / "complete.json");
            const auto rev = marker.value("revision", std::string{});
            if (rev.empty() || rev != expected_rev)
                return std::nullopt;
            const auto recorded = parse_manifest(marker.at("files"));
            for (const auto& existing : recorded) {
                if (existing.algorithm != "sha256" || existing.size != item.size
                    || existing.digest != item.digest)
                    continue;
                auto candidate = dir / existing.name;
                std::error_code ec;
                if (!has_no_symlink_ancestors(candidate, root_))
                    continue;
                if (fs::is_regular_file(candidate, ec) && !ec
                    && fs::file_size(candidate, ec) == item.size && !ec) {
                    return candidate;
                }
            }
        } catch (const std::exception&) {
            return std::nullopt;
        }
        return std::nullopt;
    };

    std::set<std::string> visited;
    for (const auto& other : catalog_) {
        const auto name = other.id + "-" + other.revision;
        visited.insert(name);
        if (auto found = check_dir(root_ / name, other.revision))
            return found;
    }

    // Also scan prior verified `<catalog_id>-<old_revision>` directories so
    // catalog revision upgrades reuse unchanged files without re-downloading.
    std::error_code dir_ec;
    for (const auto& entry : fs::directory_iterator(root_, dir_ec)) {
        if (dir_ec)
            break;
        std::error_code st_ec;
        if (entry.is_symlink(st_ec) || st_ec || !entry.is_directory(st_ec) || st_ec)
            continue;
        const auto name = entry.path().filename().string();
        if (name.empty() || name.starts_with('.') || visited.contains(name))
            continue;
        for (const auto& other : catalog_) {
            const auto prefix = other.id + "-";
            if (!name.starts_with(prefix) || name.size() <= prefix.size())
                continue;
            const auto old_rev = name.substr(prefix.size());
            if (auto found = check_dir(entry.path(), old_rev))
                return found;
        }
    }
    return std::nullopt;
}

std::optional<ModelStore::PriorGgufGraftSource>
ModelStore::find_prior_gguf_graft_source(
    const CatalogEntry& model, const ManifestFile& item, const fs::path& exclude_dir
) const {
    if (model.layout != "gguf" || item.algorithm != "sha256"
        || !item.name.ends_with(".gguf") || item.name.starts_with("mmproj-")
        || !fs::exists(root_))
        return std::nullopt;

    auto check_dir = [&](
                         const fs::path& dir, const std::string& expected_rev
                     ) -> std::optional<PriorGgufGraftSource> {
        if (dir == exclude_dir || !fs::exists(dir / "complete.json"))
            return std::nullopt;
        try {
            if (!has_no_symlink_ancestors(dir / "complete.json", root_))
                return std::nullopt;
            const auto marker = read_document(dir / "complete.json");
            const auto rev = marker.value("revision", std::string{});
            if (rev.empty() || rev != expected_rev)
                return std::nullopt;
            const auto recorded = parse_manifest(marker.at("files"));
            for (const auto& existing : recorded) {
                if (existing.name != item.name || existing.algorithm != "sha256"
                    || existing.size != item.size || existing.digest == item.digest)
                    continue;
                auto candidate = dir / existing.name;
                std::error_code ec;
                if (!has_no_symlink_ancestors(candidate, root_))
                    continue;
                if (!fs::is_regular_file(candidate, ec) || ec
                    || fs::file_size(candidate, ec) != item.size || ec)
                    continue;
                if (const auto range = parse_gguf_mtp_range(candidate, item.size)) {
                    return PriorGgufGraftSource{
                        std::move(candidate),
                        GgufMtpRange{
                            range->header_end, range->range_lo, range->range_hi
                        }
                    };
                }
            }
        } catch (const std::exception&) {
            return std::nullopt;
        }
        return std::nullopt;
    };

    std::vector<std::pair<fs::path, std::string>> same_model;
    std::vector<std::pair<fs::path, std::string>> other_models;
    std::error_code dir_ec;
    for (const auto& entry : fs::directory_iterator(root_, dir_ec)) {
        if (dir_ec)
            break;
        std::error_code st_ec;
        if (entry.is_symlink(st_ec) || st_ec || !entry.is_directory(st_ec) || st_ec)
            continue;
        const auto name = entry.path().filename().string();
        if (name.empty() || name.starts_with('.'))
            continue;
        const auto own_prefix = model.id + "-";
        if (name.starts_with(own_prefix) && name.size() > own_prefix.size()) {
            same_model.emplace_back(entry.path(), name.substr(own_prefix.size()));
            continue;
        }
        for (const auto& other : catalog_) {
            if (other.id == model.id)
                continue;
            const auto prefix = other.id + "-";
            if (name.starts_with(prefix) && name.size() > prefix.size()) {
                other_models.emplace_back(entry.path(), name.substr(prefix.size()));
                break;
            }
        }
    }
    for (const auto& [dir, rev] : same_model) {
        if (auto found = check_dir(dir, rev))
            return found;
    }
    for (const auto& [dir, rev] : other_models) {
        if (auto found = check_dir(dir, rev))
            return found;
    }
    return std::nullopt;
}

void ModelStore::prune_superseded_revisions(
    const CatalogEntry& model, const fs::path& keep_dir
) {
    if (!fs::exists(root_))
        return;
    std::set<std::string> active_dirs;
    for (const auto& other : catalog_)
        active_dirs.insert(other.id + "-" + other.revision);
    if (!keep_dir.empty())
        active_dirs.insert(keep_dir.filename().string());

    const auto prefix = model.id + "-";
    std::error_code dir_ec;
    std::vector<fs::path> stale;
    for (const auto& entry : fs::directory_iterator(root_, dir_ec)) {
        if (dir_ec)
            break;
        std::error_code st_ec;
        if (entry.is_symlink(st_ec) || st_ec || !entry.is_directory(st_ec) || st_ec)
            continue;
        const auto name = entry.path().filename().string();
        if (!name.starts_with(prefix) || name.size() <= prefix.size()
            || active_dirs.contains(name))
            continue;
        const auto old_rev = name.substr(prefix.size());
        const auto marker_path = entry.path() / "complete.json";
        if (!has_no_symlink_ancestors(marker_path, root_)
            || !fs::is_regular_file(marker_path, st_ec) || st_ec)
            continue;
        try {
            const auto marker = read_document(marker_path);
            if (marker.value("revision", std::string{}) != old_rev)
                continue;
        } catch (const std::exception&) {
            continue;
        }
        stale.push_back(entry.path());
    }
    for (const auto& path : stale) {
        std::error_code rm_ec;
        fs::remove_all(path, rm_ec);
        std::lock_guard guard(gguf_mutex_);
        gguf_validations_.erase(path.string());
    }
}

std::uint64_t ModelStore::remaining_download_bytes(const CatalogEntry& model) const {
    if (complete(model))
        return 0;
    if (model.manifest.empty())
        return model.estimated_bytes;
    const auto destination = root_ / (model.id + "-" + model.revision);
    const auto stage = root_ / ("." + model.id + ".partial");
    std::uint64_t remaining = 0;
    for (const auto& file : model.manifest) {
        std::uint64_t need_bytes = file.size;
        const auto staged = stage / file.name;
        std::error_code ec;
        if (has_no_symlink_ancestors(staged, root_) && fs::is_regular_file(staged, ec)
            && !ec) {
            const auto sz = fs::file_size(staged, ec);
            if (!ec && sz <= file.size) {
                if (sz == file.size
                    || find_shared_file(file, destination).has_value()) {
                    need_bytes = 0;
                } else {
                    need_bytes = file.size - sz;
                }
            }
        } else if (find_shared_file(file, destination).has_value()) {
            need_bytes = 0;
        } else if (
            const auto graft = find_prior_gguf_graft_source(model, file, destination)
        ) {
            need_bytes = graft->range.header_end
                         + (graft->range.range_hi - graft->range.range_lo);
        }
        if (need_bytes > UINT64_MAX - remaining)
            return UINT64_MAX;
        remaining += need_bytes;
    }
    return remaining;
}

std::uint64_t ModelStore::remaining_download_bytes(const std::string& model) const {
    return remaining_download_bytes(entry(model));
}

bool ModelStore::remove(const std::string& model) {
    const auto& catalog = entry(model);
    if (!fs::exists(root_))
        return false;
    StoreLock lock(root_ / ".download.lock");
    bool removed = false;
    const auto destination = root_ / (catalog.id + "-" + catalog.revision);
    const auto stage = root_ / ("." + catalog.id + ".partial");
    for (const auto& path : {destination, stage}) {
        if (!fs::exists(path))
            continue;
        preparation_check(
            !fs::is_symlink(path), "Checkpoint directory is a symlink", 503
        );
        fs::remove_all(path);
        removed = true;
    }
    {
        std::lock_guard guard(gguf_mutex_);
        gguf_validations_.erase(destination.string());
    }
    return removed;
}

std::vector<ManifestFile>
ModelStore::manifest(const CatalogEntry& model, const std::atomic_bool& cancel) const {
    if (model.layout == "composite" || model.layout == "gguf") {
        validate_files(model, model.manifest);
        return model.manifest;
    }
    Transfer metadata;
    if (model.layout == "single_file") {
        const auto size = fetch(fetch_, model.asset_url, metadata, cancel, true);
        preparation_check(size > 0, "Checkpoint size unavailable");
        std::vector<ManifestFile> files = {
            {model.asset_name, std::uint64_t(size), model.revision, "sha256", ""}
        };
        validate_files(model, files);
        return files;
    }
    const auto repo = model.repo_id, revision = model.revision;
    fetch(
        fetch_,
        "https://huggingface.co/api/models/" + repo + "/revision/" + revision
            + "?blobs=true",
        metadata,
        cancel
    );
    const auto source = Json::parse(metadata.bytes);
    preparation_check(
        source.at("sha").get<std::string>() == revision,
        "Upstream checkpoint revision changed"
    );
    std::vector<ManifestFile> files;
    for (const auto& item : source.at("siblings")) {
        const auto name = item.at("rfilename").get<std::string>();
        if (!allowed(name, model))
            continue;
        const bool large = item.contains("lfs") && !item.at("lfs").is_null();
        files.push_back(
            ManifestFile::parse(
                {{"name", name},
                 {"size", large ? item.at("lfs").at("size") : item.at("size")},
                 {"digest", large ? item.at("lfs").at("sha256") : item.at("blobId")},
                 {"algorithm", large ? "sha256" : "git-sha1"}}
            )
        );
    }
    validate_files(model, files);
    return files;
}

void ModelStore::prepare_gguf(
    const CatalogEntry& catalog,
    const fs::path& destination,
    const std::atomic_bool& cancel
) {
    std::optional<GgufAssetValidation> validation;
    const auto key = destination.string();
    {
        // Download and inference preparation can acquire the same store at once.
        std::lock_guard guard(gguf_mutex_);
        const auto found = gguf_validations_.find(key);
        if (found != gguf_validations_.end())
            validation = found->second;
    }
    prepare_gguf_assets(destination, catalog.asset_name, cancel, &validation);
    validate_text_checkpoint(destination);
    preparation_cancel(cancel);
    {
        std::lock_guard guard(gguf_mutex_);
        gguf_validations_.insert_or_assign(key, std::move(*validation));
    }
}

fs::path
ModelStore::require_local(const std::string& model, const std::atomic_bool& cancel) {
    preparation_cancel(cancel);
    const auto& catalog = entry(model);
    if (catalog.kind == "llm" && catalog.layout == "gguf") {
        if (const auto override_dir = configured_llm_path_override();
            override_dir && model == selected_llm_id()) {
            const auto first_gguf = first_gguf_in_directory(*override_dir);
            prepare_gguf_assets(*override_dir, first_gguf, cancel);
            validate_text_checkpoint(*override_dir);
            return *override_dir;
        }
    }
    preparation_check(
        complete(catalog),
        "Download the checkpoint in Hikari Settings before inference.",
        409
    );
    auto destination = root_ / (catalog.id + "-" + catalog.revision);
    if (!fs::exists(destination / "complete.json")) {
        const auto legacy = root_ / "experimental" / catalog.id / catalog.revision;
        if (fs::exists(legacy / ".verified.json"))
            destination = legacy;
    }
    if (catalog.layout == "gguf")
        prepare_gguf(catalog, destination, cancel);
    else if (catalog.kind == "llm")
        validate_text_checkpoint(destination);
    return destination;
}

fs::path ModelStore::acquire(const std::string& model, const std::atomic_bool& cancel) {
    const auto& catalog = entry(model);
    const auto revision = catalog.revision;
    auto existing_destination = [&]() {
        auto dir = root_ / (model + "-" + revision);
        if (!fs::exists(dir / "complete.json")) {
            const auto legacy = root_ / "experimental" / model / revision;
            if (fs::exists(legacy / ".verified.json"))
                return legacy;
        }
        return dir;
    };
    auto destination = root_ / (model + "-" + revision);
    preparation_cancel(cancel);
    if (complete(catalog)) {
        const auto resolved = existing_destination();
        if (catalog.layout == "gguf")
            prepare_gguf(catalog, resolved, cancel);
        else if (catalog.kind == "llm")
            validate_text_checkpoint(resolved);
        return resolved;
    }
    fs::create_directories(root_);
    StoreLock lock(root_ / ".download.lock", cancel);
    if (complete(catalog)) {
        const auto resolved = existing_destination();
        if (catalog.layout == "gguf")
            prepare_gguf(catalog, resolved, cancel);
        else if (catalog.kind == "llm")
            validate_text_checkpoint(resolved);
        return resolved;
    }
    preparation_check(
        !fs::exists(destination),
        "Checkpoint directory is incomplete; inspect model storage.",
        503
    );
    const auto stage = root_ / ("." + model + ".partial");
    preparation_check(
        !fs::is_symlink(stage), "Checkpoint staging directory is a symlink"
    );
    preparation_check(
        !fs::is_symlink(stage / "complete.json"),
        "Checkpoint completion marker is a symlink"
    );
    const auto files = manifest(catalog, cancel);
    auto ordered = files;
    // Validate all index metadata before transferring any tensor payloads.
    std::stable_partition(ordered.begin(), ordered.end(), [](const auto& file) {
        return file.name.ends_with(".safetensors.index.json");
    });
    if (catalog.kind == "llm")
        std::stable_partition(ordered.begin(), ordered.end(), [](const auto& file) {
            return file.name == "config.json";
        });
    if (catalog.layout == "gguf")
        std::stable_partition(ordered.begin(), ordered.end(), [&](const auto& file) {
            return file.name == catalog.asset_name;
        });
    std::set<std::string> names;
    for (const auto& file : files) {
        names.insert(file.name);
        preparation_check(
            catalog.kind != "llm" || file.name != "config.json"
                || file.size <= 16 * 1024 * 1024,
            "Text checkpoint config exceeds size limit",
            422
        );
        preparation_check(
            !file.name.ends_with(".safetensors.index.json")
                || file.size <= 32 * 1024 * 1024,
            "Checkpoint weight index exceeds size limit"
        );
    }
    preparation_check(
        catalog.kind != "llm" || names.contains("config.json")
            || (catalog.layout == "gguf" && names.contains(catalog.asset_name)),
        "Text checkpoint is missing config.json",
        422
    );
    auto identity_files = files;
    std::sort(
        identity_files.begin(),
        identity_files.end(),
        [](const auto& left, const auto& right) { return left.name < right.name; }
    );
    const Json identity = {
        {"id", catalog.id},
        {"repo_id", catalog.repo_id},
        {"revision", revision},
        {"layout", catalog.layout},
        {"asset_url", catalog.asset_url},
        {"files", identity_files}
    };
    if (fs::exists(stage / "resume.json")) {
        preparation_check(
            read_document(stage / "resume.json") == identity,
            "Checkpoint partial identity changed; inspect model storage.",
            503
        );
    } else {
        fs::create_directory(stage);
        // A process can stop between creating the stage and publishing its identity.
        // Only an otherwise empty stage is safe to initialize without an identity.
        for (const auto& item : fs::directory_iterator(stage))
            preparation_check(
                item.path().filename() == "resume.json.worker.tmp" && !item.is_symlink()
                    && item.is_regular_file(),
                "Checkpoint partial has no identity; inspect model storage.",
                503
            );
        atomic_document(stage / "resume.json", identity);
    }
    std::uint64_t total = 1024ULL * 1024 * 1024, saved = 0, reusable = 0;
    for (const auto& file : files) {
        const auto path = stage / file.name;
        for (auto parent = path; parent != root_ && !parent.empty();
             parent = parent.parent_path())
            preparation_check(
                !fs::is_symlink(parent), "Checkpoint partial is a symlink"
            );
        std::uint64_t staged_size = 0;
        if (fs::exists(path)) {
            preparation_check(
                fs::is_regular_file(path), "Checkpoint partial is not a file"
            );
            staged_size = fs::file_size(path);
            preparation_check(
                staged_size <= file.size, "Checkpoint partial exceeds expected size"
            );
            preparation_check(
                staged_size <= UINT64_MAX - saved, "Checkpoint size overflow"
            );
            saved += staged_size;
        }
        if (staged_size < file.size
            && find_shared_file(file, destination).has_value()) {
            const auto reuse_delta = file.size - staged_size;
            preparation_check(
                reuse_delta <= UINT64_MAX - reusable, "Checkpoint size overflow"
            );
            reusable += reuse_delta;
        }
        const auto size = file.size;
        preparation_check(size <= UINT64_MAX - total, "Checkpoint size overflow");
        total += size;
    }
    const auto required_space =
        (total - saved > reusable) ? (total - saved - reusable) : std::uint64_t(0);
    preparation_check(
        fs::space(root_).available >= required_space,
        "Insufficient space for checkpoint",
        503
    );
    total -= 1024ULL * 1024 * 1024;
    std::uint64_t downloaded = 0, reported = 0;
    if (progress_)
        progress_(model, 0, total);
    auto progress = [&](std::size_t bytes) {
        downloaded += bytes;
        if (progress_
            && (downloaded == total || downloaded - reported >= 4 * 1024 * 1024)) {
            progress_(model, downloaded, total);
            reported = downloaded;
        }
    };
    for (const auto& file : ordered) {
        preparation_cancel(cancel);
        const auto name = file.name;
        const auto target = stage / name;
        bool reused = false;
        if (!fs::exists(target) || fs::file_size(target) != file.size) {
            if (const auto shared = find_shared_file(file, destination)) {
                reused = materialize_shared_file(*shared, target, file, cancel);
                if (reused)
                    progress(file.size);
            }
        }
        if (!reused && !fs::exists(target) && catalog.layout == "gguf") {
            if (const auto graft =
                    find_prior_gguf_graft_source(catalog, file, destination)) {
                std::uint64_t graft_reported = 0;
                auto graft_progress = [&](std::size_t bytes) {
                    graft_reported += bytes;
                    progress(bytes);
                };
                reused = try_graft_gguf_mtp(
                    file.url,
                    graft->path,
                    target,
                    file,
                    graft->range.header_end,
                    graft->range.range_lo,
                    graft->range.range_hi,
                    cancel,
                    fetch_,
                    range_fetch_,
                    graft_progress
                );
                if (!reused && graft_reported > 0) {
                    downloaded = downloaded >= graft_reported
                                     ? (downloaded - graft_reported)
                                     : 0;
                    reported = std::min(reported, downloaded);
                }
            }
        }
        if (!reused) {
            const auto url = (catalog.layout == "composite" || catalog.layout == "gguf")
                                 ? file.url
                             : catalog.layout == "single_file"
                                 ? catalog.asset_url
                                 : "https://huggingface.co/" + catalog.repo_id
                                       + "/resolve/" + revision + "/" + name;
            download(url, target, file, cancel, fetch_, progress);
        }
        if (catalog.layout == "gguf" && name == catalog.asset_name)
            prepare_gguf_assets(stage, name, cancel);
        if (catalog.kind == "llm" && name == "config.json")
            validate_text_checkpoint(stage);
        if (!name.ends_with(".safetensors.index.json"))
            continue;
        const auto index = read_document(stage / name);
        preparation_check(
            index.at("weight_map").is_object() && !index.at("weight_map").empty(),
            "Invalid checkpoint weight index"
        );
        for (const auto& shard : index.at("weight_map")) {
            const auto relative =
                (fs::path(name).parent_path() / shard.get<std::string>())
                    .generic_string();
            preparation_check(
                safe_name(relative) && relative.ends_with(".safetensors")
                    && names.contains(relative),
                "Weight index references missing or unsupported shard"
            );
        }
    }
    preparation_cancel(cancel);
    write_document(stage / "complete.json", {{"revision", revision}, {"files", files}});
    fs::rename(stage, destination);
    prune_superseded_revisions(catalog, destination);
    return destination;
}

std::string ModelStore::selected_llm_id() const {
    const auto selection_path = root_ / "llm-selection.json";
    if (fs::exists(selection_path)) {
        const auto saved =
            read_document(selection_path).value("model_id", std::string{});
        if (is_supported_llm_variant(saved)) {
            return saved;
        }
    }
    const auto lowercase_env = [](const char* name) {
        const char* raw = std::getenv(name);
        std::string value = raw ? raw : "";
        std::transform(value.begin(), value.end(), value.begin(), [](unsigned char c) {
            return char(std::tolower(c));
        });
        return value;
    };
    auto explicit_model = lowercase_env("HIKARI_LLM_MODEL");
    if (!explicit_model.empty()) {
        preparation_check(
            is_supported_llm_variant(explicit_model),
            "Unsupported HIKARI_LLM_MODEL.",
            422
        );
        return explicit_model;
    }
    const auto quant = lowercase_env("HIKARI_LLM_QUANT");
    if (quant.empty() || quant == "iq4_nl" || quant == "iq4-nl" || quant == "q4")
        return "inkling-2-mini-iq4-nl";
    if (quant == "q8_0" || quant == "q8-0" || quant == "q8")
        return "inkling-2-mini-q8-0";
    throw RequestError("Unsupported HIKARI_LLM_QUANT; expected IQ4_NL or Q8_0.", 422);
}

void ModelStore::set_selected_llm_id(const std::string& model) {
    preparation_check(
        is_supported_llm_variant(model), "Unsupported language model variant.", 422
    );
    (void)entry(model);
    fs::create_directories(root_);
    StoreLock lock(root_ / ".settings.lock");
    atomic_document(root_ / "llm-selection.json", {{"model_id", model}});
}

std::size_t ModelStore::default_llm_context() const {
    const char* raw = std::getenv("HIKARI_LLM_CONTEXT_LIMIT");
    if (!raw || !*raw)
        return 65536;
    std::size_t parsed = 0;
    try {
        std::size_t consumed = 0;
        const std::string text(raw);
        const auto value = std::stoull(text, &consumed, 10);
        preparation_check(
            consumed == text.size() && value >= 4096 && value <= 1048576,
            "Invalid HIKARI_LLM_CONTEXT_LIMIT; expected integer between 4096 and "
            "1048576.",
            422
        );
        parsed = std::size_t(value);
    } catch (const RequestError&) {
        throw;
    } catch (const std::exception&) {
        throw RequestError(
            "Invalid HIKARI_LLM_CONTEXT_LIMIT; expected integer between 4096 and "
            "1048576.",
            422
        );
    }
    return parsed;
}

Json ModelStore::context(const std::string& model) const {
    auto fallback = Json(default_llm_context());
    if (!fs::exists(root_ / "context.json"))
        return fallback;
    return read_document(root_ / "context.json").value(model, fallback);
}

void ModelStore::set_context(const std::string& model, const Json& value) {
    preparation_check(
        entry(model).kind == "llm", "This checkpoint is not a language model", 422
    );
    preparation_check(
        value.is_null()
            || (value.is_number_integer() && value > 0 && value <= 2147483647),
        "Invalid context limit",
        422
    );
    const auto maximum = architecture_context(model);
    preparation_check(
        value.is_null() || maximum.is_null() || value <= maximum,
        "Context limit exceeds the checkpoint architecture maximum",
        422
    );
    fs::create_directories(root_);
    // Hold the shared-volume lock across the read as well as the atomic rename.
    StoreLock lock(root_ / ".settings.lock");
    auto values = fs::exists(root_ / "context.json")
                      ? read_document(root_ / "context.json")
                      : Json::object();
    values[model] = value;
    atomic_document(root_ / "context.json", values);
}

Json ModelStore::architecture_context(const std::string& model) const {
    const auto& item = entry(model);
    if (item.kind != "llm" || !complete(item))
        return nullptr;
    const auto config =
        read_document(root_ / (model + "-" + item.revision) / "config.json");
    const auto text = config.value("text_config", config);
    const auto maximum = text.value("max_position_embeddings", Json());
    return maximum.is_number_integer() && maximum > 0 ? maximum : Json(nullptr);
}

Json ModelStore::status() const {
    const auto active_llm = selected_llm_id();
    const bool has_active_llm =
        std::any_of(catalog_.begin(), catalog_.end(), [&](const auto& item) {
            return item.kind == "llm" && item.id == active_llm;
        });
    Json models = Json::array();
    for (const auto& item : catalog_) {
        if (has_active_llm && item.kind == "llm" && item.id != active_llm)
            continue;
        const auto id = item.id;
        const auto text = [](const std::optional<std::string>& value) -> Json {
            return value ? Json(*value) : Json(nullptr);
        };
        Json model = {
            {"id", item.id},
            {"repo_id", item.repo_id},
            {"revision", item.revision},
            {"license", item.license},
            {"estimated_bytes", item.estimated_bytes},
            {"kind", item.kind},
            {"display_name", text(item.display_name)},
            {"short_name", text(item.short_name)},
            {"license_url", text(item.license_url)},
            {"license_notice", text(item.license_notice)},
            {"inference_available", item.inference_available}
        };
        const auto downloaded = completed_bytes(item);
        model["status"] = downloaded ? "complete" : "not_downloaded";
        model["downloaded_bytes"] = downloaded.value_or(0);
        model["total_bytes"] = downloaded.value_or(0);
        model["remaining_download_bytes"] =
            downloaded ? std::uint64_t(0) : remaining_download_bytes(item);
        model["error"] = nullptr;
        model["context_limit"] = nullptr;
        model["architecture_context_limit"] = nullptr;
        try {
            if (item.kind == "llm")
                model["context_limit"] = context(id);
            else
                model["context_limit"] = Json(nullptr);
            model["architecture_context_limit"] = architecture_context(id);
        } catch (const std::exception& error) {
            model["status"] = "failed";
            model["error"] = error.what();
        }
        models.push_back(std::move(model));
    }
    return {{"models", models}, {"selected_model_id", active_llm}};
}
}  // namespace kadan::serving
