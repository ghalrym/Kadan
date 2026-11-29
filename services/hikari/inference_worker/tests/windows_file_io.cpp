#include <filesystem>
#include <fstream>
#include <iostream>
#include <vector>

// windows.h must be included before winioctl.h.
// clang-format off
#include <windows.h>
#include <winioctl.h>
// clang-format on

#include "kadan/gguf_checkpoint.hpp"
#include "kadan/preparation.hpp"
#include "kadan/windows_output.hpp"

static void check(bool condition, const char* message) {
    if (!condition)
        throw std::runtime_error(message);
}

template <class F> static void rejects(F action) {
    bool rejected = false;
    try {
        action();
    } catch (const std::exception&) {
        rejected = true;
    }
    check(rejected, "operation should have failed");
}

int main() {
    const auto root = std::filesystem::temp_directory_path()
                      / ("kadan-file-test-" + std::to_string(GetCurrentProcessId()));
    check(
        std::filesystem::create_directory(root), "temporary test folder already exists"
    );
    auto cleanup = [&] {
        check(
            std::filesystem::canonical(root).parent_path()
                == std::filesystem::canonical(std::filesystem::temp_directory_path()),
            "unexpected cleanup path"
        );
        std::filesystem::remove_all(root);
    };
    try {
        std::atomic_bool cancel{false};
        const auto digest_file = root / "digest.txt";
        {
            std::ofstream output(digest_file, std::ios::binary);
            output << "abc";
        }
        check(
            kadan::serving::file_digest(digest_file, cancel)
                == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
            "checkpoint SHA256 failed on the Windows stack"
        );
        std::vector<std::uint8_t> bytes{'G', 'G', 'U', 'F', 3, 0, 0, 0};
        auto number = [&](std::uint64_t value, int width = 8) {
            for (int i = 0; i < width; ++i)
                bytes.push_back(std::uint8_t(value >> (8 * i)));
        };
        auto text = [&](const std::string& value) {
            number(value.size());
            bytes.insert(bytes.end(), value.begin(), value.end());
        };
        number(0);
        number(1);
        text("general.name");
        number(8, 4);
        text("Windows metadata test");
        const auto model = root / "metadata.gguf";
        kadan::platform::write_new_output(model, bytes, cancel);
        {
            kadan::checkpoint::GgufMetadata metadata(model.string(), cancel);
            check(metadata.tensor_count() == 0, "unexpected tensor payload");
            check(
                metadata.string("general.name") == "Windows metadata test",
                "metadata read failed"
            );
            check(metadata.identity().file_size == bytes.size(), "file size mismatch");
            check(
                metadata.identity()
                    == kadan::checkpoint::GgufMetadata::file_identity(model.string()),
                "unstable identity"
            );
        }
        rejects([&] { kadan::platform::write_new_output(model, bytes, cancel); });
        check(
            std::filesystem::file_size(model) == bytes.size(),
            "existing output overwritten"
        );
        const auto sparse = root / "large.gguf";
        kadan::platform::write_new_output(sparse, bytes, cancel);
        HANDLE sparse_handle = CreateFileW(
            sparse.c_str(), GENERIC_WRITE, 0, nullptr, OPEN_EXISTING, 0, nullptr
        );
        check(sparse_handle != INVALID_HANDLE_VALUE, "sparse file open failed");
        DWORD returned = 0;
        const bool marked_sparse = DeviceIoControl(
                                       sparse_handle,
                                       FSCTL_SET_SPARSE,
                                       nullptr,
                                       0,
                                       nullptr,
                                       0,
                                       &returned,
                                       nullptr
                                   )
                                   != 0;
        CloseHandle(sparse_handle);
        check(marked_sparse, "sparse file setup failed");
        constexpr std::uint64_t large_size = (std::uint64_t(1) << 32) + 4096;
        std::filesystem::resize_file(sparse, large_size);
        check(
            kadan::checkpoint::GgufMetadata::file_identity(sparse.string()).file_size
                == large_size,
            "large model size truncated"
        );
        const auto invalid = root / "invalid.gguf";
        std::vector<std::uint8_t> zeros(24);
        kadan::platform::write_new_output(invalid, zeros, cancel);
        rejects([&] {
            kadan::checkpoint::GgufMetadata metadata(invalid.string(), cancel);
        });
        cancel = true;
        rejects([&] {
            kadan::checkpoint::GgufMetadata metadata(model.string(), cancel);
        });
        const auto cancelled = root / "cancelled.wav";
        rejects([&] { kadan::platform::write_new_output(cancelled, bytes, cancel); });
        check(!std::filesystem::exists(cancelled), "cancelled output was published");
        cleanup();
        std::cout << "Windows metadata, large-file identity, output exclusivity and "
                     "cancellation passed.\n";
        return 0;
    } catch (const std::exception& error) {
        cleanup();
        std::cerr << error.what() << '\n';
        return 1;
    }
}
