#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace kadan::metal {

struct DeviceInfo {
    std::uint64_t registry_id = 0;
    std::string uuid;
    std::string name;
    std::uint64_t total_bytes = 0;
    std::uint64_t used_bytes = 0;
    bool unified_memory = false;
};

// Enumerates available Metal GPU devices on macOS.
// The default system Metal device (if any) is placed at index 0.
std::vector<DeviceInfo> probe_devices();

}  // namespace kadan::metal
