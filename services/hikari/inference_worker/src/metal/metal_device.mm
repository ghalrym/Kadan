#include "metal_device.hpp"

#ifdef __APPLE__

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <cstdio>

namespace kadan::metal {
namespace {

std::string format_uuid(std::uint64_t registry_id) {
    char buf[32]{};
    std::snprintf(
        buf,
        sizeof(buf),
        "metal-%016llx",
        static_cast<unsigned long long>(registry_id)
    );
    return std::string(buf);
}

DeviceInfo describe_device(id<MTLDevice> dev) {
    DeviceInfo info{};
    info.registry_id = static_cast<std::uint64_t>(dev.registryID);
    info.uuid = format_uuid(info.registry_id);
    if (dev.name != nil)
        info.name = std::string(dev.name.UTF8String);
    info.total_bytes = static_cast<std::uint64_t>(dev.recommendedMaxWorkingSetSize);
    info.used_bytes = static_cast<std::uint64_t>(dev.currentAllocatedSize);
    info.unified_memory = dev.hasUnifiedMemory ? true : false;
    return info;
}

}  // namespace

std::vector<DeviceInfo> probe_devices() {
    std::vector<DeviceInfo> out;
    @autoreleasepool {
        id<MTLDevice> default_dev = MTLCreateSystemDefaultDevice();
        const std::uint64_t default_id =
            default_dev != nil ? static_cast<std::uint64_t>(default_dev.registryID) : 0;

        NSArray<id<MTLDevice>>* all = MTLCopyAllDevices();
        if (all != nil && all.count > 0) {
            out.reserve(static_cast<std::size_t>(all.count));
            for (id<MTLDevice> dev in all) {
                if (dev == nil)
                    continue;
                out.push_back(describe_device(dev));
            }
            if (default_id != 0) {
                auto it = std::find_if(
                    out.begin(), out.end(), [default_id](const DeviceInfo& d) {
                        return d.registry_id == default_id;
                    }
                );
                if (it != out.end() && it != out.begin())
                    std::iter_swap(out.begin(), it);
            }
        } else if (default_dev != nil) {
            out.push_back(describe_device(default_dev));
        }
    }
    return out;
}

}  // namespace kadan::metal

#endif  // __APPLE__
