#include <carbonpy/carbonpy.h>

#include <carbon/carbon.h>
#include <carbon/devices.h>
#include <carbon/logging.h>
#include <carbon/system.h>

#include <algorithm>
#include <memory>
#include <mutex>

namespace {

std::once_flag g_init_once;
bool g_initialized = false;

}  // namespace

extern "C" auto
carbonpy_init() -> int {
  std::call_once(g_init_once, []() {
    carbon::init();
    g_initialized = true;
  });
  return 0;
}

extern "C" auto
carbonpy_shutdown() -> int {
  return 0;
}

extern "C" auto
carbonpy_device_count() -> int {
  carbonpy_init();
  return carbon::device_count();
}

extern "C" auto
carbonpy_system_new(void** handle) -> int {
  if (handle == nullptr) {
    return -1;
  }
  carbonpy_init();
  try {
    auto devices = carbon::get_all_devices();
    auto sys = std::make_unique<carbon::System>(carbon::detail::GpuGroup{std::move(devices)});
    *handle = sys.release();
    return 0;
  } catch (...) {
    return -1;
  }
}

extern "C" auto
carbonpy_system_new_devices(void** handle,
                            const int* device_ids,
                            int count) -> int {
  if (handle == nullptr || device_ids == nullptr || count < 1) {
    return -1;
  }
  carbonpy_init();
  try {
    const int visible = carbon::device_count();
    std::vector<carbon::detail::Gpu> devices;
    devices.reserve(static_cast<size_t>(count));
    for (int i = 0; i < count; ++i) {
      const int id = device_ids[i];
      if (id < 0 || id >= visible || std::find(device_ids, device_ids + i, id) != device_ids + i) {
        CARBON_LOG_ERROR(
            "carbonpy_system_new_devices: device {} is not a distinct visible device (have {})", id,
            visible);
        return -1;
      }
      devices.emplace_back(id);
    }
    auto sys = std::make_unique<carbon::System>(carbon::detail::GpuGroup{std::move(devices)});
    *handle = sys.release();
    return 0;
  } catch (...) {
    return -1;
  }
}

extern "C" auto
carbonpy_system_gpu_count(void* handle) -> int {
  if (handle == nullptr) {
    return -1;
  }
  return static_cast<int>(static_cast<carbon::System*>(handle)->gpu_group().devices().size());
}

extern "C" auto
carbonpy_system_device_id(void* handle,
                          int gpu) -> int {
  if (handle == nullptr) {
    return -1;
  }
  const auto& devices = static_cast<carbon::System*>(handle)->gpu_group().devices();
  if (gpu < 0 || static_cast<size_t>(gpu) >= devices.size()) {
    return -1;
  }
  return devices[static_cast<size_t>(gpu)].device_id();
}

extern "C" auto
carbonpy_system_delete(void** handle) -> int {
  if (handle == nullptr || *handle == nullptr) {
    return -1;
  }
  delete static_cast<carbon::System*>(*handle);
  *handle = nullptr;
  return 0;
}
