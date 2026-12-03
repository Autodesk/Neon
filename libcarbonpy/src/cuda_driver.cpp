#include <carbonpy/cuda_driver.h>

#include <carbonpy/detail/field_box.h>
#include <carbonpy/detail/sub_grid_box.h>
#include <carbonpy/sub_grid.h>

#include <carbon/access_token.h>
#include <carbon/block.h>
#include <carbon/boundary_mode.h>
#include <carbon/data_view.h>
#include <carbon/dense.h>
#include <carbon/detail/block/static_block.h>
#include <carbon/kernel.h>
#include <carbon/mgrid.h>
#include <carbon/system.h>

#include <cuda.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using carbonpy::detail::dispatch_dtype;
using carbonpy::detail::FieldBox;
using carbonpy::detail::MgridFieldBox;
using BlockGrid = carbon::Block<carbon::detail::block::DefaultStaticBlock>;
using MGridGrid = carbon::MultiResBlock<carbon::DefaultMultiResBlock>;

auto
check_cu(CUresult res,
         const char* op) -> int {
  if (res == CUDA_SUCCESS) {
    return 0;
  }
  const char* name = nullptr;
  const char* msg = nullptr;
  cuGetErrorName(res, &name);
  cuGetErrorString(res, &msg);
  (void)name;
  (void)msg;
  return static_cast<int>(res);
}

auto
int_to_view(int v) -> carbon::DataView {
  switch (v) {
    case 1:
      return carbon::DataView::Internal;
    case 2:
      return carbon::DataView::Boundary;
    default:
      return carbon::DataView::Standard;
  }
}

class CudaDriver {
public:
  explicit CudaDriver(carbon::System* system)
      : system_(system) {
    CUresult res = cuInit(0);
    if (res != CUDA_SUCCESS) {
      throw std::runtime_error("cuInit failed");
    }
    const size_t n = system_->gpu_group().size();
    devices_.resize(n);
    contexts_.resize(n);
    streams_.resize(n);
    for (size_t i = 0; i < n; ++i) {
      const int ord = system_->gpu_group().devices()[i].device_id();
      res = cuDeviceGet(&devices_[i], ord);
      if (res != CUDA_SUCCESS) {
        throw std::runtime_error("cuDeviceGet failed");
      }
      res = cuDevicePrimaryCtxRetain(&contexts_[i], devices_[i]);
      if (res != CUDA_SUCCESS) {
        throw std::runtime_error("cuDevicePrimaryCtxRetain failed");
      }
      res = cuCtxSetCurrent(contexts_[i]);
      if (res != CUDA_SUCCESS) {
        throw std::runtime_error("cuCtxSetCurrent failed");
      }
      cudaStream_t stream{};
      if (cudaStreamCreate(&stream) != cudaSuccess) {
        throw std::runtime_error("cudaStreamCreate failed");
      }
      streams_[i] = stream;
    }
  }

  ~CudaDriver() {
    for (size_t i = 0; i < streams_.size(); ++i) {
      if (streams_[i] != nullptr) {
        cudaStreamDestroy(streams_[i]);
      }
      if (contexts_[i] != nullptr) {
        cuDevicePrimaryCtxRelease(devices_[i]);
      }
    }
  }

  [[nodiscard]] auto
  gpu_count() const -> size_t {
    return system_->gpu_group().size();
  }

  auto
  ensure_stream_slots(size_t count) -> void {
    if (count <= stream_slots_) {
      return;
    }
    while (extra_streams_.size() + 1U < count) {
      std::vector<cudaStream_t> row(streams_.size(), nullptr);
      for (size_t g = 0; g < streams_.size(); ++g) {
        CUresult res = cuCtxSetCurrent(contexts_[g]);
        if (res != CUDA_SUCCESS) {
          throw std::runtime_error("cuCtxSetCurrent failed");
        }
        if (cudaStreamCreate(&row[g]) != cudaSuccess) {
          throw std::runtime_error("cudaStreamCreate failed");
        }
      }
      extra_streams_.push_back(std::move(row));
    }
    stream_slots_ = count;
  }

  [[nodiscard]] auto
  stream_slot_count() const -> size_t {
    return stream_slots_;
  }

  [[nodiscard]] auto
  stream_at(size_t slot,
            size_t gpu) const -> cudaStream_t {
    if (slot == 0U) {
      return streams_.at(gpu);
    }
    return extra_streams_.at(slot - 1U).at(gpu);
  }

  auto
  set_device(size_t gpu) const -> int {
    return check_cu(cuCtxSetCurrent(contexts_.at(gpu)), "cuCtxSetCurrent");
  }

  auto
  sync_stream_slots(size_t slot_count) const -> void {
    const size_t n = streams_.size();
    for (size_t s = 0; s < slot_count; ++s) {
      for (size_t g = 0; g < n; ++g) {
        (void)set_device(g);
        cudaStreamSynchronize(stream_at(s, g));
      }
    }
  }

  /** 1-D launch of @p threads threads (Warp's external entry-point ABI). */
  auto
  launch(size_t gpu,
         CUfunction function,
         uint64_t threads,
         unsigned block_dim,
         void** kernel_params,
         cudaStream_t stream) const -> int {
    const uint64_t blocks = (threads + block_dim - 1U) / block_dim;
    if (blocks > 2147483647U) {
      return -1;
    }
    const int rc = set_device(gpu);
    if (rc != 0) {
      return rc;
    }
    return check_cu(cuLaunchKernel(function, static_cast<unsigned>(blocks), 1, 1, block_dim, 1, 1,
                                   0, static_cast<CUstream>(stream), kernel_params, nullptr),
                    "cuLaunchKernel");
  }

private:
  carbon::System* system_;
  std::vector<CUdevice> devices_;
  std::vector<CUcontext> contexts_;
  std::vector<cudaStream_t> streams_;
  size_t stream_slots_{1U};
  std::vector<std::vector<cudaStream_t>> extra_streams_;
};

/** CUmodules a kernel loaded through @c carbonpy_kernel_load_function, one per (gpu, path). */
class KernelModules {
public:
  KernelModules() = default;
  KernelModules(const KernelModules&) = delete;
  auto
  operator=(const KernelModules&) -> KernelModules& = delete;

  auto
  load_function(const CudaDriver& driver,
                size_t gpu,
                const char* path,
                const char* symbol,
                CUfunction* out) -> int {
    int rc = driver.set_device(gpu);
    if (rc != 0) {
      return rc;
    }
    CUmodule module = nullptr;
    for (const auto& entry : entries_) {
      if (entry.gpu == gpu && entry.path == path) {
        module = entry.module;
        break;
      }
    }
    if (module == nullptr) {
      rc = check_cu(cuModuleLoad(&module, path), "cuModuleLoad");
      if (rc != 0) {
        return rc;
      }
      entries_.push_back(Entry{gpu, path, module});
    }
    return check_cu(cuModuleGetFunction(out, module, symbol), "cuModuleGetFunction");
  }

  // Queued launches may still reference the functions, so drain every stream first.
  auto
  unload(const CudaDriver& driver) noexcept -> void {
    if (entries_.empty()) {
      return;
    }
    try {
      driver.sync_stream_slots(driver.stream_slot_count());
    } catch (...) {
    }
    for (const auto& entry : entries_) {
      (void)driver.set_device(entry.gpu);
      cuModuleUnload(entry.module);
    }
    entries_.clear();
  }

private:
  struct Entry {
    size_t gpu;
    std::string path;
    CUmodule module;
  };
  std::vector<Entry> entries_;
};

}  // namespace

extern "C" auto
carbonpy_cuda_driver_new(void** handle,
                         void* system_handle) -> int {
  if (handle == nullptr || system_handle == nullptr) {
    return -1;
  }
  try {
    auto* sys = static_cast<carbon::System*>(system_handle);
    *handle = new CudaDriver(sys);
    return 0;
  } catch (...) {
    return -1;
  }
}

extern "C" auto
carbonpy_cuda_driver_delete(void** handle) -> int {
  if (handle == nullptr || *handle == nullptr) {
    return -1;
  }
  delete static_cast<CudaDriver*>(*handle);
  *handle = nullptr;
  return 0;
}

namespace {

auto
append_dense_token(std::vector<carbon::AccessToken>& tokens,
                   FieldBox* box,
                   carbon::AccessMode mode,
                   carbon::AccessPattern pattern) -> int {
  if (box == nullptr || box->field == nullptr) {
    return -1;
  }
  auto push = [&](auto* field) -> int {
    carbon::AccessToken token{field->gpu_buffers().get_uid(),
                              carbon::ResourceKind::Field,
                              mode,
                              pattern,
                              field->name(),
                              {}};
    if (pattern == carbon::AccessPattern::Stencil &&
        (mode == carbon::AccessMode::Read || mode == carbon::AccessMode::ReadWrite)) {
      using FieldT = std::decay_t<decltype(*field)>;
      token.halo_factory = std::make_shared<carbon::detail::TypedHaloFactory<FieldT>>(*field);
    }
    tokens.push_back(std::move(token));
    return 0;
  };
  return dispatch_dtype(box->dtype, [&]<typename T>() -> int {
    switch (box->components) {
#define CARBON_CASE(C) \
  case C:              \
    return push(static_cast<carbon::Dense::Field<T, C>*>(box->field));
      CARBON_FOR_EACH_COMPONENT_COUNT(CARBON_CASE)
#undef CARBON_CASE
      default:
        return -1;
    }
  });
}

auto
append_block_token(std::vector<carbon::AccessToken>& tokens,
                   FieldBox* box,
                   carbon::AccessMode mode,
                   carbon::AccessPattern pattern) -> int {
  if (box == nullptr || box->field == nullptr) {
    return -1;
  }
  auto push = [&](auto* field) -> int {
    carbon::AccessToken token{field->gpu_buffers().get_uid(),
                              carbon::ResourceKind::Field,
                              mode,
                              pattern,
                              field->name(),
                              {}};
    if (pattern == carbon::AccessPattern::Stencil &&
        (mode == carbon::AccessMode::Read || mode == carbon::AccessMode::ReadWrite)) {
      using FieldT = std::decay_t<decltype(*field)>;
      token.halo_factory = std::make_shared<carbon::detail::TypedHaloFactory<FieldT>>(*field);
    }
    tokens.push_back(std::move(token));
    return 0;
  };
  return dispatch_dtype(box->dtype, [&]<typename T>() -> int {
    switch (box->components) {
#define CARBON_CASE(C) \
  case C:              \
    return push(static_cast<BlockGrid::Field<T, C>*>(box->field));
      CARBON_FOR_EACH_COMPONENT_COUNT(CARBON_CASE)
#undef CARBON_CASE
      default:
        return -1;
    }
  });
}

auto
append_mgrid_token(std::vector<carbon::AccessToken>& tokens,
                   int level,
                   MgridFieldBox* box,
                   carbon::AccessMode mode,
                   carbon::AccessPattern pattern) -> int {
  if (box == nullptr || box->field == nullptr) {
    return -1;
  }
  auto push = [&](auto* field) -> int {
    const auto view = field->level_view(level);
    carbon::AccessToken token{view.gpu_buffers().get_uid(),
                              carbon::ResourceKind::Field,
                              mode,
                              pattern,
                              view.name(),
                              {},
                              {}};
    if (pattern == carbon::AccessPattern::Stencil &&
        (mode == carbon::AccessMode::Read || mode == carbon::AccessMode::ReadWrite)) {
      using ViewT = std::decay_t<decltype(view)>;
      token.halo_factory = std::make_shared<carbon::detail::TypedHaloFactory<ViewT>>(view);
    }
    tokens.push_back(std::move(token));
    return 0;
  };
  return dispatch_dtype(box->dtype, [&]<typename T>() -> int {
    switch (box->components) {
#define CARBON_CASE(C) \
  case C:              \
    return push(static_cast<MGridGrid::Field<T, C>*>(box->field));
      CARBON_FOR_EACH_COMPONENT_COUNT(CARBON_CASE)
#undef CARBON_CASE
      default:
        return -1;
    }
  });
}

struct WarpKernel {
  static constexpr int kDataViews = 3;
  static constexpr unsigned kBlockDim = 256U;

  CudaDriver* driver{};
  std::string name;
  int arg_count{0};
  // Indexed by (gpu * kDataViews + view) * arg_count + slot.
  std::vector<std::vector<unsigned char>> args;
  // Indexed by gpu * kDataViews + view.
  std::vector<uint64_t> launch_sizes;
  std::vector<CUfunction> functions;
  KernelModules modules;
  std::vector<carbon::AccessToken> tokens;

  WarpKernel(CudaDriver* drv,
             int n_args,
             std::string kernel_name)
      : driver(drv),
        name(std::move(kernel_name)),
        arg_count(n_args) {
    const size_t n_gpus = driver->gpu_count();
    args.resize(n_gpus * kDataViews * static_cast<size_t>(arg_count));
    launch_sizes.assign(n_gpus * kDataViews, 0U);
    functions.assign(n_gpus, nullptr);
  }

  WarpKernel(const WarpKernel&) = delete;
  auto
  operator=(const WarpKernel&) -> WarpKernel& = delete;

  ~WarpKernel() {
    modules.unload(*driver);
  }

  [[nodiscard]] auto
  view_index(size_t gpu,
             carbon::DataView view) const -> size_t {
    return gpu * kDataViews + static_cast<size_t>(view);
  }
};

auto
launch_warp_kernel_gpu(WarpKernel* kernel,
                       size_t gpu,
                       carbon::DataView view,
                       cudaStream_t stream) -> int {
  if (kernel == nullptr || gpu >= kernel->functions.size()) {
    return -1;
  }
  const size_t vi = kernel->view_index(gpu, view);
  const uint64_t threads = kernel->launch_sizes[vi];
  CUfunction function = kernel->functions[gpu];
  if (threads == 0U || function == nullptr) {
    return 0;
  }
  std::vector<void*> params(static_cast<size_t>(kernel->arg_count));
  for (size_t slot = 0; slot < params.size(); ++slot) {
    params[slot] = kernel->args[vi * static_cast<size_t>(kernel->arg_count) + slot].data();
  }
  return kernel->driver->launch(gpu, function, threads, WarpKernel::kBlockDim,
                                params.empty() ? nullptr : params.data(), stream);
}

}  // namespace

extern "C" auto
carbonpy_kernel_new(void** handle,
                    void* driver_handle,
                    int arg_count,
                    const char* name) -> int {
  if (handle == nullptr || driver_handle == nullptr || arg_count < 0) {
    return -1;
  }
  try {
    *handle = new WarpKernel(static_cast<CudaDriver*>(driver_handle), arg_count,
                             name != nullptr ? name : "carbon_kernel");
    return 0;
  } catch (...) {
    return -1;
  }
}

extern "C" auto
carbonpy_kernel_delete(void** handle) -> int {
  if (handle == nullptr || *handle == nullptr) {
    return -1;
  }
  delete static_cast<WarpKernel*>(*handle);
  *handle = nullptr;
  return 0;
}

extern "C" auto
carbonpy_kernel_set_arg(void* kernel_handle,
                        int gpu,
                        int data_view,
                        int slot,
                        const void* data,
                        size_t size) -> int {
  if (kernel_handle == nullptr || (data == nullptr && size > 0U)) {
    return -1;
  }
  try {
    auto* kernel = static_cast<WarpKernel*>(kernel_handle);
    if (gpu < 0 || static_cast<size_t>(gpu) >= kernel->functions.size() || data_view < 0 ||
        data_view >= WarpKernel::kDataViews || slot < 0 || slot >= kernel->arg_count) {
      return -1;
    }
    const size_t vi = kernel->view_index(static_cast<size_t>(gpu), int_to_view(data_view));
    auto& bytes =
        kernel->args[vi * static_cast<size_t>(kernel->arg_count) + static_cast<size_t>(slot)];
    const auto* begin = static_cast<const unsigned char*>(data);
    bytes.assign(begin, begin + size);
    return 0;
  } catch (...) {
    return -1;
  }
}

extern "C" auto
carbonpy_kernel_set_launch_size(void* kernel_handle,
                                int gpu,
                                int data_view,
                                uint64_t threads) -> int {
  if (kernel_handle == nullptr) {
    return -1;
  }
  auto* kernel = static_cast<WarpKernel*>(kernel_handle);
  if (gpu < 0 || static_cast<size_t>(gpu) >= kernel->functions.size() || data_view < 0 ||
      data_view >= WarpKernel::kDataViews) {
    return -1;
  }
  kernel->launch_sizes[kernel->view_index(static_cast<size_t>(gpu), int_to_view(data_view))] =
      threads;
  return 0;
}

extern "C" auto
carbonpy_kernel_load_function(void* kernel_handle,
                              int gpu,
                              const char* path,
                              const char* symbol) -> int {
  if (kernel_handle == nullptr || path == nullptr || symbol == nullptr) {
    return -1;
  }
  try {
    auto* kernel = static_cast<WarpKernel*>(kernel_handle);
    if (gpu < 0 || static_cast<size_t>(gpu) >= kernel->functions.size()) {
      return -1;
    }
    return kernel->modules.load_function(*kernel->driver, static_cast<size_t>(gpu), path, symbol,
                                         &kernel->functions[static_cast<size_t>(gpu)]);
  } catch (...) {
    return -1;
  }
}

extern "C" auto
carbonpy_kernel_add_token(void* kernel_handle,
                          int grid_kind,
                          void* field_handle,
                          int level,
                          int access_mode,
                          int access_pattern) -> int {
  if (kernel_handle == nullptr || field_handle == nullptr) {
    return -1;
  }
  try {
    auto& tokens = static_cast<WarpKernel*>(kernel_handle)->tokens;
    const auto mode = static_cast<carbon::AccessMode>(access_mode);
    const auto pattern = static_cast<carbon::AccessPattern>(access_pattern);
    switch (grid_kind) {
      case 0:
        return append_dense_token(tokens, static_cast<FieldBox*>(field_handle), mode, pattern);
      case 1:
        return append_block_token(tokens, static_cast<FieldBox*>(field_handle), mode, pattern);
      case 2:
        return append_mgrid_token(tokens, level, static_cast<MgridFieldBox*>(field_handle), mode,
                                  pattern);
      case 3:
        return carbonpy::detail::append_sub_grid_token(tokens, field_handle, mode, pattern);
      default:
        return -1;
    }
  } catch (...) {
    return -1;
  }
}

extern "C" auto
carbonpy_kernel_set_sub_grid_region(void* kernel_handle,
                                    void* sub_grid_handle) -> int {
  if (kernel_handle == nullptr || sub_grid_handle == nullptr) {
    return -1;
  }
  try {
    const carbon::RegionMask mask = carbonpy::detail::sub_grid_mask(sub_grid_handle);
    for (auto& token : static_cast<WarpKernel*>(kernel_handle)->tokens) {
      if (token.pattern == carbon::AccessPattern::Map) {
        token.mask = mask;
      }
    }
    return 0;
  } catch (...) {
    return -1;
  }
}

extern "C" auto
carbonpy_kernel_run(void* kernel_handle,
                    int stream_idx,
                    int data_view) -> int {
  if (kernel_handle == nullptr) {
    return -1;
  }
  try {
    auto* kernel = static_cast<WarpKernel*>(kernel_handle);
    const auto view = int_to_view(data_view);
    const size_t slot = stream_idx < 0 ? 0U : static_cast<size_t>(stream_idx);
    kernel->driver->ensure_stream_slots(slot + 1U);
    const size_t n = kernel->driver->gpu_count();
    for (size_t g = 0; g < n; ++g) {
      const int rc = launch_warp_kernel_gpu(kernel, g, view, kernel->driver->stream_at(slot, g));
      if (rc != 0) {
        return rc;
      }
    }
    kernel->driver->sync_stream_slots(slot + 1U);
    return 0;
  } catch (...) {
    return -1;
  }
}

namespace carbonpy::detail {

auto
launch_warp_kernel_on_carbon_stream(void* kernel_handle,
                                    size_t gpu,
                                    void* native_stream,
                                    carbon::DataView view) -> int {
  if (kernel_handle == nullptr || native_stream == nullptr) {
    return -1;
  }
  try {
    return launch_warp_kernel_gpu(static_cast<WarpKernel*>(kernel_handle), gpu, view,
                                  static_cast<cudaStream_t>(native_stream));
  } catch (...) {
    return -1;
  }
}

auto
warp_kernel_tokens(void* kernel_handle) -> const std::vector<carbon::AccessToken>& {
  return static_cast<WarpKernel*>(kernel_handle)->tokens;
}

auto
warp_kernel_name(void* kernel_handle) -> const std::string& {
  return static_cast<WarpKernel*>(kernel_handle)->name;
}

}  // namespace carbonpy::detail
