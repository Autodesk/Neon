#include <carbonpy/warp_kernel.h>

#include <carbon/data_view.h>
#include <carbon/detail/kernel_impl.h>
#include <carbon/logging.h>
#include <carbon/system.h>

#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace carbonpy {
namespace {

class GeneratedWarpKernelImpl final : public carbon::detail::KernelImpl {
public:
  explicit GeneratedWarpKernelImpl(void* kernel,
                                   std::vector<carbon::AccessToken> tokens,
                                   std::string name)
      : KernelImpl(std::move(name)),
        kernel_(kernel),
        tokens_(std::move(tokens)) {}

  auto
  launch(const carbon::Stream& stream,
         carbon::DataView view) -> void override {
    launch_on_device(stream, view);
  }

  auto
  launch_on_device(const carbon::Stream& stream,
                   carbon::DataView view) -> void override {
    if (kernel_ == nullptr) {
      carbon::log::throw_with_log<std::runtime_error>(
          "GeneratedWarpKernelImpl::launch_on_device: kernel handle is null");
    }
    const size_t n = stream.size();
    for (size_t g = 0; g < n; ++g) {
      const int rc =
          detail::launch_warp_kernel_on_carbon_stream(kernel_, g, stream.native_at(g), view);
      if (rc != 0) {
        carbon::log::throw_with_log<std::runtime_error>(
            "GeneratedWarpKernelImpl::launch_on_device: launch failed on gpu {} (rc={})", g, rc);
      }
    }
  }

  [[nodiscard]] auto
  runs_on_device() const noexcept -> bool override {
    return true;
  }

  [[nodiscard]] auto
  kind() const noexcept -> carbon::KernelKind override {
    return carbon::KernelKind::Compute;
  }

  [[nodiscard]] auto
  tokens() const noexcept -> const std::vector<carbon::AccessToken>& override {
    return tokens_;
  }

private:
  void* kernel_{};
  std::vector<carbon::AccessToken> tokens_;
};

}  // namespace

auto
make_warp_kernel(void* kernel_handle) -> carbon::Kernel {
  auto impl = std::make_shared<GeneratedWarpKernelImpl>(kernel_handle,
                                                        detail::warp_kernel_tokens(kernel_handle),
                                                        detail::warp_kernel_name(kernel_handle));
  return carbon::Kernel::from_impl(std::move(impl));
}

}  // namespace carbonpy
