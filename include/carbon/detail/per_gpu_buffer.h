#pragma once

#include <array>
#include <cstddef>
#include <vector>

namespace carbon {
namespace detail {

/**
 * @brief Per-GPU scratch array stored inline for up to @p N GPUs and on the heap beyond,
 *        so per-launch fan-outs (error codes, stage outcomes) do not allocate.
 */
template <typename T, size_t N = 16U>
class PerGpuBuffer {
public:
  explicit PerGpuBuffer(size_t n,
                        const T& fill = T{})
      : n_(n) {
    if (n_ > N) {
      heap_.assign(n_, fill);
    } else {
      inline_.fill(fill);
    }
  }

  PerGpuBuffer(const PerGpuBuffer&) = delete;
  auto
  operator=(const PerGpuBuffer&) -> PerGpuBuffer& = delete;

  [[nodiscard]] auto
  operator[](size_t i) noexcept -> T& {
    return n_ > N ? heap_[i] : inline_[i];
  }

  [[nodiscard]] auto
  operator[](size_t i) const noexcept -> const T& {
    return n_ > N ? heap_[i] : inline_[i];
  }

  [[nodiscard]] auto
  size() const noexcept -> size_t {
    return n_;
  }

private:
  size_t n_;
  std::array<T, N> inline_{};
  std::vector<T> heap_{};
};

}  // namespace detail
}  // namespace carbon
