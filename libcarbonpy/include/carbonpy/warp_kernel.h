#pragma once

#include <carbon/data_view.h>
#include <carbon/kernel.h>

#include <string>
#include <vector>

#ifdef __cplusplus

namespace carbonpy {

/** Wrap a @c carbonpy_kernel_new handle (a Warp-generated kernel) as a carbon::Kernel. */
[[nodiscard]] auto
make_warp_kernel(void* kernel_handle) -> carbon::Kernel;

namespace detail {

auto
launch_warp_kernel_on_carbon_stream(void* kernel_handle,
                                    size_t gpu,
                                    void* native_stream,
                                    carbon::DataView view) -> int;

[[nodiscard]] auto
warp_kernel_tokens(void* kernel_handle) -> const std::vector<carbon::AccessToken>&;

[[nodiscard]] auto
warp_kernel_name(void* kernel_handle) -> const std::string&;

}  // namespace detail

}  // namespace carbonpy

#endif
