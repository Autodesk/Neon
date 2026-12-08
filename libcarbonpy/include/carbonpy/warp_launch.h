#pragma once

#include "carbonpy/warp_common.h"

// Launch glue for generated Dense kernels (carbon.launch), kept out of carbon.ops: the CUDA
// thread mapping is not part of the Carbon API, mirroring how native dense_grid_kernel turns
// the thread coordinate into view-relative (ix, iy, iz) before calling Span::set_and_validate.
namespace carbon_warp {
namespace launch {

#if defined(__CUDA_ARCH__)
// Dense kernels run on a 3D grid covering the view's iter_extent
// (carbonpy_kernel_set_launch_shape).
CARBON_WARP_HD void
thread_ijk(int32_t& ix,
           int32_t& iy,
           int32_t& iz) {
  ix = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
  iy = static_cast<int32_t>(blockIdx.y * blockDim.y + threadIdx.y);
  iz = static_cast<int32_t>(blockIdx.z * blockDim.z + threadIdx.z);
}
#endif  // __CUDA_ARCH__

}  // namespace launch
}  // namespace carbon_warp
