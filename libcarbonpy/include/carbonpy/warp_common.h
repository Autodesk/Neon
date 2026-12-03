#pragma once

#include <stdint.h>
#include <string.h>

#if defined(__CUDACC__)
#define CARBON_WARP_HD __device__ __host__ __forceinline__
#else
#define CARBON_WARP_HD inline
#endif

// Warp builds native-type kernel arguments from a byte snapshot of the host value.
#define CARBON_WARP_POD_CTOR(TypeName)                   \
  CARBON_WARP_HD TypeName() = default;                   \
  CARBON_WARP_HD TypeName(const char* bytes, size_t n) { \
    if (n == sizeof(*this)) {                            \
      memcpy(this, bytes, n);                            \
    }                                                    \
  }
