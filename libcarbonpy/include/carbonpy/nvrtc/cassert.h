#pragma once

// NVRTC virtual <cassert> for Warp kernels. Warp only defines assert() for CPU modules, so
// native Carbon asserts compile to nothing in Warp CUDA kernels.

#ifndef assert
#define assert(expression) ((void)0)
#endif
