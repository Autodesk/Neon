#pragma once

// NVRTC virtual <stdint.h> for Warp kernels (see carbon/warp_api.py). Warp's crt.h already
// declares the fixed-width types under WP_NO_CRT; repeating an identical typedef is allowed.

typedef signed char int8_t;
typedef signed short int16_t;
typedef signed int int32_t;
typedef signed long long int64_t;
typedef unsigned char uint8_t;
typedef unsigned short uint16_t;
typedef unsigned int uint32_t;
typedef unsigned long long uint64_t;
typedef signed long long intmax_t;
typedef unsigned long long uintmax_t;
typedef signed long intptr_t;
typedef unsigned long uintptr_t;
