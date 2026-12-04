#pragma once

// NVRTC virtual <limits> for Warp kernels: std::numeric_limits for the integer types.

namespace std {

template <typename T>
struct numeric_limits {
  static constexpr bool is_specialized = false;
};

#define CARBON_NVRTC_INTEGER_LIMITS(T, Min, Max)                              \
  template <>                                                                 \
  struct numeric_limits<T> {                                                  \
    static constexpr bool is_specialized = true;                              \
    static constexpr bool is_signed = static_cast<T>(-1) < static_cast<T>(0); \
    static constexpr T                                                        \
    min() noexcept {                                                          \
      return Min;                                                             \
    }                                                                         \
    static constexpr T                                                        \
    lowest() noexcept {                                                       \
      return Min;                                                             \
    }                                                                         \
    static constexpr T                                                        \
    max() noexcept {                                                          \
      return Max;                                                             \
    }                                                                         \
  };

CARBON_NVRTC_INTEGER_LIMITS(signed char,
                            -128,
                            127)
CARBON_NVRTC_INTEGER_LIMITS(unsigned char,
                            0,
                            255)
CARBON_NVRTC_INTEGER_LIMITS(short,
                            -32768,
                            32767)
CARBON_NVRTC_INTEGER_LIMITS(unsigned short,
                            0,
                            65535)
CARBON_NVRTC_INTEGER_LIMITS(int,
                            -2147483647 - 1,
                            2147483647)
CARBON_NVRTC_INTEGER_LIMITS(unsigned int,
                            0U,
                            4294967295U)
CARBON_NVRTC_INTEGER_LIMITS(long,
                            -9223372036854775807L - 1,
                            9223372036854775807L)
CARBON_NVRTC_INTEGER_LIMITS(unsigned long,
                            0UL,
                            18446744073709551615UL)
CARBON_NVRTC_INTEGER_LIMITS(long long,
                            -9223372036854775807LL - 1,
                            9223372036854775807LL)
CARBON_NVRTC_INTEGER_LIMITS(unsigned long long,
                            0ULL,
                            18446744073709551615ULL)

#undef CARBON_NVRTC_INTEGER_LIMITS

}  // namespace std
