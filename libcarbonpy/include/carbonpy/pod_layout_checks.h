#pragma once

#include <carbonpy/carbonpy.h>
#include <carbonpy/warp_native.h>
#include <carbonpy/warp_partition_types.h>

#include <carbon/detail/dense/partition.h>
#include <carbon/neighbour_value.h>

#include <cstddef>
#include <type_traits>

namespace carbonpy::detail {

// offsetof (exported to Python's layout test) needs standard layout; Warp's byte
// constructor and the type-erased C ABI need trivially copyable PODs.
template <typename T>
inline constexpr bool kIsTransportPod =
    std::is_standard_layout_v<T> && std::is_trivially_copyable_v<T>;

#define CARBONPY_CHECK_POD(T) static_assert(kIsTransportPod<carbon_warp::T>, #T " is not a POD")

#define CARBONPY_CHECK_POD_FAMILY(Family) \
  CARBONPY_CHECK_POD(Family##F32);        \
  CARBONPY_CHECK_POD(Family##F64);        \
  CARBONPY_CHECK_POD(Family##I32);        \
  CARBONPY_CHECK_POD(Family##I64);        \
  CARBONPY_CHECK_POD(Family##U8)

CARBONPY_CHECK_POD(CarbonDenseSpan);
CARBONPY_CHECK_POD(CarbonDenseLaunchSpan);
CARBONPY_CHECK_POD(CarbonDenseIdx);
CARBONPY_CHECK_POD(CarbonDensePartitionData);
CARBONPY_CHECK_POD(CarbonBlockSpan);
CARBONPY_CHECK_POD(CarbonSubDenseSpan);
CARBONPY_CHECK_POD_FAMILY(CarbonDensePartition);
CARBONPY_CHECK_POD_FAMILY(CarbonBlockPartition);
CARBONPY_CHECK_POD_FAMILY(CarbonMgridPartition);
CARBONPY_CHECK_POD_FAMILY(CarbonSubPartition);

#undef CARBONPY_CHECK_POD_FAMILY
#undef CARBONPY_CHECK_POD

// Byte mirrors of the native Dense types. The native members are private, so offsets are
// checked at run time by the carbonpy_probe_dense_* round trips (tests/test_pod_layout.py).
#define CARBONPY_CHECK_MIRROR(Pod, ...)                                                          \
  static_assert(sizeof(carbon_warp::Pod) == sizeof(__VA_ARGS__), #Pod " size != " #__VA_ARGS__); \
  static_assert(alignof(carbon_warp::Pod) == alignof(__VA_ARGS__),                               \
                #Pod " align != " #__VA_ARGS__);                                                 \
  static_assert(std::is_trivially_copyable_v<__VA_ARGS__>,                                       \
                #__VA_ARGS__ " is not trivially copyable")

CARBONPY_CHECK_MIRROR(CarbonDenseSpan,
                      carbon::detail::dense::Span);
CARBONPY_CHECK_MIRROR(CarbonDenseIdx,
                      carbon::detail::dense::Idx);
CARBONPY_CHECK_MIRROR(CarbonDensePartitionData,
                      carbon::detail::dense::Partition<float,
                                                       1>);
CARBONPY_CHECK_MIRROR(CarbonDensePartitionData,
                      carbon::detail::dense::Partition<double,
                                                       19>);
CARBONPY_CHECK_MIRROR(CarbonNeighbourValueF32,
                      carbon::NeighbourValue<float>);
CARBONPY_CHECK_MIRROR(CarbonNeighbourValueF64,
                      carbon::NeighbourValue<double>);
CARBONPY_CHECK_MIRROR(CarbonNeighbourValueI32,
                      carbon::NeighbourValue<int32_t>);
CARBONPY_CHECK_MIRROR(CarbonNeighbourValueI64,
                      carbon::NeighbourValue<int64_t>);
CARBONPY_CHECK_MIRROR(CarbonNeighbourValueU8,
                      carbon::NeighbourValue<uint8_t>);

#undef CARBONPY_CHECK_MIRROR

static_assert(offsetof(carbon_warp::CarbonNeighbourValueF64,
                       valid) == offsetof(carbon::NeighbourValue<double>,
                                          valid));
static_assert(offsetof(carbon_warp::CarbonNeighbourValueU8,
                       valid) == offsetof(carbon::NeighbourValue<uint8_t>,
                                          valid));

}  // namespace carbonpy::detail
