#pragma once

#include <carbonpy/carbonpy.h>
#include <carbonpy/warp_dense.h>
#include <carbonpy/warp_partition_types.h>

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
CARBONPY_CHECK_POD(CarbonDenseIdx);
CARBONPY_CHECK_POD(CarbonDenseLaneEntry);
CARBONPY_CHECK_POD(CarbonBlockSpan);
CARBONPY_CHECK_POD(CarbonSubDenseSpan);
CARBONPY_CHECK_POD_FAMILY(CarbonDensePartition);
CARBONPY_CHECK_POD_FAMILY(CarbonBlockPartition);
CARBONPY_CHECK_POD_FAMILY(CarbonMgridPartition);
CARBONPY_CHECK_POD_FAMILY(CarbonSubPartition);

#undef CARBONPY_CHECK_POD_FAMILY
#undef CARBONPY_CHECK_POD

}  // namespace carbonpy::detail
