#pragma once

// Conversions between the Dense transport PODs and the native Carbon types they mirror. The
// device ops in warp_carbon.h convert, call the native carbon::detail::dense API and convert
// back; memcpy (not reinterpret_cast) keeps this free of aliasing UB and compiles to moves.

#include "carbonpy/warp_partition_types.h"
#include "carbonpy/warp_values.h"

#include <carbon/detail/dense/partition.h>

namespace carbon_warp {

namespace native {

using DenseSpan = ::carbon::detail::dense::Span;
using DenseIdx = ::carbon::detail::dense::Idx;
template <typename T>
using DensePartition = ::carbon::detail::dense::Partition<T, 1>;

template <typename To,
          typename From>
CARBON_WARP_HD auto
bit_cast(const From& from) -> To {
  static_assert(sizeof(To) == sizeof(From), "mirror POD and native type differ in size");
  To to;
  memcpy(&to, &from, sizeof(To));
  return to;
}

}  // namespace native

CARBON_WARP_HD auto
as_native(const CarbonDenseSpan& span) -> native::DenseSpan {
  return native::bit_cast<native::DenseSpan>(span);
}

CARBON_WARP_HD auto
as_native(const CarbonDenseIdx& idx) -> native::DenseIdx {
  return native::bit_cast<native::DenseIdx>(idx);
}

CARBON_WARP_HD auto
from_native(const native::DenseIdx& idx) -> CarbonDenseIdx {
  return native::bit_cast<CarbonDenseIdx>(idx);
}

CARBON_WARP_HD auto
data_view_of(uint8_t data_view) -> ::carbon::DataView {
  return static_cast<::carbon::DataView>(data_view);
}

template <typename T>
CARBON_WARP_HD auto
as_native(const CarbonDensePartitionData& data) -> native::DensePartition<T> {
  return native::bit_cast<native::DensePartition<T>>(data);
}

#define CARBON_WARP_NEIGHBOUR_VALUE_CAST(TypeName, ValueType)                    \
  CARBON_WARP_HD auto from_native(const ::carbon::NeighbourValue<ValueType>& nv) \
      -> CarbonNeighbourValue##TypeName {                                        \
    return native::bit_cast<CarbonNeighbourValue##TypeName>(nv);                 \
  }

CARBON_WARP_NEIGHBOUR_VALUE_CAST(F32,
                                 float)
CARBON_WARP_NEIGHBOUR_VALUE_CAST(F64,
                                 double)
CARBON_WARP_NEIGHBOUR_VALUE_CAST(I32,
                                 int32_t)
CARBON_WARP_NEIGHBOUR_VALUE_CAST(I64,
                                 int64_t)
CARBON_WARP_NEIGHBOUR_VALUE_CAST(U8,
                                 uint8_t)

#undef CARBON_WARP_NEIGHBOUR_VALUE_CAST

}  // namespace carbon_warp
