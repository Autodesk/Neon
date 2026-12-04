#pragma once

// Dense device helpers behind the carbon_warp::ops Dense overloads: each one converts the
// transport PODs to their native carbon::detail::dense counterparts and calls the native API.

#include "carbonpy/warp_native.h"

namespace carbon_warp {

CARBON_WARP_HD auto
carbon_dense_set(const CarbonDenseSpan& span,
                 uint8_t data_view,
                 int32_t ix,
                 int32_t iy,
                 int32_t iz) -> CarbonDenseIdx {
  return from_native(as_native(span).set(data_view_of(data_view), ix, iy, iz));
}

CARBON_WARP_HD auto
carbon_dense_set_and_validate(const CarbonDenseLaunchSpan& launch,
                              int32_t ix,
                              int32_t iy,
                              int32_t iz,
                              bool& active) -> CarbonDenseIdx {
  const auto r =
      as_native(launch.span).set_and_validate(data_view_of(launch.data_view), ix, iy, iz);
  active = r.valid;
  return from_native(r.idx);
}

CARBON_WARP_HD auto
carbon_dense_global_idx(const CarbonDenseSpan& span,
                        const CarbonDenseIdx& idx) -> CarbonIndex3 {
  const auto g = as_native(span).global_location(as_native(idx));
  CarbonIndex3 out{};
  out.x = g.x;
  out.y = g.y;
  out.z = g.z;
  return out;
}

template <typename T>
CARBON_WARP_HD auto
carbon_dense_read(const CarbonDensePartitionData& data,
                  const CarbonDenseSpan& span,
                  const CarbonDenseIdx& idx,
                  int component_id) -> T {
  return as_native<T>(data).read(as_native(span), as_native(idx), component_id);
}

template <typename T>
CARBON_WARP_HD void
carbon_dense_write(const CarbonDensePartitionData& data,
                   const CarbonDenseSpan& span,
                   const CarbonDenseIdx& idx,
                   int component_id,
                   T value) {
  as_native<T>(data).write(as_native(span), as_native(idx), component_id, value);
}

template <typename T>
CARBON_WARP_HD auto
carbon_dense_neighbour(const CarbonDensePartitionData& data,
                       const CarbonDenseSpan& span,
                       const CarbonDenseIdx& idx,
                       int ox,
                       int oy,
                       int oz,
                       int component_id) -> ::carbon::NeighbourValue<T> {
  const ::carbon::int8_3d offset(static_cast<int8_t>(ox), static_cast<int8_t>(oy),
                                 static_cast<int8_t>(oz));
  return as_native<T>(data).neighbour(as_native(span), as_native(idx), offset, component_id);
}

}  // namespace carbon_warp
