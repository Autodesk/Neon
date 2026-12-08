#pragma once

// Value types shared by every grid family: a 3D index and the per-dtype neighbour value.

#include "carbonpy/warp_common.h"

namespace carbon_warp {

struct CarbonIndex3 {
  int64_t x;
  int64_t y;
  int64_t z;
  CARBON_WARP_POD_CTOR(CarbonIndex3)
};

CARBON_WARP_HD auto
carbon_index3_get_x(const CarbonIndex3& idx) -> int64_t {
  return idx.x;
}

CARBON_WARP_HD auto
carbon_index3_get_y(const CarbonIndex3& idx) -> int64_t {
  return idx.y;
}

CARBON_WARP_HD auto
carbon_index3_get_z(const CarbonIndex3& idx) -> int64_t {
  return idx.z;
}

// Mirror of carbon::NeighbourValue<ValueType>.
#define CARBON_DEFINE_NEIGHBOUR_VALUE(TypeName, ValueType)                                        \
  struct CarbonNeighbourValue##TypeName {                                                         \
    ValueType value;                                                                              \
    bool valid;                                                                                   \
    CARBON_WARP_POD_CTOR(CarbonNeighbourValue##TypeName)                                          \
  };                                                                                              \
  CARBON_WARP_HD auto carbon_neighbour_value_or_##TypeName(                                       \
      const CarbonNeighbourValue##TypeName& nv, ValueType alternative) -> ValueType {             \
    return nv.valid ? nv.value : alternative;                                                     \
  }                                                                                               \
  CARBON_WARP_HD auto carbon_neighbour_value_##TypeName(const CarbonNeighbourValue##TypeName& nv) \
      -> ValueType {                                                                              \
    return nv.value;                                                                              \
  }                                                                                               \
  CARBON_WARP_HD auto carbon_neighbour_valid_##TypeName(const CarbonNeighbourValue##TypeName& nv) \
      -> bool {                                                                                   \
    return nv.valid;                                                                              \
  }

CARBON_DEFINE_NEIGHBOUR_VALUE(F32,
                              float)
CARBON_DEFINE_NEIGHBOUR_VALUE(F64,
                              double)
CARBON_DEFINE_NEIGHBOUR_VALUE(I32,
                              int32_t)
CARBON_DEFINE_NEIGHBOUR_VALUE(I64,
                              int64_t)
CARBON_DEFINE_NEIGHBOUR_VALUE(U8,
                              uint8_t)

#undef CARBON_DEFINE_NEIGHBOUR_VALUE

}  // namespace carbon_warp
