#pragma once

#include <carbon/access_token.h>
#include <carbon/region_mask.h>

#include <vector>

namespace carbonpy::detail {

/** Region mask of a SubGrid handle made by @c carbonpy_dense_sub_grid_new . */
auto
sub_grid_mask(void* sub_grid_handle) -> carbon::RegionMask;

/** Appends the access token of a SubGrid field handle; Map accesses only. */
auto
append_sub_grid_token(std::vector<carbon::AccessToken>& tokens,
                      void* field_handle,
                      carbon::AccessMode mode,
                      carbon::AccessPattern pattern) -> int;

}  // namespace carbonpy::detail
