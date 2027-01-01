#pragma once

#include <cstdint>

namespace engine::community_models::loudr::components {

// loudR seed policy (inherited from the Chatterbox T3 runtime this was derived
// from): a zero seed means "pick a random one"; any other value is used as-is.
uint64_t choose_seed(uint64_t seed);

}  // namespace engine::community_models::loudr::components