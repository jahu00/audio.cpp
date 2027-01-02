#pragma once

#include <cstdint>
#include <vector>

namespace engine::community_models::loudr::components {

// Raised-cosine edge fades on the first and last n = int(seconds *
// sample_rate) samples, port of loudkit's window._fade_edges. The shipped
// 480-sample ramp (0.02 s at 24 kHz) is bit-identical to loudkit's float32
// cosine (conformance fixture); other lengths recompute the same recipe.
void loudr_fade_edges(std::vector<float> & audio, double edge_fade_seconds, int64_t sample_rate);

}  // namespace engine::community_models::loudr::components