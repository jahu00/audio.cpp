#include "loudr_sampler.h"

#include <cmath>
#include <limits>

namespace engine::community_models::loudr::components {
namespace {

// Philox-4x32-10 constants (loudkit rng.py).
constexpr uint64_t kPhiloxM0 = 0xD2511F53ULL;
constexpr uint64_t kPhiloxM1 = 0xCD9E8D57ULL;
constexpr uint32_t kPhiloxW0 = 0x9E3779B9U;  // golden ratio
constexpr uint32_t kPhiloxW1 = 0xBB67AE85U;  // sqrt(3) - 1
constexpr int kPhiloxRounds = 10;

struct PhiloxCounters {
    uint32_t c0 = 0;
    uint32_t c1 = 0;
    uint32_t c2 = 0;
    uint32_t c3 = 0;
};

PhiloxCounters philox4x32_10(PhiloxCounters counters, uint32_t key0, uint32_t key1) {
    uint64_t c0 = counters.c0;
    uint64_t c1 = counters.c1;
    uint64_t c2 = counters.c2;
    uint64_t c3 = counters.c3;
    uint64_t k0 = key0;
    uint64_t k1 = key1;
    for (int round = 0; round < kPhiloxRounds; ++round) {
        const uint64_t prod0 = c0 * kPhiloxM0;
        const uint64_t prod1 = c2 * kPhiloxM1;
        const uint64_t hi0 = prod0 >> 32;
        const uint64_t lo0 = prod0 & 0xFFFFFFFFULL;
        const uint64_t hi1 = prod1 >> 32;
        const uint64_t lo1 = prod1 & 0xFFFFFFFFULL;
        const uint64_t next_c0 = (hi1 ^ c1 ^ k0) & 0xFFFFFFFFULL;
        const uint64_t next_c1 = lo1;
        const uint64_t next_c2 = (hi0 ^ c3 ^ k1) & 0xFFFFFFFFULL;
        const uint64_t next_c3 = lo0;
        c0 = next_c0;
        c1 = next_c1;
        c2 = next_c2;
        c3 = next_c3;
        k0 = (k0 + kPhiloxW0) & 0xFFFFFFFFULL;
        k1 = (k1 + kPhiloxW1) & 0xFFFFFFFFULL;
    }
    return PhiloxCounters{
        static_cast<uint32_t>(c0),
        static_cast<uint32_t>(c1),
        static_cast<uint32_t>(c2),
        static_cast<uint32_t>(c3)};
}

}  // namespace

std::vector<double> loudr_uniforms_row(uint64_t seed, uint32_t stream, int64_t step, int64_t width) {
    const uint32_t key0 = static_cast<uint32_t>(seed & 0xFFFFFFFFULL);
    const uint32_t key1 = static_cast<uint32_t>((seed >> 32) & 0xFFFFFFFFULL);
    const uint32_t step_counter = static_cast<uint32_t>(static_cast<uint64_t>(step) & 0xFFFFFFFFULL);
    const int64_t quads = (width + 3) / 4;
    std::vector<double> uniforms(static_cast<size_t>(width), 0.0);
    for (int64_t quad = 0; quad < quads; ++quad) {
        const PhiloxCounters result = philox4x32_10(
            PhiloxCounters{static_cast<uint32_t>(quad), step_counter, stream, 0U}, key0, key1);
        const uint32_t bits[4] = {result.c0, result.c1, result.c2, result.c3};
        for (int lane = 0; lane < 4; ++lane) {
            const int64_t index = quad * 4 + lane;
            if (index >= width) {
                break;
            }
            uniforms[static_cast<size_t>(index)] =
                (static_cast<double>(bits[lane]) + 0.5) / 4294967296.0;
        }
    }
    return uniforms;
}

std::vector<double> loudr_gumbel_row(uint64_t seed, int64_t step, int64_t width) {
    const std::vector<double> uniforms = loudr_uniforms_row(seed, 0, step, width);
    std::vector<double> noise(uniforms.size(), 0.0);
    for (size_t i = 0; i < uniforms.size(); ++i) {
        noise[i] = -std::log(-std::log(uniforms[i]));
    }
    return noise;
}

std::vector<float> loudr_gaussian_field(uint64_t seed, uint32_t stream, int64_t rows, int64_t cols) {
    std::vector<float> field(static_cast<size_t>(rows * cols), 0.0f);
    for (int64_t row = 0; row < rows; ++row) {
        const std::vector<double> u1 = loudr_uniforms_row(seed, stream, row, cols);
        const std::vector<double> u2 = loudr_uniforms_row(seed, stream + 1, row, cols);
        for (int64_t col = 0; col < cols; ++col) {
            const double z = std::sqrt(-2.0 * std::log(u1[static_cast<size_t>(col)])) *
                             std::cos(2.0 * 3.14111111111179323846 * u2[static_cast<size_t>(col)]);
            field[static_cast<size_t>(row * cols + col)] = static_cast<float>(z);
        }
    }
    return field;
}

uint64_t loudr_derive_seed(uint64_t seed, uint64_t stream) {
    return seed * 0x9E3779B97F4A7C15ULL + stream * 0xBF58476D1CE4E5B9ULL;
}

int32_t loudr_sample(
    const std::vector<float> & logits,
    const std::vector<int32_t> & generated_ids,
    const LoudrSamplingParams & params,
    LoudrEosObservation * eos_out) {
    const int64_t vocab = static_cast<int64_t>(logits.size());
    // The step index and the EOS floor count tokens generated in this window;
    // a chunk prefix was seen but not generated (loudkit's _draw uses
    // len(out), which excludes the prefix).
    const int64_t generated_count =
        static_cast<int64_t>(generated_ids.size()) - params.step_offset;

    // Repetition penalty on every seen token, in double precision (the
    // reference casts the raw logits to float64 before any arithmetic).
    std::vector<char> seen(static_cast<size_t>(vocab), 0);
    for (int32_t token : generated_ids) {
        if (token < 0 || token >= static_cast<int32_t>(vocab) || seen[static_cast<size_t>(token)] != 0) {
            continue;
        }
        seen[static_cast<size_t>(token)] = 1;
    }

    std::vector<double> scaled(static_cast<size_t>(vocab), 0.0);
    double max_score = -std::numeric_limits<double>::infinity();
    for (int64_t i = 0; i < vocab; ++i) {
        double z = static_cast<double>(logits[static_cast<size_t>(i)]);
        if (seen[static_cast<size_t>(i)] != 0 && params.repetition_penalty != 1.0) {
            z = z > 0.0 ? z / params.repetition_penalty : z * params.repetition_penalty;
        }
        const double s = params.temperature != 0.0 ? z / params.temperature : z;
        scaled[static_cast<size_t>(i)] = s;
        if (s > max_score) {
            max_score = s;
        }
    }

    // Below the EOS floor the stop token is out of reach.
    if (generated_count < params.eos_floor &&
        params.stop_token >= 0 && params.stop_token < vocab) {
        scaled[static_cast<size_t>(params.stop_token)] = -std::numeric_limits<double>::infinity();
    }

    // min-p in logit space: keep s >= max(s) + log(min_p). Silence tokens stay
    // available even when min-p would drop them.
    std::vector<char> keep(static_cast<size_t>(vocab), 0);
    const bool use_min_p = params.min_p > 0.0;
    const double min_p_cutoff = use_min_p ? max_score + std::log(params.min_p) : 0.0;
    for (int64_t i = 0; i < vocab; ++i) {
        keep[static_cast<size_t>(i)] = !use_min_p || scaled[static_cast<size_t>(i)] >= min_p_cutoff;
    }
    for (int32_t token : params.silence_token_ids) {
        if (token >= 0 && token < static_cast<int32_t>(vocab)) {
            keep[static_cast<size_t>(token)] = 1;
        }
    }

    // The stop-token observation (loudkit sampler._observe_eos): never changes
    // the draw. Above the floor, the stop token's share of the kept weights --
    // exp(s - max) summed over the kept entries in ascending index order (the
    // reference accumulates left to right, not pairwise), numerator ungated by
    // keep. A masked (-inf) stop reports zero and is not recorded.
    if (eos_out != nullptr) {
        eos_out->observed = false;
        if (generated_count > params.eos_floor && params.stop_token >= 0 &&
            params.stop_token < static_cast<int32_t>(vocab)) {
            double total = 0.0;
            for (int64_t i = 0; i < vocab; ++i) {
                if (keep[static_cast<size_t>(i)]) {
                    total += std::exp(scaled[static_cast<size_t>(i)] - max_score);
                }
            }
            if (total > 0.0) {
                const double stop_weight =
                    std::exp(scaled[static_cast<size_t>(params.stop_token)] - max_score);
                eos_out->observed = true;
                eos_out->step = generated_count;
                eos_out->prob = stop_weight / total;
            }
        }
    }

    // Gumbel-max draw; argmax breaks ties toward the lowest index.
    const std::vector<double> noise = loudr_gumbel_row(params.seed, generated_count, vocab);
    int32_t best = 0;
    double best_score = -std::numeric_limits<double>::infinity();
    for (int64_t i = 0; i < vocab; ++i) {
        const double g = keep[static_cast<size_t>(i)]
                             ? scaled[static_cast<size_t>(i)] + noise[static_cast<size_t>(i)]
                             : -std::numeric_limits<double>::infinity();
        if (g > best_score) {
            best_score = g;
            best = static_cast<int32_t>(i);
        }
    }
    return best;
}

}  // namespace engine::community_models::loudr::components