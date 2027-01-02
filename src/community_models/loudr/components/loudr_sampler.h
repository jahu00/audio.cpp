// LR-SAMPLER-v1: the loudR sampling law, ported bit-for-bit from
// loudkit/python/loudkit/{rng.py,sampler.py}. The reference package documents
// the law as "specified tightly enough to reimplement"; every backend
// (torch, ONNX, CoreML, this port) must agree token for token.
//
// Per decode step:
//   1. repetition penalty on seen tokens: z > 0 ? z / p : z * p
//   2. temperature: s = z / temperature
//   3. below the EOS floor, the stop token is unreachable (s = -inf)
//   4. min-p in logit space: keep s >= max(s) + log(min_p); silence tokens
//      are exempt from the floor
//   5. Gumbel-max: g = s + noise(step), masked entries -inf, argmax with
//      ties broken toward the lowest index
//
// The noise is Philox-4x32-10 (loudkit rng.py): counter (quad, step, stream,
// 0), key (seed & 0xFFFFFFFF, seed >> 32), u = (bits + 0.5) / 2^32, and
// gumbel = -log(-log(u)). All sampling arithmetic runs in double precision
// to match the numpy reference.
#pragma once

#include <cstdint>
#include <vector>

namespace engine::community_models::loudr::components {

// One Philox row of Gumbel noise for `step`, `width` values wide.
std::vector<double> loudr_gumbel_row(uint64_t seed, int64_t step, int64_t width);

// Raw Philox uniforms in (0, 1) for one counter row (loudkit rng.py
// uniforms()): counter lanes (quad, step, stream, 0), key lanes
// (seed & 0xFFFFFFFF, seed >> 32).
std::vector<double> loudr_uniforms_row(uint64_t seed, uint32_t stream, int64_t step, int64_t width);

// Standard-normal field (loudkit noise.py gaussian_field): Box-Muller from
// two Philox sub-streams (stream, stream + 1); callers must space stream ids
// by two. Row-major (rows, cols), u1/u2 addressed by (row, col).
std::vector<float> loudr_gaussian_field(uint64_t seed, uint32_t stream, int64_t rows, int64_t cols);

// loudkit window._derive: per-stage seed from one user seed.
uint64_t loudr_derive_seed(uint64_t seed, uint64_t stream);

struct LoudrSamplingParams {
    // Double, not float: the reference (numpy float64) divides and compares
    // in double, and float rounding of 0.8/0.05/1.2 shifts the stop-token
    // probability in the 1e-8 range -- invisible to the Gumbel-max draw but
    // enough to move the postprocess detectors' threshold comparisons (the
    // conformance fixture pins eos_peak to 1e-9 relative).
    double repetition_penalty = 1.2;
    double temperature = 0.8;
    double min_p = 0.05;
    // Tokens exempt from the min-p floor (manifest sampling.silence_token_ids).
    std::vector<int32_t> silence_token_ids;
    int32_t stop_token = 6562;
    // Tokens generated so far (== the sampler's step index); below
    // `eos_floor` the stop token is masked out.
    int64_t eos_floor = 0;
    // Tokens seen but not generated in this window (the chunk-prefix carry):
    // the step index and the EOS floor count only generated tokens (loudkit's
    // _draw uses len(out), which excludes the prefix); the repetition penalty
    // still sees all of them.
    int64_t step_offset = 0;
    uint64_t seed = 0;
};

// One step's stop-token observation (loudkit sampler._observe_eos): the stop
// token's post-filter probability share at this step. Only produced above the
// EOS floor with a live total; the caller keeps the running max (the
// detectors' eos_peak) and never lets it perturb the draw.
struct LoudrEosObservation {
    int64_t step = 0;
    double prob = 0.0;
    bool observed = false;
};

// Draws one token. `logits` are raw (unpenalized, untempered); `generated_ids`
// are the tokens seen so far in this window (repetition-penalty targets).
// `eos_out`, when given, receives this step's stop-token observation.
int32_t loudr_sample(
    const std::vector<float> & logits,
    const std::vector<int32_t> & generated_ids,
    const LoudrSamplingParams & params,
    LoudrEosObservation * eos_out = nullptr);

}  // namespace engine::community_models::loudr::components