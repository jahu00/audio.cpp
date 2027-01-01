#pragma once

#include "engine/framework/assets/tensor_source.h"

#include <cstdint>
#include <string>
#include <vector>

namespace engine::community_models::loudr {

// One built-in loudR voice profile, as shipped in the checkpoint's `voices`
// namespace (loudkit voice.safetensors: cond_prompt_tokens, flow_embedding,
// prompt_mel, prompt_tokens, speaker_embedding).
struct LoudrVoiceProfile {
    std::string name;
    // T3 conditioning: projected into cond_enc.spkr_enc; the perceiver resamples
    // cond_prompt_tokens (speech ids below the start marker) into 32 slots.
    std::vector<float> speaker_embedding;      // [256]
    std::vector<int32_t> cond_prompt_tokens;   // [150]
    // S3Gen conditioning: prompt speech tokens and their mel, plus the flow
    // speaker embedding (L2-normalized inside the S3Gen runtime).
    std::vector<int32_t> prompt_tokens;        // [250]
    std::vector<float> prompt_mel;             // [frames * mel_dim], row-major frames
    int64_t prompt_mel_frames = 0;
    int64_t prompt_mel_dims = 80;
    std::vector<float> flow_embedding;         // [192]
};

// Voice names present in the voices tensor source, sorted.
std::vector<std::string> list_loudr_voices(const engine::assets::TensorSource & voices_source);

// Loads one voice profile. `prompt_mel` ships as [mel_dim, frames]; the S3Gen
// conditioning expects [frames, mel_dim], so it is transposed here.
LoudrVoiceProfile load_loudr_voice(
    const engine::assets::TensorSource & voices_source,
    const std::string & voice_name);

}  // namespace engine::community_models::loudr