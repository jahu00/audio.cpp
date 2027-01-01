#pragma once

#include "engine/framework/core/execution_context.h"
#include "engine/framework/codecs/s3gen_runtime.h"
#include "engine/community_models/loudr/assets.h"
#include "engine/community_models/loudr/t3_component.h"
#include "engine/community_models/loudr/text_tokenizer.h"
#include "engine/community_models/loudr/voices.h"

#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace engine::community_models::loudr {

struct LoudrGenerateConfig {
    float temperature = 0.8f;
    float min_p = 0.05f;
    float repetition_penalty = 1.2f;
    int64_t max_tokens = 255;
    uint32_t seed = 0;
    // Flow Euler steps; the checkpoint's n_cfm_timesteps (2 for loudR-1).
    int64_t flow_steps = 2;
    // LR-SAMPLER-v1 extras from the manifest: pause tokens exempt from the
    // min-p floor, and the EOS floor (stop unreachable below
    // max(min_tokens_floor, n_text_tokens * min_tokens_text_ratio)).
    std::vector<int32_t> silence_token_ids;
    int64_t min_tokens_floor = 10;
    float min_tokens_text_ratio = 1.2f;
};

// Orchestrates the loudR-1 pipeline for built-in voices:
// grapheme-BPE text frontend -> T3 Llama token generator (GQA, perceiver
// conditioning) -> shared S3Gen conditional-flow decoder -> HiFT/NSF vocoder.
// Voice cloning via enrollment is not implemented; the 64 shipped voice
// profiles are the only voices.
class LoudrTTSComponent {
public:
    LoudrTTSComponent(
        std::shared_ptr<const LoudrAssets> assets,
        const engine::core::ExecutionContext & execution_context);

    engine::codecs::s3gen::S3GenInferenceOutputs generate(
        const std::string & text,
        const std::string & language,
        const std::string & voice_id,
        const LoudrGenerateConfig & config) const;

    const std::vector<std::string> & voice_ids() const noexcept {
        return voice_ids_;
    }

    // Manifest-derived defaults (sampling law, flow steps, silence tokens):
    // the session layers request options on top of these, so every checkpoint
    // runs with its own published values (loudr-1-turbo differs: one flow
    // step instead of two).
    const LoudrGenerateConfig & manifest_defaults() const noexcept {
        return manifest_defaults_;
    }

private:
    const LoudrVoiceProfile & voice(const std::string & voice_id) const;

    std::shared_ptr<const LoudrAssets> assets_;
    std::shared_ptr<const LoudrTextFrontend> frontend_;
    std::shared_ptr<const T3InferenceWeights> t3_weights_;
    std::unique_ptr<T3InferenceComponent> t3_;
    std::unique_ptr<engine::codecs::s3gen::S3GenRuntime> s3gen_;
    LoudrGenerateConfig manifest_defaults_;
    // loudR's static decode window (manifest window config): the flow stage
    // always conditions on [static_prompt_tokens | static_length] tokens, the
    // query padded with pad_token_id. Zero means "no static window" (exact
    // lengths, full prompt).
    int64_t static_window_length_ = 0;
    int64_t static_prompt_tokens_ = 0;
    int32_t pad_token_id_ = 0;
    std::vector<std::string> voice_ids_;
    mutable std::unordered_map<std::string, LoudrVoiceProfile> voice_cache_;
    mutable std::mutex voice_cache_mutex_;
};

}  // namespace engine::community_models::loudr