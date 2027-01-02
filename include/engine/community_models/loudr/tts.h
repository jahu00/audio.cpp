#pragma once

#include "engine/framework/core/execution_context.h"
#include "engine/framework/codecs/s3gen_runtime.h"
#include "engine/community_models/loudr/assets.h"
#include "engine/community_models/loudr/t3_component.h"
#include "engine/community_models/loudr/text_tokenizer.h"
#include "engine/community_models/loudr/voices.h"

#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace engine::community_models::loudr {

namespace components {
struct LoudrFunnelData;
struct LoudrPostprocessConfig;
}  // namespace components

struct LoudrGenerateConfig {
    // Double: the sampling law runs in the reference's float64 (see
    // components/loudr_sampler.h); a float round-trip of these constants
    // moves the sampler's stop probability into the range the postprocess
    // detectors' thresholds resolve.
    double temperature = 0.8;
    double min_p = 0.05;
    double repetition_penalty = 1.2;
    int64_t max_tokens = 255;
    // 64-bit: long-form chunking derives per-chunk seeds with loudkit's
    // _derive hash, and the Philox noise keys use both halves.
    uint64_t seed = 0;
    // Flow Euler steps; the checkpoint's n_cfm_timesteps (2 for loudR-1).
    int64_t flow_steps = 2;
    // LR-SAMPLER-v1 extras from the manifest: pause tokens exempt from the
    // min-p floor, and the EOS floor (stop unreachable below
    // max(min_tokens_floor, n_text_tokens * min_tokens_text_ratio)).
    std::vector<int32_t> silence_token_ids;
    int64_t min_tokens_floor = 10;
    double min_tokens_text_ratio = 1.2;
};

// Orchestrates the loudR-1 pipeline for built-in voices:
// grapheme-BPE text frontend -> T3 Llama token generator (GQA, perceiver
// conditioning) -> shared S3Gen conditional-flow decoder -> HiFT/NSF vocoder.
// Voice cloning via enrollment is not implemented; the 64 shipped voice
// profiles are the only voices.
class LoudrTTSComponent {
public:
    // `s3gen_storage_type` selects the S3Gen weight storage (the session maps
    // the `loudr.weight_type` option onto it; the default F32 keeps the flow on
    // the reference's fp32 datapath on every backend -- see tts.cpp). T3 always
    // loads F32 for reference parity regardless.
    LoudrTTSComponent(
        std::shared_ptr<const LoudrAssets> assets,
        const engine::core::ExecutionContext & execution_context,
        engine::assets::TensorStorageType s3gen_storage_type =
            engine::assets::TensorStorageType::F32);
    // Out-of-line: the funnel tables are an incomplete type in this header.
    ~LoudrTTSComponent();

    // Renders the whole request. `window_sink`, when given, is called once
    // per rendered window with its edge-faded samples as the render completes
    // (loudkit's stream granularity); the returned waveform is the same bytes
    // the sink's events concatenate to.
    engine::codecs::s3gen::S3GenInferenceOutputs generate(
        const std::string & text,
        const std::string & language,
        const std::string & voice_id,
        const LoudrGenerateConfig & config,
        const std::function<void(const std::vector<float> &)> & window_sink = {}) const;

    // Same render for an already-resolved profile (reference-audio enrollment
    // produces profiles with the same fields the built-in voices ship).
    engine::codecs::s3gen::S3GenInferenceOutputs generate(
        const std::string & text,
        const std::string & language,
        const LoudrVoiceProfile & profile,
        const LoudrGenerateConfig & config,
        const std::function<void(const std::vector<float> &)> & window_sink = {}) const;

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

    // One rendered window: stripped speech tokens plus the edge-faded audio.
    struct WindowAudio {
        std::vector<int32_t> speech;
        std::vector<float> waveform;
        bool hit_window_cap = false;
    };

    // One window end to end: tokens (with the postprocess inspect/retry/trim
    // ladder) -> strip -> static-window flow -> vocoder -> edge fade.
    // `chunk_seed` is the window's loudkit seed (the chunk seed itself; flow/
    // vocoder derive from it inside, and retry attempts re-roll only the
    // token generation under derived seeds). `is_terminal` marks the passage's
    // last chunk -- several detectors only fire on terminal chunks.
    WindowAudio render_window(
        const std::string & text,
        const std::string & language,
        const LoudrVoiceProfile & profile,
        const LoudrGenerateConfig & config,
        uint64_t chunk_seed,
        const std::vector<int32_t> & prefix,
        bool is_terminal) const;

    // loudkit windows_for_chunk: one window, or two when the chunk filled its
    // window and cap_resplit is "word" (both halves derive from the chunk
    // index, so a re-split cannot move any later chunk's seed).
    std::vector<WindowAudio> windows_for_chunk(
        const std::vector<uint32_t> & chunk,
        const std::string & language,
        const LoudrVoiceProfile & profile,
        const LoudrGenerateConfig & config,
        int64_t index,
        uint64_t seed,
        const std::vector<int32_t> & prefix,
        bool is_terminal) const;

    std::shared_ptr<const LoudrAssets> assets_;
    std::shared_ptr<const LoudrTextFrontend> frontend_;
    // loudkit's speech-text funnel tables (numbers/dates/letters grammars, the
    // numeral fold and the Polish respelling lexicons), loaded once from the
    // GGUF sidecars. loudr_speech_text() normalizes the request text before the
    // chunker sees it. The Polish respelling pair is optional; the number and
    // numeral tables are required.
    std::unique_ptr<components::LoudrFunnelData> funnel_;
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
    // Long-form chunking (manifest chunking section): text is split at prose
    // boundaries, each chunk renders under its own derived seed with a short
    // speech-token carry, and the edge-faded renders concatenate.
    bool chunking_enabled_ = true;
    int64_t chunk_max_tokens_ = 255;
    int64_t chunk_prefix_tokens_ = 6;
    std::vector<std::string> chunk_split_on_ = {". ", "! ", "? ", "; ", ", "};
    double edge_fade_seconds_ = 0.0;
    int64_t sample_rate_ = 24000;
    // The postprocess detectors' preset (manifest postprocess block over the
    // shipped defaults): the length ceiling, the inspect()/retry/trim ladder
    // and every threshold they compare against. Loaded once at init.
    std::unique_ptr<components::LoudrPostprocessConfig> postprocess_;
    int64_t window_max_speech_tokens_ = 255;
    std::vector<std::string> voice_ids_;
    mutable std::unordered_map<std::string, LoudrVoiceProfile> voice_cache_;
    mutable std::mutex voice_cache_mutex_;
};

}  // namespace engine::community_models::loudr