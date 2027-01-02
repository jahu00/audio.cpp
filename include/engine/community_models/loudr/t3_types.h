#pragma once

#include "engine/framework/assets/tensor_source.h"
#include "engine/framework/core/backend_weight_store.h"
#include "engine/framework/core/execution_context.h"
#include "engine/framework/core/module.h"
#include <cstdint>
#include <memory>
#include <vector>

namespace engine::community_models::loudr {

struct T3GraphWeight {
    std::vector<float> values;
    engine::core::TensorValue tensor;
};

struct T3InferenceWeights {
    int64_t hidden_size = 1024;
    int64_t speaker_embed_size = 256;
    int64_t num_heads = 16;
    // Grouped-query attention: number of K/V heads. loudR-1's T3 runs 16 Q heads
    // over 4 KV heads; MHA callers leave this equal to num_heads.
    int64_t num_kv_heads = 16;
    int64_t perceiver_num_heads = 4;
    int64_t perceiver_query_tokens = 32;
    int64_t mlp_intermediate_size = 4096;
    int64_t text_vocab = 0;
    int64_t speech_vocab = 0;
    int64_t text_position_vocab = 0;
    int64_t speech_position_vocab = 0;

    struct TransformerLayer {
        std::vector<float> input_layernorm_weight;
        engine::core::TensorValue input_layernorm_tensor;
        T3GraphWeight q_proj_weight;
        T3GraphWeight k_proj_weight;
        T3GraphWeight v_proj_weight;
        T3GraphWeight o_proj_weight;
        std::vector<float> post_attention_layernorm_weight;
        engine::core::TensorValue post_attention_layernorm_tensor;
        T3GraphWeight gate_proj_weight;
        T3GraphWeight up_proj_weight;
        T3GraphWeight down_proj_weight;
    };

    engine::assets::TensorData spkr_enc_weight;
    engine::assets::TensorData spkr_enc_bias;
    engine::assets::TensorData emotion_adv_weight;
    engine::assets::TensorData perceiver_pre_attention_query;
    engine::assets::TensorData perceiver_norm_weight;
    engine::assets::TensorData perceiver_norm_bias;
    engine::assets::TensorData perceiver_to_q_weight;
    engine::assets::TensorData perceiver_to_q_bias;
    engine::assets::TensorData perceiver_to_k_weight;
    engine::assets::TensorData perceiver_to_k_bias;
    engine::assets::TensorData perceiver_to_v_weight;
    engine::assets::TensorData perceiver_to_v_bias;
    engine::assets::TensorData perceiver_proj_out_weight;
    engine::assets::TensorData perceiver_proj_out_bias;
    engine::assets::TensorData text_embedding_weight;
    engine::assets::TensorData speech_embedding_weight;
    engine::assets::TensorData text_position_weight;
    engine::assets::TensorData speech_position_weight;
    std::vector<float> tfmr_norm_weight;
    engine::core::TensorValue tfmr_norm_tensor;
    engine::core::TensorValue rope_factors_tensor;
    T3GraphWeight text_head_weight;
    T3GraphWeight speech_head_weight;
    // fusion_mtp2 (loudr-1-turbo): the pair's second head and the fuse MLP
    // that builds the pair's shared slot. loudkit computes both host-side in
    // fp32 (its ONNX reference upcasts the fp16 checkpoint), so these are
    // plain f32 vectors rather than graph tensors. Present only when the
    // checkpoint carries them (manifest decode.mode "fusion_mtp2"); tts.cpp
    // cross-checks the mode against these weights in both directions.
    bool fusion = false;
    std::vector<float> head2_weight;  // [speech_vocab, 2 * hidden_size]
    std::vector<float> fuse0_weight;  // [hidden_size, 2 * hidden_size]
    std::vector<float> fuse0_bias;    // [hidden_size]
    std::vector<float> fuse2_weight;  // [hidden_size, hidden_size]
    std::vector<float> fuse2_bias;    // [hidden_size]
    std::vector<TransformerLayer> layers;
    const engine::core::ExecutionContext * execution_context = nullptr;
    std::shared_ptr<engine::core::BackendWeightStore> store;
};

struct T3GenerateRequest {
    std::vector<float> speaker_embedding;
    std::vector<int32_t> cond_prompt_speech_tokens;
    std::vector<float> emotion_adv;
    std::vector<int32_t> text_tokens;
    std::vector<int32_t> initial_speech_tokens;
    int64_t max_new_tokens = 256;
    bool stop_on_eos = true;
    bool do_sample = true;
    // Sampling-law scalars are double: loudkit computes the law in numpy
    // float64 and the postprocess detectors compare its outputs against
    // thresholds pinned to 1e-9 relative -- a float round-trip of
    // temperature/min_p/repetition_penalty shifts the stop probability into
    // exactly that range (see components/loudr_sampler.h).
    double temperature = 0.8;
    float top_p = 0.95f;
    double min_p = 0.05;
    double repetition_penalty = 1.2;
    float guidance_scale = 0.5f;
    // 64-bit: chunk seeds come from loudkit's _derive hash; the Philox noise
    // keys use both halves.
    uint64_t seed = 0;
    // LR-SAMPLER-v1 details (loudkit manifest): silence tokens are exempt
    // from the min-p floor, and the stop token stays unreachable until
    // eos_floor tokens have been generated.
    std::vector<int32_t> silence_token_ids;
    int64_t eos_floor = 0;
};

struct T3GenerateOutputs {
    std::vector<int32_t> predicted_tokens;
    int64_t token_count = 0;
    bool hit_eos = false;
    // The sampler's running stop-token peak (loudkit sampler.eos_peak): the
    // step of the highest post-filter stop probability seen above the EOS
    // floor, and that probability. The postprocess detectors anchor two of
    // their rules on it; (-1, 0.0) when nothing was observed.
    int64_t eos_peak_at = -1;
    double eos_peak_prob = 0.0;
    double prefix_cache_build_ms = 0.0;
    double decoder_cache_clone_ms = 0.0;
    double prefill_runner_ms = 0.0;
    double decode_runner_ms = 0.0;
    double logits_ms = 0.0;
    double sampling_ms = 0.0;
    double next_embed_ms = 0.0;
};

}  // namespace engine::community_models::loudr
