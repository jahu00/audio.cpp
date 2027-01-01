#pragma once

#include "engine/framework/assets/tensor_source.h"
#include "engine/framework/core/backend.h"
#include "engine/framework/core/execution_context.h"
#include "engine/community_models/loudr/t3_types.h"

#include <memory>

namespace engine::community_models::loudr {

std::shared_ptr<const T3InferenceWeights> load_t3_inference_weights(
    const engine::assets::TensorSource & source,
    const engine::core::ExecutionContext & execution_context,
    engine::assets::TensorStorageType graph_weight_storage_type = engine::assets::TensorStorageType::Native,
    bool load_reference_f32_graph_weights = true);

class T3InferenceComponent {
public:
    explicit T3InferenceComponent(
        std::shared_ptr<const T3InferenceWeights> weights,
        const engine::core::ExecutionContext & execution_context);

    T3GenerateOutputs generate_speech_tokens(const T3GenerateRequest & request) const;
    void release_runtime_graphs() const;
    void release_runtime_cache() const;

    // Test-only probes for the parity harness in tests/loudr/: they expose the
    // prefill logits and one decode step for a fixed input so the reference
    // engine's ONNX graphs can be compared stage by stage. Production paths
    // never call these.
    struct PrefillProbeOutputs {
        std::vector<float> logits;  // speech_vocab-wide logits of the last prefill row
        // The full [cond | text | bos] embedding row sequence fed to prefill
        // (seq_len * hidden_size), for parity comparison against the reference.
        std::vector<float> embeddings;
        // Per-layer K cache rows after prefill, flattened [step * kv_dim] per
        // layer (step-major, then kv head, then head dim), for per-layer
        // parity comparison against the reference's kv_k_* outputs.
        std::vector<std::vector<float>> layer_keys;
        // Per-layer hidden states after prefill (seq_len * hidden_size each).
        std::vector<std::vector<float>> layer_hiddens;
        // Opaque handle to the post-prefill T3BackendCacheState (the runtime's
        // cache type lives in the model-private t3_runtime.h); probe_step
        // static_pointer_casts it back.
        std::shared_ptr<void> cache;
    };
    PrefillProbeOutputs probe_prefill(const T3GenerateRequest & request, int64_t max_rows = -1) const;
    // Test-only: prefill an exact embedding row sequence (seq_len * hidden_size,
    // row-major) with default arange positions, for isolation probes.
    PrefillProbeOutputs probe_prefill_embeddings(const std::vector<float> & embeddings) const;
    struct StepProbeOutputs {
        std::vector<float> logits;
        // Opaque handle to the post-step T3BackendCacheState; feed it back
        // into the next probe_step call to continue the decode chain.
        std::shared_ptr<void> cache;
    };
    StepProbeOutputs probe_step(
        const std::shared_ptr<void> & cache,
        int32_t token,
        int64_t learned_position,
        int64_t rope_position) const;

private:
    struct ConditioningInput;
    struct PreparedInput;
    struct State;

    PreparedInput prepare_conditioning_inputs(const ConditioningInput & input) const;

    std::shared_ptr<const T3InferenceWeights> weights_;
    const engine::core::ExecutionContext * execution_context_ = nullptr;
    std::shared_ptr<State> state_;
};

}  // namespace engine::community_models::loudr
