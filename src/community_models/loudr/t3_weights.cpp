#include "engine/community_models/loudr/t3_component.h"

#include "engine/framework/assets/tensor_source.h"

#include <cmath>
#include <cstdint>
#include <stdexcept>

#ifndef M_PI
#define M_PI 3.14159265358979323846264338327950288
#endif

namespace engine::community_models::loudr {

namespace {

constexpr size_t kDefaultWeightStoreBytes = 8ull * 1024ull * 1024ull;

T3GraphWeight load_t3_graph_weight(
    engine::core::BackendWeightStore & store,
    const engine::assets::TensorSource & source,
    const std::string & name,
    engine::assets::TensorStorageType storage_type,
    const std::vector<int64_t> & shape,
    bool load_reference_f32_values) {
    T3GraphWeight weight;
    if (load_reference_f32_values) {
        weight.values = source.require_f32(name, shape);
    }
    weight.tensor = store.load_tensor(source, name, storage_type, shape);
    return weight;
}

engine::assets::TensorStorageType tensor_data_storage_for_shape(
    engine::assets::TensorStorageType requested,
    const std::vector<int64_t> & shape) {
    if (requested == engine::assets::TensorStorageType::Native) {
        return requested;
    }
    const ggml_type type = engine::assets::ggml_type_for_tensor_storage(requested);
    if (!ggml_is_quantized(type)) {
        return requested;
    }
    if (shape.size() < 2 || shape.back() % ggml_blck_size(type) != 0) {
        return engine::assets::TensorStorageType::F32;
    }
    return requested;
}

engine::assets::TensorData require_t3_tensor_data(
    const engine::assets::TensorSource & source,
    const std::string & name,
    engine::assets::TensorStorageType requested,
    const std::vector<int64_t> & shape) {
    return source.require_tensor(name, tensor_data_storage_for_shape(requested, shape), shape);
}

std::vector<float> llama3_rope_factors_for_t3(int64_t head_dim) {
    constexpr double kTheta = 500000.0;
    constexpr double kFactor = 8.0;
    constexpr double kLowFreqFactor = 1.0;
    constexpr double kHighFreqFactor = 4.0;
    constexpr double kOldContextLen = 8192.0;
    const double low_freq_wavelen = kOldContextLen / kLowFreqFactor;
    const double high_freq_wavelen = kOldContextLen / kHighFreqFactor;
    std::vector<float> factors(static_cast<size_t>(head_dim / 2), 1.0f);
    for (int64_t i = 0; i < head_dim / 2; ++i) {
        const double inv_freq = 1.0 / std::pow(kTheta, static_cast<double>(2 * i) / static_cast<double>(head_dim));
        const double wavelen = (2.0 * M_PI) / inv_freq;
        double coeff = 1.0;
        if (wavelen > low_freq_wavelen) {
            coeff = 1.0 / kFactor;
        } else if (wavelen >= high_freq_wavelen) {
            const double smooth_factor =
                (kOldContextLen / wavelen - kLowFreqFactor) / (kHighFreqFactor - kLowFreqFactor);
            coeff = (1.0 - smooth_factor) * (1.0 / kFactor) + smooth_factor;
        }
        factors[static_cast<size_t>(i)] = static_cast<float>(1.0 / coeff);
    }
    return factors;
}

}  // namespace

std::shared_ptr<const T3InferenceWeights> load_t3_inference_weights(
    const engine::assets::TensorSource & source,
    const engine::core::ExecutionContext & execution_context,
    engine::assets::TensorStorageType graph_weight_storage_type,
    bool load_reference_f32_graph_weights) {
    auto weights = std::make_shared<T3InferenceWeights>();
    weights->execution_context = &execution_context;
    weights->store = std::make_shared<engine::core::BackendWeightStore>(
        execution_context.backend(),
        execution_context.backend_type(),
        "loudr.t3.weights",
        kDefaultWeightStoreBytes);
    const auto text_emb_info = source.require_metadata("text_emb.weight");
    const auto speech_emb_info = source.require_metadata("speech_emb.weight");
    const auto text_pos_info = source.require_metadata("text_pos_emb.emb.weight");
    const auto speech_pos_info = source.require_metadata("speech_pos_emb.emb.weight");
    weights->hidden_size = text_emb_info.shape.at(1);
    weights->speaker_embed_size = source.require_metadata("cond_enc.spkr_enc.weight").shape.at(1);
    weights->num_heads = 16;
    // Grouped-query attention: derive the K/V head count from the checkpoint instead
    // of assuming MHA. k_proj is [kv_dim, hidden]; loudR-1 carries [256, 1024] over
    // head_dim 64, i.e. 4 KV heads against 16 Q heads.
    const int64_t head_dim = weights->hidden_size / weights->num_heads;
    const auto k_proj_shape = source.require_metadata("tfmr.layers.0.self_attn.k_proj.weight").shape;
    if (k_proj_shape.at(0) % head_dim != 0) {
        throw std::runtime_error("loudr T3 k_proj output is not a multiple of head_dim");
    }
    weights->num_kv_heads = static_cast<int64_t>(k_proj_shape.at(0)) / head_dim;
    weights->perceiver_num_heads = 4;
    weights->perceiver_query_tokens = source.require_metadata("cond_enc.perceiver.pre_attention_query").shape.at(1);
    weights->mlp_intermediate_size = source.require_metadata("tfmr.layers.0.mlp.gate_proj.weight").shape.at(0);
    weights->text_vocab = text_emb_info.shape.at(0);
    weights->speech_vocab = speech_emb_info.shape.at(0);
    weights->text_position_vocab = text_pos_info.shape.at(0);
    weights->speech_position_vocab = speech_pos_info.shape.at(0);
    weights->spkr_enc_weight = require_t3_tensor_data(
        source,
        "cond_enc.spkr_enc.weight",
        graph_weight_storage_type,
        source.require_metadata("cond_enc.spkr_enc.weight").shape);
    weights->spkr_enc_bias = source.require_tensor(
        "cond_enc.spkr_enc.bias",
        engine::assets::TensorStorageType::F32,
        source.require_metadata("cond_enc.spkr_enc.bias").shape);
    weights->emotion_adv_weight = require_t3_tensor_data(
        source,
        "cond_enc.emotion_adv_fc.weight",
        graph_weight_storage_type,
        source.require_metadata("cond_enc.emotion_adv_fc.weight").shape);
    weights->perceiver_pre_attention_query = require_t3_tensor_data(
        source,
        "cond_enc.perceiver.pre_attention_query",
        graph_weight_storage_type,
        source.require_metadata("cond_enc.perceiver.pre_attention_query").shape);
    weights->perceiver_norm_weight = source.require_tensor(
        "cond_enc.perceiver.attn.norm.weight",
        engine::assets::TensorStorageType::F32,
        source.require_metadata("cond_enc.perceiver.attn.norm.weight").shape);
    weights->perceiver_norm_bias = source.require_tensor(
        "cond_enc.perceiver.attn.norm.bias",
        engine::assets::TensorStorageType::F32,
        source.require_metadata("cond_enc.perceiver.attn.norm.bias").shape);
    weights->perceiver_to_q_weight = require_t3_tensor_data(
        source,
        "cond_enc.perceiver.attn.to_q.weight",
        graph_weight_storage_type,
        source.require_metadata("cond_enc.perceiver.attn.to_q.weight").shape);
    weights->perceiver_to_q_bias = source.require_tensor(
        "cond_enc.perceiver.attn.to_q.bias",
        engine::assets::TensorStorageType::F32,
        source.require_metadata("cond_enc.perceiver.attn.to_q.bias").shape);
    weights->perceiver_to_k_weight = require_t3_tensor_data(
        source,
        "cond_enc.perceiver.attn.to_k.weight",
        graph_weight_storage_type,
        source.require_metadata("cond_enc.perceiver.attn.to_k.weight").shape);
    weights->perceiver_to_k_bias = source.require_tensor(
        "cond_enc.perceiver.attn.to_k.bias",
        engine::assets::TensorStorageType::F32,
        source.require_metadata("cond_enc.perceiver.attn.to_k.bias").shape);
    weights->perceiver_to_v_weight = require_t3_tensor_data(
        source,
        "cond_enc.perceiver.attn.to_v.weight",
        graph_weight_storage_type,
        source.require_metadata("cond_enc.perceiver.attn.to_v.weight").shape);
    weights->perceiver_to_v_bias = source.require_tensor(
        "cond_enc.perceiver.attn.to_v.bias",
        engine::assets::TensorStorageType::F32,
        source.require_metadata("cond_enc.perceiver.attn.to_v.bias").shape);
    weights->perceiver_proj_out_weight = require_t3_tensor_data(
        source,
        "cond_enc.perceiver.attn.proj_out.weight",
        graph_weight_storage_type,
        source.require_metadata("cond_enc.perceiver.attn.proj_out.weight").shape);
    weights->perceiver_proj_out_bias = source.require_tensor(
        "cond_enc.perceiver.attn.proj_out.bias",
        engine::assets::TensorStorageType::F32,
        source.require_metadata("cond_enc.perceiver.attn.proj_out.bias").shape);
    weights->text_embedding_weight = require_t3_tensor_data(source, "text_emb.weight", graph_weight_storage_type, text_emb_info.shape);
    weights->speech_embedding_weight = require_t3_tensor_data(source, "speech_emb.weight", graph_weight_storage_type, speech_emb_info.shape);
    weights->text_position_weight =
        require_t3_tensor_data(source, "text_pos_emb.emb.weight", graph_weight_storage_type, text_pos_info.shape);
    weights->speech_position_weight =
        require_t3_tensor_data(source, "speech_pos_emb.emb.weight", graph_weight_storage_type, speech_pos_info.shape);
    const auto tfmr_norm_shape = source.require_metadata("tfmr.norm.weight").shape;
    weights->tfmr_norm_weight = source.require_f32("tfmr.norm.weight", tfmr_norm_shape);
    weights->tfmr_norm_tensor = weights->store->load_f32_tensor(source, "tfmr.norm.weight", tfmr_norm_shape);
    weights->rope_factors_tensor = weights->store->make_f32(
        engine::core::TensorShape::from_dims({weights->hidden_size / weights->num_heads / 2}),
        llama3_rope_factors_for_t3(weights->hidden_size / weights->num_heads));
    weights->text_head_weight = load_t3_graph_weight(
        *weights->store,
        source,
        "text_head.weight",
        graph_weight_storage_type,
        source.require_metadata("text_head.weight").shape,
        load_reference_f32_graph_weights);
    weights->speech_head_weight = load_t3_graph_weight(
        *weights->store,
        source,
        "speech_head.weight",
        graph_weight_storage_type,
        source.require_metadata("speech_head.weight").shape,
        load_reference_f32_graph_weights);
    // fusion_mtp2 (loudr-1-turbo): head2 + the fuse MLP. loudkit builds these
    // only when the manifest declares decode.mode "fusion_mtp2", and treats a
    // mode/weights disagreement as a load error in either direction; the
    // manifest cross-check lives in tts.cpp, the weight-presence check here.
    const bool has_head2 = source.has_tensor("head2.weight");
    const bool has_fuse = source.has_tensor("fuse.0.weight");
    if (has_head2 != has_fuse) {
        throw std::runtime_error(
            "loudr T3 checkpoint mixes fusion_mtp2 weights: head2 and fuse must ship together");
    }
    weights->fusion = has_head2;
    if (has_head2) {
        weights->head2_weight =
            source.require_f32("head2.weight", {weights->speech_vocab, 2 * weights->hidden_size});
        weights->fuse0_weight =
            source.require_f32("fuse.0.weight", {weights->hidden_size, 2 * weights->hidden_size});
        weights->fuse0_bias = source.require_f32("fuse.0.bias", {weights->hidden_size});
        weights->fuse2_weight =
            source.require_f32("fuse.2.weight", {weights->hidden_size, weights->hidden_size});
        weights->fuse2_bias = source.require_f32("fuse.2.bias", {weights->hidden_size});
    }
    // Layer count and per-layer shapes come from the checkpoint: loudR-1 carries 16
    // layers (the base Chatterbox model this was derived from carries 30), and its MLP
    // intermediate size is 2100 rather than 4096.
    size_t num_layers = 0;
    while (source.has_tensor("tfmr.layers." + std::to_string(num_layers) + ".input_layernorm.weight")) {
        ++num_layers;
    }
    if (num_layers == 0) {
        throw std::runtime_error("loudr T3 checkpoint has no tfmr layers");
    }
    const auto q_proj_shape = source.require_metadata("tfmr.layers.0.self_attn.q_proj.weight").shape;
    const auto k_proj_layer_shape = source.require_metadata("tfmr.layers.0.self_attn.k_proj.weight").shape;
    const auto v_proj_shape = source.require_metadata("tfmr.layers.0.self_attn.v_proj.weight").shape;
    const auto o_proj_shape = source.require_metadata("tfmr.layers.0.self_attn.o_proj.weight").shape;
    const auto gate_proj_shape = source.require_metadata("tfmr.layers.0.mlp.gate_proj.weight").shape;
    const auto down_proj_shape = source.require_metadata("tfmr.layers.0.mlp.down_proj.weight").shape;
    const auto layernorm_shape = source.require_metadata("tfmr.layers.0.input_layernorm.weight").shape;
    weights->layers.resize(num_layers);
    for (size_t layer = 0; layer < num_layers; ++layer) {
        const std::string prefix = "tfmr.layers." + std::to_string(layer);
        auto & out = weights->layers[static_cast<size_t>(layer)];
        out.input_layernorm_weight = source.require_f32(prefix + ".input_layernorm.weight", layernorm_shape);
        out.input_layernorm_tensor = weights->store->load_f32_tensor(source, prefix + ".input_layernorm.weight", layernorm_shape);
        out.q_proj_weight = load_t3_graph_weight(
            *weights->store,
            source,
            prefix + ".self_attn.q_proj.weight",
            graph_weight_storage_type,
            q_proj_shape,
            load_reference_f32_graph_weights);
        out.k_proj_weight = load_t3_graph_weight(
            *weights->store,
            source,
            prefix + ".self_attn.k_proj.weight",
            graph_weight_storage_type,
            k_proj_layer_shape,
            load_reference_f32_graph_weights);
        out.v_proj_weight = load_t3_graph_weight(
            *weights->store,
            source,
            prefix + ".self_attn.v_proj.weight",
            graph_weight_storage_type,
            v_proj_shape,
            load_reference_f32_graph_weights);
        out.o_proj_weight = load_t3_graph_weight(
            *weights->store,
            source,
            prefix + ".self_attn.o_proj.weight",
            graph_weight_storage_type,
            o_proj_shape,
            load_reference_f32_graph_weights);
        out.post_attention_layernorm_weight = source.require_f32(prefix + ".post_attention_layernorm.weight", layernorm_shape);
        out.post_attention_layernorm_tensor = weights->store->load_f32_tensor(source, prefix + ".post_attention_layernorm.weight", layernorm_shape);
        out.gate_proj_weight = load_t3_graph_weight(
            *weights->store,
            source,
            prefix + ".mlp.gate_proj.weight",
            graph_weight_storage_type,
            gate_proj_shape,
            load_reference_f32_graph_weights);
        out.up_proj_weight = load_t3_graph_weight(
            *weights->store,
            source,
            prefix + ".mlp.up_proj.weight",
            graph_weight_storage_type,
            gate_proj_shape,
            load_reference_f32_graph_weights);
        out.down_proj_weight = load_t3_graph_weight(
            *weights->store,
            source,
            prefix + ".mlp.down_proj.weight",
            graph_weight_storage_type,
            down_proj_shape,
            load_reference_f32_graph_weights);
    }
    weights->store->upload();
    return weights;
}

}  // namespace engine::community_models::loudr
