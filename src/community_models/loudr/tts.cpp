#include "engine/community_models/loudr/tts.h"

#include "engine/framework/io/json.h"

#include <mutex>
#include <stdexcept>

namespace engine::community_models::loudr {

namespace {

constexpr int32_t kSpeechVocabSize = 6561;  // ids below the start marker are acoustic codebook ids
constexpr float kEmotionNeutral = 0.5f;     // loudkit's EMOTION_NEUTRAL

engine::codecs::s3gen::S3GenInferenceOutputs synthesize_waveform(
    engine::codecs::s3gen::S3GenRuntime & s3gen,
    const engine::codecs::s3gen::S3GenConditioning & ref,
    const std::vector<int32_t> & speech_tokens,
    int64_t flow_steps,
    uint64_t seed) {
    // loudR-1 is single-path (no CFG): cfg_rate 0, cosine Euler grid, the
    // checkpoint's n_cfm_timesteps steps. The runtime L2-normalizes the flow
    // speaker embedding internally, matching loudkit's F.normalize before
    // spk_embed_affine_layer.
    const auto mel = s3gen.token_to_mel(
        ref,
        speech_tokens,
        static_cast<int64_t>(speech_tokens.size()),
        flow_steps,
        /*cfg_rate=*/0.0f,
        /*cosine_schedule=*/true,
        /*full_noise=*/{},
        seed,
        /*timing=*/nullptr);
    const auto voc = s3gen.decode_waveform(mel.mel, mel.frames, seed);

    engine::codecs::s3gen::S3GenInferenceOutputs outputs;
    outputs.waveform = voc.waveform;
    outputs.samples = voc.samples;
    outputs.mel = mel.mel;
    outputs.mel_channels = mel.channels;
    outputs.mel_frames = mel.frames;
    return outputs;
}

}  // namespace

LoudrTTSComponent::LoudrTTSComponent(
    std::shared_ptr<const LoudrAssets> assets,
    const engine::core::ExecutionContext & execution_context)
    : assets_(std::move(assets)) {
    if (assets_ == nullptr) {
        throw std::runtime_error("loudR TTS component requires assets");
    }

    frontend_ = LoudrTextFrontend::load(assets_->resources.require_file("tokenizer_json"));

    // loudkit's reference graphs compute the T3 stack in fp32 (its ONNX export
    // upcasts the fp16 checkpoint weights), and its RMSNorm explicitly normalizes
    // in fp32 because fp16 activations overflow on 1024-wide variance. Load the
    // graph weights as F32 so audio.cpp's activations stay fp32 too; the values
    // are exactly representable since they originate from fp16.
    t3_weights_ = load_t3_inference_weights(
        *assets_->t3_weights, execution_context, engine::assets::TensorStorageType::F32);
    t3_ = std::make_unique<T3InferenceComponent>(t3_weights_, execution_context);

    engine::codecs::s3gen::S3GenConfig s3gen_config;  // Conditional variant, defaults match the checkpoint.
    // loudR's mel2wav ships plain weights (no torch weight-norm parametrization),
    // so the HiFT vocoder loads under the Canonical layout -- the same layout the
    // repacked Chatterbox Turbo package uses.
    engine::codecs::s3gen::S3GenWeightBinding s3gen_binding;
    s3gen_binding.vocoder_layout = engine::modules::HiftVocoderWeightLayout::Canonical;
    s3gen_ = std::make_unique<engine::codecs::s3gen::S3GenRuntime>(
        assets_->s3gen_weights,
        execution_context,
        s3gen_config,
        engine::codecs::s3gen::S3GenRuntimeOptions{engine::assets::TensorStorageType::Native},
        s3gen_binding);

    voice_ids_ = list_loudr_voices(*assets_->voices);
    if (voice_ids_.empty()) {
        throw std::runtime_error("loudR package carries no voice profiles");
    }

    // Manifest sampling defaults (loudr_manifest.json sidecar); fall back to the
    // published values when a field is missing.
    manifest_defaults_ = LoudrGenerateConfig{};
    try {
        const auto manifest = assets_->resources.parse_json("manifest");
        if (const auto * sampling = manifest.find("sampling_defaults"); sampling != nullptr) {
            if (const auto * v = sampling->find("temperature"); v != nullptr) {
                manifest_defaults_.temperature = v->as_f32();
            }
            if (const auto * v = sampling->find("min_p"); v != nullptr) {
                manifest_defaults_.min_p = v->as_f32();
            }
            if (const auto * v = sampling->find("repetition_penalty"); v != nullptr) {
                manifest_defaults_.repetition_penalty = v->as_f32();
            }
            if (const auto * v = sampling->find("max_new_tokens"); v != nullptr) {
                manifest_defaults_.max_tokens = v->as_i64();
            }
        }
        if (const auto * steps = manifest.find("n_cfm_timesteps"); steps != nullptr) {
            manifest_defaults_.flow_steps = steps->as_i64();
        }
    } catch (...) {
        // A malformed manifest must not brick the model; the published defaults
        // above are what every shipped checkpoint carries anyway.
    }
}

const LoudrVoiceProfile & LoudrTTSComponent::voice(const std::string & voice_id) const {
    std::lock_guard<std::mutex> lock(voice_cache_mutex_);
    const auto cached = voice_cache_.find(voice_id);
    if (cached != voice_cache_.end()) {
        return cached->second;
    }
    auto loaded = load_loudr_voice(*assets_->voices, voice_id);
    auto & stored = voice_cache_.emplace(voice_id, std::move(loaded)).first->second;
    return stored;
}

engine::codecs::s3gen::S3GenInferenceOutputs LoudrTTSComponent::generate(
    const std::string & text,
    const std::string & language,
    const std::string & voice_id,
    const LoudrGenerateConfig & config) const {
    const auto & profile = voice(voice_id);

    T3GenerateRequest request;
    request.speaker_embedding = profile.speaker_embedding;
    request.cond_prompt_speech_tokens = profile.cond_prompt_tokens;
    request.emotion_adv = {kEmotionNeutral};
    request.text_tokens = frontend_->encode(text, language);
    request.max_new_tokens = config.max_tokens;
    request.temperature = config.temperature;
    request.min_p = config.min_p;
    request.repetition_penalty = config.repetition_penalty;
    request.top_p = 1.0f;  // loudkit's sampler has no nucleus cutoff.
    request.do_sample = true;
    request.seed = config.seed;
    request.guidance_scale = 0.0f;  // single-path: no CFG.

    const auto t3_outputs = t3_->generate_speech_tokens(request);

    // loudkit's strip_specials(): keep ids below the start marker.
    std::vector<int32_t> speech_tokens;
    speech_tokens.reserve(t3_outputs.predicted_tokens.size());
    for (const int32_t token : t3_outputs.predicted_tokens) {
        if (token >= 0 && token < kSpeechVocabSize) {
            speech_tokens.push_back(token);
        }
    }
    if (speech_tokens.empty()) {
        throw std::runtime_error("loudR T3 generated no speech tokens");
    }

    engine::codecs::s3gen::S3GenConditioning ref;
    ref.prompt_tokens = profile.prompt_tokens;
    ref.prompt_token_count = static_cast<int64_t>(profile.prompt_tokens.size());
    ref.prompt_feat = profile.prompt_mel;
    ref.prompt_feat_frames = profile.prompt_mel_frames;
    ref.prompt_feat_dims = profile.prompt_mel_dims;
    ref.embedding = profile.flow_embedding;
    ref.embedding_size = static_cast<int64_t>(profile.flow_embedding.size());

    return synthesize_waveform(*s3gen_, ref, speech_tokens, config.flow_steps, config.seed);
}

}  // namespace engine::community_models::loudr