#include "engine/community_models/loudr/tts.h"

#include "components/loudr_sampler.h"

#include "engine/framework/io/json.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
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
    int64_t real_speech_tokens,
    int64_t flow_steps,
    uint64_t seed) {
    // loudR-1 is single-path (no CFG): cfg_rate 0, cosine Euler grid, the
    // checkpoint's n_cfm_timesteps steps. The runtime L2-normalizes the flow
    // speaker embedding internally, matching loudkit's F.normalize before
    // spk_embed_affine_layer.
    //
    // Randomness follows loudkit's deterministic design (models/noise.py):
    // per-stage seeds from window._derive, Philox-addressed noise fields.
    // Matching them makes a (seed, text, voice) render reproducible against
    // the loudkit reference on top of identical T3 tokens.
    const uint64_t flow_seed = components::loudr_derive_seed(seed, 1);    // _STREAM_FLOW
    const uint64_t vocoder_seed = components::loudr_derive_seed(seed, 2);  // _STREAM_VOCODER

    // Flow prior: loudkit flow._prior -> gaussian_field(flow_seed, 0, 80, t_mel)
    // with t_mel covering the prompt+query frames (TOKEN_MEL_RATIO = 2); with
    // a static window the query is the padded length.
    const int64_t total_tokens =
        static_cast<int64_t>(ref.prompt_token_count) + static_cast<int64_t>(speech_tokens.size());
    const int64_t t_mel = 2 * total_tokens;
    const std::vector<float> flow_noise =
        components::loudr_gaussian_field(flow_seed, /*stream=*/0, /*rows=*/80, t_mel);
    const auto mel = s3gen.token_to_mel(
        ref,
        speech_tokens,
        static_cast<int64_t>(speech_tokens.size()),
        flow_steps,
        /*cfg_rate=*/0.0f,
        /*cosine_schedule=*/true,
        flow_noise,
        seed,
        /*timing=*/nullptr);

    // With a static window the flow returns 2 * static_length frames (the
    // padded query); loudkit cuts the mel to the real speech region before
    // the vocoder (flow.decode: x[:, prompt_frames : prompt_frames + 2n]).
    std::vector<float> vocoder_mel = std::move(mel.mel);
    int64_t vocoder_frames = mel.frames;
    const int64_t real_frames = 2 * real_speech_tokens;
    if (vocoder_frames > real_frames) {
        std::vector<float> sliced(static_cast<size_t>(mel.channels * real_frames), 0.0f);
        for (int64_t channel = 0; channel < mel.channels; ++channel) {
            std::copy_n(
                vocoder_mel.data() + static_cast<ptrdiff_t>(channel * vocoder_frames),
                static_cast<size_t>(real_frames),
                sliced.data() + static_cast<ptrdiff_t>(channel * real_frames));
        }
        vocoder_mel = std::move(sliced);
        vocoder_frames = real_frames;
    }

    // Vocoder excitation (loudkit vocoder._excitation): per-harmonic phase
    // offsets then a standard-normal field (harmonics, n_samples). HiFT maps
    // phase_uniform[h] -> u*2pi - pi and forces phase[0] = 0, so feeding the
    // raw uniforms reproduces loudkit's (u*2-1)*pi phases exactly.
    const auto & vocoder_weights = s3gen.vocoder().weights();
    const int64_t harmonics = vocoder_weights->config.nb_harmonics + 1;
    int64_t upsample_scale = vocoder_weights->config.istft_hop;
    for (const int64_t rate : vocoder_weights->config.upsample_rates) {
        upsample_scale *= rate;
    }
    const int64_t n_samples = vocoder_frames * upsample_scale;
    std::vector<float> source_random;
    source_random.reserve(static_cast<size_t>(harmonics + harmonics * n_samples));
    source_random.push_back(0.0f);  // phase[0] is forced to zero inside HiFT.
    const std::vector<double> phase_uniforms =
        components::loudr_uniforms_row(vocoder_seed, /*stream=*/0, /*step=*/0, harmonics - 1);
    for (const double u : phase_uniforms) {
        source_random.push_back(static_cast<float>(u));
    }
    const std::vector<float> excitation_noise =
        components::loudr_gaussian_field(vocoder_seed, /*stream=*/1, harmonics, n_samples);
    source_random.insert(source_random.end(), excitation_noise.begin(), excitation_noise.end());
    if (const char * mel_path = std::getenv("LOUDR_DEBUG_MEL"); mel_path != nullptr) {
        std::FILE * handle = std::fopen(mel_path, "wb");
        if (handle != nullptr) {
            std::fwrite(vocoder_mel.data(), sizeof(float), vocoder_mel.size(), handle);
            std::fclose(handle);
            std::fprintf(stderr, "[loudr] dumped mel %lldx%lld to %s\n",
                         static_cast<long long>(mel.channels), static_cast<long long>(vocoder_frames), mel_path);
        }
    }
    const auto voc = s3gen.vocoder().synthesize(vocoder_mel, vocoder_frames, seed, /*prior_noise_values=*/0, &source_random);

    engine::codecs::s3gen::S3GenInferenceOutputs outputs;
    outputs.waveform = voc.waveform;
    outputs.samples = voc.samples;
    outputs.mel = std::move(vocoder_mel);
    outputs.mel_channels = mel.channels;
    outputs.mel_frames = vocoder_frames;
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
        // silence_token_ids lives at the manifest top level in both shipped
        // checkpoints (loudr-1 and loudr-1-turbo); older drafts of this parse
        // looked under sampling_defaults and silently came up empty, which
        // dropped the min-p exemption for pause tokens.
        if (const auto * silences = manifest.find("silence_token_ids"); silences != nullptr) {
            for (const auto & item : silences->as_array()) {
                manifest_defaults_.silence_token_ids.push_back(static_cast<int32_t>(item.as_i64()));
            }
        } else if (const auto * silences = manifest.find("sampling_defaults");
                   silences != nullptr && silences->find("silence_token_ids") != nullptr) {
            for (const auto & item : silences->find("silence_token_ids")->as_array()) {
                manifest_defaults_.silence_token_ids.push_back(static_cast<int32_t>(item.as_i64()));
            }
        }
        if (const auto * eos = manifest.find("eos_floor"); eos != nullptr) {
            if (const auto * v = eos->find("min_tokens_floor"); v != nullptr) {
                manifest_defaults_.min_tokens_floor = v->as_i64();
            }
            if (const auto * v = eos->find("min_tokens_text_ratio"); v != nullptr) {
                manifest_defaults_.min_tokens_text_ratio = v->as_f32();
            }
        }
        if (const auto * window = manifest.find("window"); window != nullptr) {
            if (const auto * v = window->find("static_length"); v != nullptr && v->is_number()) {
                static_window_length_ = v->as_i64();
            }
            if (const auto * v = window->find("static_prompt_tokens"); v != nullptr && v->is_number()) {
                static_prompt_tokens_ = v->as_i64();
            }
            if (const auto * v = window->find("pad_token_id"); v != nullptr && v->is_number()) {
                pad_token_id_ = static_cast<int32_t>(v->as_i64());
            }
        }
        if (const auto * steps = manifest.find("n_cfm_timesteps"); steps != nullptr) {
            manifest_defaults_.flow_steps = steps->as_i64();
        }
    } catch (...) {
        // A malformed manifest must not brick the model; the published defaults
        // above are what every shipped checkpoint carries anyway.
    }

    // Decode mode (loudkit manifest): loudR-1 ships "single" (or no decode
    // block) at format_version 1; loudr-1-turbo ships "fusion_mtp2" at
    // format_version 2. loudkit refuses a mode/weights disagreement in either
    // direction -- running a turbo checkpoint on the single-token loop yields
    // fluent speech that does not match the text, which the project treats as
    // worse than a crash -- so cross-check the manifest against the loaded T3
    // weights (t3_weights.cpp checks weight presence; the pair loop itself is
    // selected by the weights, not by this field).
    {
        std::string decode_mode = "single";
        int64_t format_version = 1;
        try {
            const auto manifest = assets_->resources.parse_json("manifest");
            if (const auto * v = manifest.find("format_version"); v != nullptr && v->is_number()) {
                format_version = v->as_i64();
            }
            if (const auto * decode = manifest.find("decode"); decode != nullptr) {
                decode_mode = engine::io::json::optional_string(*decode, "mode", "single");
            }
        } catch (...) {
            // A manifest we cannot read leaves the defaults; the weight
            // cross-check below still catches a real disagreement.
        }
        const bool weights_fusion = t3_weights_->fusion;
        if (decode_mode == "fusion_mtp2") {
            if (format_version != 2) {
                throw std::runtime_error("loudr: decode.mode fusion_mtp2 requires format_version 2, got " +
                                         std::to_string(format_version));
            }
            if (!weights_fusion) {
                throw std::runtime_error(
                    "loudr: manifest declares decode.mode fusion_mtp2 but the package carries no head2/fuse weights");
            }
        } else if (decode_mode != "single") {
            throw std::runtime_error("loudr: unsupported decode.mode '" + decode_mode + "'");
        } else if (weights_fusion) {
            throw std::runtime_error(
                "loudr: package carries fusion_mtp2 weights but the manifest does not declare decode.mode");
        }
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
    request.silence_token_ids = config.silence_token_ids;
    // loudkit: floor = max(min_tokens_floor, int(n_text_tokens * ratio)),
    // where n_text_tokens is the framed text token count.
    request.eos_floor = std::max<int64_t>(
        config.min_tokens_floor,
        static_cast<int64_t>(static_cast<double>(request.text_tokens.size()) * config.min_tokens_text_ratio));
    request.guidance_scale = 0.0f;  // single-path: no CFG.

    const auto t3_outputs = t3_->generate_speech_tokens(request);

    if (std::getenv("LOUDR_DEBUG_TOKENS") != nullptr) {
        std::fprintf(stderr, "[loudr] predicted tokens (%zu):", t3_outputs.predicted_tokens.size());
        for (const int32_t token : t3_outputs.predicted_tokens) {
            std::fprintf(stderr, " %d", token);
        }
        std::fprintf(stderr, "\n");
    }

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
    if (!t3_outputs.hit_eos &&
        t3_outputs.predicted_tokens.size() >= static_cast<size_t>(request.max_new_tokens)) {
        // loudr v1 renders a single 255-token window per request; long-form
        // chunking (loudkit's stream.joined) is not implemented yet, so text
        // that needs more tokens is cut off. Warn instead of failing silently.
        std::fprintf(stderr,
                     "warning: loudr hit the %lld-token single-window limit; the text may "
                     "be longer than one window and the audio may be truncated.\n",
                     static_cast<long long>(request.max_new_tokens));
    }

    engine::codecs::s3gen::S3GenConditioning ref;
    // loudkit's window recipe (models/windowing.py frame_windows): with a
    // static window the flow conditions on [static_prompt_tokens prompt |
    // static_length query] tokens, the query padded with pad_token_id, and
    // the prompt mel cut to the truncated prompt length. Without one, exact
    // lengths and the full prompt.
    std::vector<int32_t> flow_speech_tokens = speech_tokens;
    int64_t real_speech_tokens = static_cast<int64_t>(speech_tokens.size());
    if (static_window_length_ > 0) {
        const int64_t full_prompt = static_cast<int64_t>(profile.prompt_tokens.size());
        // loudkit frame_windows: the prompt is always static_prompt_tokens
        // long - profiles shorter than that are padded with pad_token_id -
        // and the prompt mel is cut to (and zero-padded up to) that token
        // length. Voices with shorter profiles (e.g. emma: 231 tokens) must
        // not shorten the row, or the prior field width and the mel cut move.
        const int64_t target_prompt =
            static_prompt_tokens_ > 0 ? static_prompt_tokens_ : full_prompt;
        const int64_t keep = std::min(full_prompt, target_prompt);
        ref.prompt_tokens.assign(profile.prompt_tokens.begin(),
                                 profile.prompt_tokens.begin() + keep);
        ref.prompt_tokens.resize(
            static_cast<size_t>(target_prompt), static_cast<size_t>(pad_token_id_));
        ref.prompt_token_count = target_prompt;
        const int64_t prompt_region_frames = 2 * target_prompt;
        const int64_t mel_frames = std::min(profile.prompt_mel_frames, prompt_region_frames);
        ref.prompt_feat.assign(
            profile.prompt_mel.begin(),
            profile.prompt_mel.begin() + static_cast<ptrdiff_t>(mel_frames) * profile.prompt_mel_dims);
        ref.prompt_feat.resize(
            static_cast<size_t>(prompt_region_frames) * profile.prompt_mel_dims, 0.0f);
        ref.prompt_feat_frames = prompt_region_frames;
        if (static_cast<int64_t>(flow_speech_tokens.size()) < static_window_length_) {
            flow_speech_tokens.resize(static_cast<size_t>(static_window_length_),
                                      static_cast<size_t>(pad_token_id_));
        }
    } else {
        ref.prompt_tokens = profile.prompt_tokens;
        ref.prompt_token_count = static_cast<int64_t>(profile.prompt_tokens.size());
        ref.prompt_feat = profile.prompt_mel;
        ref.prompt_feat_frames = profile.prompt_mel_frames;
    }
    ref.prompt_feat_dims = profile.prompt_mel_dims;
    ref.embedding = profile.flow_embedding;
    ref.embedding_size = static_cast<int64_t>(profile.flow_embedding.size());

    return synthesize_waveform(
        *s3gen_, ref, flow_speech_tokens, real_speech_tokens, config.flow_steps, config.seed);
}

}  // namespace engine::community_models::loudr