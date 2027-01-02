#include "engine/community_models/loudr/tts.h"

#include "components/loudr_chunking.h"
#include "components/loudr_edge_fade.h"
#include "components/loudr_postprocess.h"
#include "components/loudr_sampler.h"
#include "components/loudr_speechtext.h"

#include "engine/framework/io/json.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <unordered_set>

namespace engine::community_models::loudr {

namespace {

constexpr int32_t kSpeechVocabSize = 6561;   // ids below the start marker are acoustic codebook ids
constexpr int32_t kStopSpeechToken = 6562;   // loudkit's stop_speech_token
constexpr float kEmotionNeutral = 0.5f;      // loudkit's EMOTION_NEUTRAL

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

LoudrTTSComponent::~LoudrTTSComponent() = default;

LoudrTTSComponent::LoudrTTSComponent(
    std::shared_ptr<const LoudrAssets> assets,
    const engine::core::ExecutionContext & execution_context,
    engine::assets::TensorStorageType s3gen_storage_type)
    : assets_(std::move(assets)) {
    if (assets_ == nullptr) {
        throw std::runtime_error("loudR TTS component requires assets");
    }

    frontend_ = LoudrTextFrontend::load(assets_->resources.require_file("tokenizer_json"));

    // loudkit's speech-text funnel tables (frontend/numbers.py + dates.py +
    // letters.py grammars, the numeral fold and the Polish respelling
    // lexicons). loudr_speech_text() runs on the request text before the
    // chunker, matching loudkit's engine._stream. The spec makes the number
    // and numeral tables required sidecars; the Polish respelling pair is
    // optional (an absent lexicon just disables Polish loanword respelling).
    funnel_ = std::make_unique<components::LoudrFunnelData>();
    *funnel_ = components::loudr_load_funnel_data(
        assets_->resources.read_text("numbers_json"),
        assets_->resources.read_text("numerals_json"),
        assets_->resources.has_file("pl_respell_json")
            ? assets_->resources.read_text("pl_respell_json")
            : std::string(),
        assets_->resources.has_file("pl_rules_json")
            ? assets_->resources.read_text("pl_rules_json")
            : std::string());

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
    //
    // Weight storage: the reference datapath is fp32 (loudkit's ONNX export
    // upcasts the fp16 checkpoint weights), and the storage type changes the
    // numbers, not just the footprint: the CPU backend upcasts fp16 weights
    // inside its fp32 kernels, but the Vulkan backend computes mixed fp16-weight
    // matmuls at reduced precision (measured: mel rms diff 1.1e-2 native vs
    // 1.1e-3 f32, waveform corr vs the CPU render 0.944 native vs 0.9999 f32 --
    // the HiFT NSF cumulative-phase accumulator amplifies any mel noise). So the
    // default stores the flow estimator F32 (lossless: the values originate in
    // fp16) on every backend; `loudr.weight_type=native` opts back into the
    // checkpoint's fp16 storage for memory-bound deployments.
    engine::codecs::s3gen::S3GenWeightBinding s3gen_binding;
    s3gen_binding.vocoder_layout = engine::modules::HiftVocoderWeightLayout::Canonical;
    s3gen_ = std::make_unique<engine::codecs::s3gen::S3GenRuntime>(
        assets_->s3gen_weights,
        execution_context,
        s3gen_config,
        engine::codecs::s3gen::S3GenRuntimeOptions{s3gen_storage_type},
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
            // as_number(), not as_f32(): the sampling law runs in the
            // reference's float64 (see components/loudr_sampler.h).
            if (const auto * v = sampling->find("temperature"); v != nullptr) {
                manifest_defaults_.temperature = v->as_number();
            }
            if (const auto * v = sampling->find("min_p"); v != nullptr) {
                manifest_defaults_.min_p = v->as_number();
            }
            if (const auto * v = sampling->find("repetition_penalty"); v != nullptr) {
                manifest_defaults_.repetition_penalty = v->as_number();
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
                manifest_defaults_.min_tokens_text_ratio = v->as_number();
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
            if (const auto * v = window->find("max_speech_tokens"); v != nullptr && v->is_number()) {
                window_max_speech_tokens_ = v->as_i64();
            }
        }
        // Long-form chunking (manifest chunking section) and the render
        // postprocess: edge fade, length ceiling, sample rate.
        if (const auto * chunking = manifest.find("chunking"); chunking != nullptr) {
            chunking_enabled_ = engine::io::json::optional_bool(*chunking, "enabled", chunking_enabled_);
            if (const auto * v = chunking->find("max_tokens"); v != nullptr && v->is_number()) {
                chunk_max_tokens_ = v->as_i64();
            }
            if (const auto * v = chunking->find("prefix_tokens"); v != nullptr && v->is_number()) {
                chunk_prefix_tokens_ = v->as_i64();
            }
            if (const auto * seps = chunking->find("split_on"); seps != nullptr) {
                chunk_split_on_.clear();
                for (const auto & item : seps->as_array()) {
                    chunk_split_on_.push_back(item.as_string());
                }
            }
        }
        if (const auto * fade = manifest.find("edge_fade_seconds"); fade != nullptr && fade->is_number()) {
            edge_fade_seconds_ = fade->as_f32();
        }
        // The postprocess detectors' preset: every threshold the shipped
        // checkpoints override, over the loudkit dataclass defaults baked into
        // LoudrPostprocessConfig. The manifests carry the ceiling, filler, echo
        // and desperation constants; the repetition/stall/census knobs are
        // defaults (the censuses are empty, so the run rules read the
        // sampler's silence list).
        postprocess_ = std::make_unique<components::LoudrPostprocessConfig>();
        if (const auto * pp = manifest.find("postprocess"); pp != nullptr) {
            // as_number(), not as_f32(): the detector thresholds are compared
            // against sampler probabilities in double precision, and a float
            // round-trip could flip a boundary case (echo_weak is 0.003).
            auto set_f64 = [pp](const char * key, double & target) {
                if (const auto * v = pp->find(key); v != nullptr && v->is_number()) {
                    target = v->as_number();
                }
            };
            auto set_i64 = [pp](const char * key, int64_t & target) {
                if (const auto * v = pp->find(key); v != nullptr && v->is_number()) {
                    target = v->as_i64();
                }
            };
            if (const auto * v = pp->find("mode"); v != nullptr && v->is_string()) {
                postprocess_->mode = v->as_string();
            }
            set_f64("ceiling_speech_per_text_token", postprocess_->ceiling_speech_per_text_token);
            set_i64("ceiling_slack_tokens", postprocess_->ceiling_slack_tokens);
            set_f64("trailing_filler_threshold", postprocess_->trailing_filler_threshold);
            set_i64("trailing_silence_run_tokens", postprocess_->trailing_silence_run_tokens);
            set_f64("desperation_band_ratio", postprocess_->desperation_band_ratio);
            set_i64("desperation_band_floor", postprocess_->desperation_band_floor);
            set_f64("filler_min_eos_probability", postprocess_->filler_min_eos_probability);
            set_f64("desperation_speech_per_text_token",
                    postprocess_->desperation_speech_per_text_token);
            set_i64("desperation_min_text_tokens", postprocess_->desperation_min_text_tokens);
            set_f64("desperation_min_keep_per_text_token",
                    postprocess_->desperation_min_keep_per_text_token);
            set_i64("ended_tail_silence_run", postprocess_->ended_tail_silence_run);
            set_i64("ended_tail_blip_max", postprocess_->ended_tail_blip_max);
            set_i64("ended_tail_word_max", postprocess_->ended_tail_word_max);
            set_i64("filler_max_speech_after_run", postprocess_->filler_max_speech_after_run);
            set_i64("ended_tail_keep", postprocess_->ended_tail_keep);
            set_f64("echo_strong_eos_probability", postprocess_->echo_strong_eos_probability);
            set_i64("echo_strong_max_tail", postprocess_->echo_strong_max_tail);
            set_i64("echo_strong_min_position_pct", postprocess_->echo_strong_min_position_pct);
            set_f64("echo_weak_eos_probability", postprocess_->echo_weak_eos_probability);
            set_i64("echo_weak_max_tail", postprocess_->echo_weak_max_tail);
            set_i64("echo_weak_min_position_pct", postprocess_->echo_weak_min_position_pct);
            set_i64("retry_max_attempts", postprocess_->retry_max_attempts);
            set_f64("pacing_tolerance", postprocess_->pacing_tolerance);
            set_i64("repetition_max_period", postprocess_->repetition_max_period);
            set_i64("repetition_min_cycles", postprocess_->repetition_min_cycles);
            set_i64("dropout_min_tokens", postprocess_->dropout_min_tokens);
            set_i64("stall_run_tokens", postprocess_->stall_run_tokens);
            set_i64("repetition_min_span", postprocess_->repetition_min_span);
            if (const auto * v = pp->find("repetition_resume"); v != nullptr && v->is_string()) {
                postprocess_->repetition_resume = v->as_string();
            }
            if (const auto * v = pp->find("repetition_silence"); v != nullptr && v->is_string()) {
                postprocess_->repetition_silence = v->as_string();
            }
        }
        if (const auto * sr = manifest.find("sample_rate"); sr != nullptr && sr->is_number()) {
            sample_rate_ = sr->as_i64();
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
    const LoudrGenerateConfig & config,
    const std::function<void(const std::vector<float> &)> & window_sink) const {
    return generate(text, language, voice(voice_id), config, window_sink);
}

engine::codecs::s3gen::S3GenInferenceOutputs LoudrTTSComponent::generate(
    const std::string & text,
    const std::string & language,
    const LoudrVoiceProfile & profile,
    const LoudrGenerateConfig & config,
    const std::function<void(const std::vector<float> &)> & window_sink) const {

    // loudkit's engine: split at prose boundaries into window-sized chunks
    // (frontend/chunking.py split_text), render each chunk under its own
    // derived seed with a short speech-token carry, and concatenate the
    // edge-faded renders (stream.joined).
    // loudkit's engine._stream normalizes the whole text with speech_text
    // first, then splits the *normalized* text into chunks (verified against
    // loudkit stream.py/engine.py: prepared = speech_text(text, language);
    // chunks = split_text(prepared, ...)).
    const std::string normalized = components::loudr_speech_text(text, language, *funnel_);
    components::LoudrChunkConfig chunk_config;
    chunk_config.enabled = chunking_enabled_;
    chunk_config.max_tokens = chunk_max_tokens_;
    chunk_config.prefix_tokens = chunk_prefix_tokens_;
    chunk_config.split_on = chunk_split_on_;
    const auto chunks = components::loudr_split_text(
        components::loudr_utf8_to_codepoints(normalized), chunk_config, language);
    if (chunks.empty()) {
        throw std::runtime_error(
            "loudR: nothing to speak -- the text funnel removed every character");
    }

    // No carry across calls: audio.cpp has no streaming continuation, so the
    // first chunk starts without a prefix.
    std::vector<int32_t> prefix;
    std::vector<float> waveform;
    for (size_t chunk_index = 0; chunk_index < chunks.size(); ++chunk_index) {
        const int64_t index = static_cast<int64_t>(chunk_index);
        // loudkit windows_for_chunk: chunk 0 keeps the request seed, later
        // chunks derive one (_STREAM_CHUNK = 16).
        const uint64_t chunk_seed =
            index == 0 ? config.seed : components::loudr_derive_seed(config.seed, 16 + index);
        // loudkit stream.pipelined: is_terminal marks the passage's last
        // chunk; several postprocess detectors only fire on terminal chunks.
        const bool is_terminal = chunk_index + 1 == chunks.size();
        auto windows = windows_for_chunk(
            chunks[chunk_index], language, profile, config, index, chunk_seed, prefix,
            is_terminal);
        for (auto & window : windows) {
            // loudkit stream.pipelined yields one Result per window; the sink
            // sees the same edge-faded bytes the join concatenates.
            if (window_sink) {
                window_sink(window.waveform);
            }
            waveform.insert(waveform.end(), window.waveform.begin(), window.waveform.end());
        }
        // The carry comes off the last window of the chunk (pair-aligned
        // under fusion_mtp2).
        prefix = components::loudr_carry_pair_aligned(
            windows.back().speech, chunk_prefix_tokens_, t3_weights_->fusion);
    }

    engine::codecs::s3gen::S3GenInferenceOutputs outputs;
    outputs.waveform = std::move(waveform);
    outputs.samples = static_cast<int64_t>(outputs.waveform.size());
    return outputs;
}

std::vector<LoudrTTSComponent::WindowAudio> LoudrTTSComponent::windows_for_chunk(
    const std::vector<uint32_t> & chunk,
    const std::string & language,
    const LoudrVoiceProfile & profile,
    const LoudrGenerateConfig & config,
    int64_t index,
    uint64_t seed,
    const std::vector<int32_t> & prefix,
    bool is_terminal) const {
    (void)index;  // only the warnings quote it
    const std::string chunk_text = components::loudr_codepoints_to_utf8(chunk);
    WindowAudio window =
        render_window(chunk_text, language, profile, config, seed, prefix, is_terminal);
    if (!window.hit_window_cap) {
        return {std::move(window)};
    }
    // cap_resplit "word" (the shipped default): the chunk filled its window,
    // so halve it at the word boundary nearest the middle. Both halves
    // derive from the chunk seed, so a re-split cannot move any later
    // chunk's seed; the second half's seed derives from the chunk seed
    // (_STREAM_RESPLIT = 4096) and carries the first half's tail. A half
    // that still overruns is not split again.
    std::vector<uint32_t> first_codepoints;
    std::vector<uint32_t> second_codepoints;
    if (!components::loudr_split_in_half(chunk, first_codepoints, second_codepoints)) {
        std::fprintf(stderr,
                     "warning: loudr chunk %lld hit the %lld-token window and could not be "
                     "split; its tail is not spoken.\n",
                     static_cast<long long>(index),
                     static_cast<long long>(window_max_speech_tokens_));
        return {std::move(window)};
    }
    // loudkit windows_for_chunk: the first half is never terminal; the second
    // keeps the chunk's terminal flag.
    WindowAudio first = render_window(components::loudr_codepoints_to_utf8(first_codepoints),
                                      language,
                                      profile,
                                      config,
                                      seed,
                                      prefix,
                                      /*is_terminal=*/false);
    const auto second_prefix = components::loudr_carry_pair_aligned(
        first.speech, chunk_prefix_tokens_, t3_weights_->fusion);
    WindowAudio second = render_window(
        components::loudr_codepoints_to_utf8(second_codepoints),
        language,
        profile,
        config,
        components::loudr_derive_seed(seed, 4096),
        second_prefix,
        is_terminal);
    if (first.hit_window_cap || second.hit_window_cap) {
        std::fprintf(stderr,
                     "warning: loudr chunk %lld still hit the %lld-token window after "
                     "re-splitting; part of its text is not spoken.\n",
                     static_cast<long long>(index),
                     static_cast<long long>(window_max_speech_tokens_));
    }
    return {std::move(first), std::move(second)};
}

LoudrTTSComponent::WindowAudio LoudrTTSComponent::render_window(
    const std::string & text,
    const std::string & language,
    const LoudrVoiceProfile & profile,
    const LoudrGenerateConfig & config,
    uint64_t chunk_seed,
    const std::vector<int32_t> & prefix,
    bool is_terminal) const {
    WindowAudio result;
    const components::LoudrPostprocessConfig & pp = *postprocess_;

    T3GenerateRequest request;
    request.speaker_embedding = profile.speaker_embedding;
    request.cond_prompt_speech_tokens = profile.cond_prompt_tokens;
    request.emotion_adv = {kEmotionNeutral};
    request.text_tokens = frontend_->encode(text, language);
    // loudkit's postprocess ceiling (ceiling_for): generation stops at
    // int(n_text_tokens * ratio) + slack tokens whatever the model thinks --
    // and only when the detectors are on (mode "off" leaves the raw cap).
    int64_t cap = config.max_tokens;
    if (pp.mode != "off") {
        cap = std::min<int64_t>(
            cap,
            components::loudr_ceiling_for(
                static_cast<int64_t>(request.text_tokens.size()), pp, window_max_speech_tokens_));
    }
    request.max_new_tokens = cap;
    request.initial_speech_tokens = prefix;
    request.temperature = config.temperature;
    request.min_p = config.min_p;
    request.repetition_penalty = config.repetition_penalty;
    request.top_p = 1.0f;  // loudkit's sampler has no nucleus cutoff.
    request.do_sample = true;
    request.seed = chunk_seed;
    request.silence_token_ids = config.silence_token_ids;
    // loudkit: floor = max(min_tokens_floor, int(n_text_tokens * ratio)),
    // where n_text_tokens is the framed text token count.
    request.eos_floor = std::max<int64_t>(
        config.min_tokens_floor,
        static_cast<int64_t>(static_cast<double>(request.text_tokens.size()) *
                             config.min_tokens_text_ratio));
    request.guidance_scale = 0.0f;  // single-path: no CFG.
    const int64_t text_token_count = static_cast<int64_t>(request.text_tokens.size());

    // loudkit window.generate_window: one committed row per attempt -- every
    // generated token with the stop marker popped when it ended the row. The
    // detectors index into the raw row, so nothing is renumbered before them.
    struct GeneratedRow {
        std::vector<int32_t> tokens;
        bool ended = false;
        int64_t eos_peak_at = -1;
        double eos_peak_prob = 0.0;
    };
    auto generate_row = [&](uint64_t gen_seed) {
        T3GenerateRequest row_request = request;
        row_request.seed = gen_seed;
        auto outputs = t3_->generate_speech_tokens(row_request);
        GeneratedRow row;
        row.tokens = std::move(outputs.predicted_tokens);
        row.ended = !row.tokens.empty() && row.tokens.back() == kStopSpeechToken;
        if (row.ended) {
            row.tokens.pop_back();
        }
        row.eos_peak_at = outputs.eos_peak_at;
        row.eos_peak_prob = outputs.eos_peak_prob;
        return row;
    };

    GeneratedRow row = generate_row(chunk_seed);
    components::LoudrInspection verdict;
    bool hit_cap = false;
    bool hit_window = false;
    {
        struct Attempt {
            std::vector<int32_t> tokens;
            components::LoudrInspection verdict;
            bool hit_cap = false;
            bool hit_window = false;
            int64_t silence_count = 0;
        };
        std::optional<Attempt> best;
        // dead_air: the render census when a checkpoint ships one, else the
        // sampler's silence list (both shipped checkpoints: the latter).
        const std::vector<int32_t> & dead_air =
            !pp.silence_render_ids.empty() ? pp.silence_render_ids : request.silence_token_ids;
        int64_t attempt = 0;
        while (true) {
            // Both flags read the row the window shipped: "the window has to
            // be what stopped it, not the length ceiling".
            hit_cap = !row.ended && static_cast<int64_t>(row.tokens.size()) >= cap;
            hit_window =
                !row.ended && static_cast<int64_t>(row.tokens.size()) >= window_max_speech_tokens_;
            components::LoudrInspectArgs args;
            args.text_token_count = text_token_count;
            args.min_tokens = request.eos_floor;
            args.eos_peak_at = row.eos_peak_at;
            args.eos_peak_prob = row.eos_peak_prob;
            args.ended = row.ended;
            args.is_terminal = is_terminal;
            args.hit_ceiling = hit_cap;
            args.silence = &request.silence_token_ids;
            verdict = components::loudr_inspect(row.tokens, args, pp);
            const bool condemned = verdict.reason == "dropout" || verdict.suspect;
            if (!condemned || pp.mode == "off") {
                break;
            }
            // A condemned window re-rolls under a derived seed; the attempt
            // that ships is the one with the fewest true-silence tokens,
            // earliest on a tie (strict <).
            int64_t silence_count = 0;
            {
                const std::unordered_set<int32_t> dead(dead_air.begin(), dead_air.end());
                for (const int32_t token : row.tokens) {
                    if (dead.count(token) != 0) {
                        ++silence_count;
                    }
                }
            }
            if (!best.has_value() || silence_count < best->silence_count) {
                best = Attempt{row.tokens, verdict, hit_cap, hit_window, silence_count};
            }
            if (attempt >= pp.retry_max_attempts) {
                row.tokens = std::move(best->tokens);
                verdict = best->verdict;
                hit_cap = best->hit_cap;
                hit_window = best->hit_window;
                break;
            }
            ++attempt;
            row = generate_row(components::loudr_derive_seed(chunk_seed, 8 + attempt));
        }
    }

    // mode "trim" applies the verdict's cut; "report" attaches it without
    // acting (loudkit generate_window).
    std::vector<int32_t> gen = std::move(row.tokens);
    if (pp.mode == "trim" && verdict.keep < static_cast<int64_t>(gen.size())) {
        gen.resize(static_cast<size_t>(verdict.keep));
    }

    if (std::getenv("LOUDR_DEBUG_TOKENS") != nullptr) {
        std::fprintf(stderr, "[loudr] predicted tokens (%zu):", gen.size());
        for (const int32_t token : gen) {
            std::fprintf(stderr, " %d", token);
        }
        std::fprintf(stderr, "\n");
    }

    // loudkit's strip_specials(): keep ids below the start marker. It runs
    // after the trim -- the detectors saw the raw row.
    std::vector<int32_t> speech_tokens;
    speech_tokens.reserve(gen.size());
    for (const int32_t token : gen) {
        if (token >= 0 && token < kSpeechVocabSize) {
            speech_tokens.push_back(token);
        }
    }
    if (speech_tokens.empty()) {
        throw std::runtime_error("loudR T3 generated no speech tokens");
    }
    result.speech = std::move(speech_tokens);
    result.hit_window_cap = hit_window;

    engine::codecs::s3gen::S3GenConditioning ref;
    // loudkit's window recipe (models/windowing.py frame_windows): with a
    // static window the flow conditions on [static_prompt_tokens prompt |
    // static_length query] tokens, the query padded with pad_token_id, and
    // the prompt mel cut to the truncated prompt length. Without one, exact
    // lengths and the full prompt.
    std::vector<int32_t> flow_speech_tokens = result.speech;
    int64_t real_speech_tokens = static_cast<int64_t>(result.speech.size());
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

    result.waveform = synthesize_waveform(
        *s3gen_, ref, flow_speech_tokens, real_speech_tokens, config.flow_steps, chunk_seed)
                          .waveform;
    // loudkit render_window: the edge fade is part of the rendered bytes.
    components::loudr_fade_edges(result.waveform, edge_fade_seconds_, sample_rate_);
    return result;
}

}  // namespace engine::community_models::loudr