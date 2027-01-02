#include "engine/community_models/loudr/session.h"

#include "engine/community_models/loudr/loudr_enroll.h"
#include "engine/framework/debug/profiler.h"
#include "engine/framework/runtime/options.h"

#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <stdexcept>
#include <vector>

namespace engine::community_models::loudr {

namespace {

constexpr int32_t kSampleRate = 24000;

// Double, not runtime::parse_float_option: the sampling law runs in the
// reference's float64 and a float round-trip of 0.8/0.05/1.2 moves the stop
// probability into the range the postprocess detectors resolve (see
// components/loudr_sampler.h).
double parse_double_option(
    const std::unordered_map<std::string, std::string> & options,
    const char * key) {
    const auto it = options.find(key);
    if (it == options.end() || it->second.empty()) {
        throw std::runtime_error(std::string("loudR option requires a value: ") + key);
    }
    const double value = std::strtod(it->second.c_str(), nullptr);
    if (!std::isfinite(value)) {
        throw std::runtime_error("loudR option must be a finite number: " + std::string(key));
    }
    return value;
}

LoudrGenerateConfig make_generate_config(
    const std::unordered_map<std::string, std::string> & options,
    const LoudrGenerateConfig & defaults) {
    LoudrGenerateConfig config = defaults;
    if (options.count("temperature") != 0 && !options.at("temperature").empty()) {
        config.temperature = parse_double_option(options, "temperature");
    }
    if (options.count("min_p") != 0 && !options.at("min_p").empty()) {
        config.min_p = parse_double_option(options, "min_p");
    }
    if (options.count("repetition_penalty") != 0 && !options.at("repetition_penalty").empty()) {
        config.repetition_penalty = parse_double_option(options, "repetition_penalty");
    }
    if (const auto value = runtime::parse_u32_option(options, {"max_tokens"})) {
        config.max_tokens = *value;
    }
    if (const auto value = runtime::parse_u64_option(options, {"seed"})) {
        config.seed = *value;
    }
    return config;
}

std::string option_or(const std::unordered_map<std::string, std::string> & options,
                      const std::string & key,
                      const std::string & fallback) {
    const auto it = options.find(key);
    return (it != options.end() && !it->second.empty()) ? it->second : fallback;
}

// `loudr.weight_type` selects the S3Gen weight storage. The default is F32,
// not the package's native fp16: the reference datapath is fp32 and the GPU
// backends compute mixed fp16-weight matmuls at reduced precision (the mel
// noise then rides the HiFT NSF phase accumulator into an audible waveform
// divergence -- see the storage rationale in tts.cpp). "native" opts back into
// the checkpoint's fp16 storage for memory-bound deployments. Quantized S3Gen
// storage is not validated for this family, so it is refused here.
engine::assets::TensorStorageType s3gen_weight_storage(const runtime::SessionOptions & options) {
    for (const auto & [key, value] : options.options) {
        (void)value;
        if (key.rfind("loudr.", 0) == 0 && key != "loudr.weight_type") {
            throw std::runtime_error("unknown loudR session option: " + key);
        }
    }
    return runtime::parse_tensor_storage_option(
        options.options, "loudr.weight_type", engine::assets::TensorStorageType::F32,
        {engine::assets::TensorStorageType::F32, engine::assets::TensorStorageType::Native});
}

}  // namespace

LoudrSession::LoudrSession(
    runtime::TaskSpec task,
    runtime::SessionOptions options,
    std::shared_ptr<const LoudrAssets> assets)
    : RuntimeSessionBase(options), task_(std::move(task)), assets_(std::move(assets)) {
    if (!assets_) {
        throw std::runtime_error("loudR session requires assets");
    }
    if (task_.task != runtime::VoiceTaskKind::Tts) {
        throw std::runtime_error("loudR session supports --task tts only");
    }
    if (task_.mode != runtime::RunMode::Offline && task_.mode != runtime::RunMode::Streaming) {
        throw std::runtime_error("loudR session supports offline and streaming modes only");
    }
    s3gen_storage_ = s3gen_weight_storage(options);
}

LoudrSession::~LoudrSession() = default;

std::string LoudrSession::family() const {
    return "loudr";
}

runtime::VoiceTaskKind LoudrSession::task_kind() const {
    return task_.task;
}

runtime::RunMode LoudrSession::run_mode() const {
    return task_.mode;
}

uint64_t LoudrSession::reference_audio_hash(const runtime::AudioBuffer & audio) const {
    // FNV-1a over (sample rate, channels, samples): the cache key only has to
    // distinguish references within one session, not be collision-proof.
    uint64_t hash = 1469598103934665603ULL;
    auto mix = [&hash](uint64_t byte) {
        hash ^= byte;
        hash *= 1099511628211ULL;
    };
    for (const auto & field : {static_cast<uint64_t>(audio.sample_rate),
                               static_cast<uint64_t>(audio.channels)}) {
        for (int shift = 0; shift < 64; shift += 8) {
            mix(static_cast<uint64_t>((field >> shift) & 0xFF));
        }
    }
    for (float sample : audio.samples) {
        uint64_t bits = 0;
        std::memcpy(&bits, &sample, sizeof(float));
        for (int shift = 0; shift < 64; shift += 8) {
            mix((bits >> shift) & 0xFF);
        }
    }
    return hash == 0 ? 1 : hash;
}

const LoudrVoiceProfile * LoudrSession::enrolled_voice(
    const std::optional<runtime::VoiceCondition> & voice) {
    if (!voice.has_value() || !voice->speaker.has_value() || !voice->speaker->audio.has_value()) {
        return nullptr;
    }
    const auto & reference = *voice->speaker->audio;
    const uint64_t key = reference_audio_hash(reference);
    if (enrolled_profile_.has_value() && enrolled_profile_key_ == key) {
        return &*enrolled_profile_;
    }
    if (!enroller_) {
        enroller_ = std::make_unique<LoudrEnroller>(*assets_, execution_context());
    }
    auto result = enroller_->enroll(reference, "cloned");
    enrolled_profile_ = std::move(result.profile);
    enrolled_profile_key_ = key;
    engine::debug::timing_log_scalar(
        "loudr.enroll.reference_samples", static_cast<int64_t>(reference.samples.size()));
    return &*enrolled_profile_;
}

void LoudrSession::prepare(const runtime::SessionPreparationRequest & request) {
    (void) enrolled_voice(request.voice);
    if (!component_) {
        component_ =
            std::make_unique<LoudrTTSComponent>(assets_, execution_context(), s3gen_storage_);
    }
    mark_prepared();
}

runtime::TaskResult LoudrSession::run(const runtime::TaskRequest & request) {
    if (task_.mode != runtime::RunMode::Offline) {
        throw std::runtime_error("loudR run requires an offline session");
    }
    return synthesize(request, /*streaming=*/false);
}

runtime::TaskResult LoudrSession::generate_stream(const runtime::TaskRequest & request) {
    return synthesize(request, /*streaming=*/true);
}

void LoudrSession::reset_stream_state() {
    // The component holds no per-request state: every generate() call derives
    // its seeds from the request and renders stateless windows.
}

runtime::TaskResult LoudrSession::synthesize(const runtime::TaskRequest & request, bool streaming) {
    const auto wall_start = std::chrono::steady_clock::now();
    require_prepared("loudR run");
    if (!request.text_input.has_value() || request.text_input->text.empty()) {
        throw std::runtime_error("loudR run requires text input");
    }
    // Manifest-derived defaults live on the component; the session only layers
    // request options on the published checkpoint values.
    const auto config = make_generate_config(request.options, component_->manifest_defaults());
    const std::string voice_id = option_or(request.options, "voice_id", "joe");
    const std::string language = option_or(request.options, "language", "en");

    // Streaming publishes each edge-faded window as its render completes --
    // loudkit's stream granularity (one Result per window; the joined audio is
    // the same bytes the offline path concatenates).
    std::function<void(const std::vector<float> &)> window_sink;
    if (streaming && stream_event_sink()) {
        window_sink = [this](const std::vector<float> & samples) {
            runtime::StreamEvent event;
            event.audio_output = runtime::AudioBuffer{kSampleRate, 1, samples};
            stream_event_sink()(event);
        };
    }
    // Reference-audio cloning takes precedence over voice_id when both are
    // given (the reference is the more specific instruction); enrollment runs
    // here as well as in prepare() so a run-only session still works.
    const auto * enrolled = enrolled_voice(request.voice);
    const auto outputs = enrolled != nullptr
        ? component_->generate(request.text_input->text, language, *enrolled, config, window_sink)
        : component_->generate(request.text_input->text, language, voice_id, config, window_sink);

    runtime::TaskResult result;
    result.audio_output = runtime::AudioBuffer{kSampleRate, 1, std::move(outputs.waveform)};
    engine::debug::timing_log_scalar("session.wall_ms", engine::debug::elapsed_ms(wall_start));
    return result;
}

}  // namespace engine::community_models::loudr