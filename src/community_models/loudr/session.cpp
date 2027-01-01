#include "engine/community_models/loudr/session.h"

#include "engine/framework/debug/profiler.h"
#include "engine/framework/runtime/options.h"

#include <stdexcept>

namespace engine::community_models::loudr {

namespace {

constexpr int32_t kSampleRate = 24000;

LoudrGenerateConfig make_generate_config(
    const std::unordered_map<std::string, std::string> & options,
    const LoudrGenerateConfig & defaults) {
    LoudrGenerateConfig config = defaults;
    if (const auto value = runtime::parse_float_option(options, {"temperature"})) {
        config.temperature = *value;
    }
    if (const auto value = runtime::parse_float_option(options, {"min_p"})) {
        config.min_p = *value;
    }
    if (const auto value = runtime::parse_float_option(options, {"repetition_penalty"})) {
        config.repetition_penalty = *value;
    }
    if (const auto value = runtime::parse_u32_option(options, {"max_tokens"})) {
        config.max_tokens = *value;
    }
    if (const auto value = runtime::parse_u32_option(options, {"seed"})) {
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
    if (task_.mode != runtime::RunMode::Offline) {
        throw std::runtime_error("loudR session only supports offline mode");
    }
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

void LoudrSession::prepare(const runtime::SessionPreparationRequest & request) {
    if (request.voice.has_value() && request.voice->speaker.has_value() &&
        request.voice->speaker->audio.has_value()) {
        throw std::runtime_error(
            "loudR does not support reference-audio voice cloning yet (enrollment is not "
            "implemented) -- use one of the 64 built-in voices via the voice_id option");
    }
    if (!component_) {
        component_ = std::make_unique<LoudrTTSComponent>(assets_, execution_context());
    }
    mark_prepared();
}

runtime::TaskResult LoudrSession::run(const runtime::TaskRequest & request) {
    const auto wall_start = std::chrono::steady_clock::now();
    require_prepared("loudR run");
    if (!request.text_input.has_value() || request.text_input->text.empty()) {
        throw std::runtime_error("loudR run requires text input");
    }
    const LoudrGenerateConfig defaults;
    // Manifest-derived defaults live on the component; the session only layers
    // request options on the published checkpoint values.
    const auto config = make_generate_config(request.options, defaults);
    const std::string voice_id = option_or(request.options, "voice_id", "joe");
    const std::string language = option_or(request.options, "language", "en");

    const auto outputs = component_->generate(request.text_input->text, language, voice_id, config);

    runtime::TaskResult result;
    result.audio_output = runtime::AudioBuffer{kSampleRate, 1, outputs.waveform};
    engine::debug::timing_log_scalar("session.wall_ms", engine::debug::elapsed_ms(wall_start));
    return result;
}

}  // namespace engine::community_models::loudr