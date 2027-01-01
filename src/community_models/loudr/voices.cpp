#include "engine/community_models/loudr/voices.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>

namespace engine::community_models::loudr {

namespace {

std::vector<int32_t> require_i32_array(
    const engine::assets::TensorSource & source,
    const std::string & name,
    int64_t expected_count) {
    const auto raw = source.require_tensor_data(name);
    if (raw.metadata.dtype != "i32") {
        throw std::runtime_error("loudR expected an i32 tensor for " + name + ", got " + raw.metadata.dtype);
    }
    if (raw.bytes.size() != static_cast<size_t>(expected_count) * sizeof(int32_t)) {
        throw std::runtime_error("loudR tensor size mismatch for " + name);
    }
    std::vector<int32_t> out(static_cast<size_t>(expected_count));
    std::memcpy(out.data(), raw.bytes.data(), raw.bytes.size());
    return out;
}

}  // namespace

std::vector<std::string> list_loudr_voices(const engine::assets::TensorSource & voices_source) {
    std::vector<std::string> names;
    // The bundle opens the voices namespace with its prefix stripped, so tensor
    // names here are "<voice>/<field>".
    for (const auto & tensor : voices_source.tensors()) {
        const auto slash = tensor.name.find('/');
        if (slash == std::string::npos || slash == 0) {
            continue;
        }
        names.push_back(tensor.name.substr(0, slash));
    }
    std::sort(names.begin(), names.end());
    names.erase(std::unique(names.begin(), names.end()), names.end());
    return names;
}

LoudrVoiceProfile load_loudr_voice(
    const engine::assets::TensorSource & voices_source,
    const std::string & voice_name) {
    const std::string base = voice_name + "/";
    if (!voices_source.has_tensor(base + "speaker_embedding")) {
        throw std::runtime_error("loudR: unknown voice '" + voice_name + "'");
    }

    LoudrVoiceProfile profile;
    profile.name = voice_name;
    profile.speaker_embedding = voices_source.require_f32(
        base + "speaker_embedding", {256});

    const auto cond_shape = voices_source.require_metadata(base + "cond_prompt_tokens").shape;
    profile.cond_prompt_tokens = require_i32_array(
        voices_source, base + "cond_prompt_tokens", cond_shape.at(0));

    const auto prompt_shape = voices_source.require_metadata(base + "prompt_tokens").shape;
    profile.prompt_tokens = require_i32_array(
        voices_source, base + "prompt_tokens", prompt_shape.at(0));

    // Ships as [mel_dim, frames]; S3Gen conditioning wants [frames, mel_dim].
    const auto mel_shape = voices_source.require_metadata(base + "prompt_mel").shape;
    if (mel_shape.size() != 2) {
        throw std::runtime_error("loudR: prompt_mel must be 2-D, got rank " + std::to_string(mel_shape.size()));
    }
    const int64_t mel_dims = mel_shape.at(0);
    const int64_t mel_frames = mel_shape.at(1);
    const auto mel = voices_source.require_f32(base + "prompt_mel", mel_shape);
    profile.prompt_mel.assign(mel.begin(), mel.end());
    for (int64_t frame = 0; frame < mel_frames; ++frame) {
        for (int64_t dim = 0; dim < mel_dims; ++dim) {
            profile.prompt_mel[static_cast<size_t>(frame * mel_dims + dim)] =
                mel[static_cast<size_t>(dim * mel_frames + frame)];
        }
    }
    profile.prompt_mel_frames = mel_frames;
    profile.prompt_mel_dims = mel_dims;

    profile.flow_embedding = voices_source.require_f32(base + "flow_embedding", {192});
    return profile;
}

}  // namespace engine::community_models::loudr