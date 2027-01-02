#pragma once

#include "engine/community_models/loudr/assets.h"
#include "engine/community_models/loudr/voices.h"
#include "engine/framework/core/execution_context.h"
#include "engine/framework/runtime/session.h"

#include "engine/framework/modules/speaker_encoders/campplus_encoder_runtime.h"
#include "engine/framework/modules/speech_encoders/s3_tokenizer_runtime.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace engine::community_models::loudr {

// Reference-audio enrollment: the loudkit `enroll.py` recipe, ported.
//
// A reference recording becomes a LoudrVoiceProfile with the same fields the
// built-in voices ship (the shipped profiles were enrolled the same way):
//   - prompt_mel / prompt_tokens: the first 10 s of the clip (24 kHz matcha
//     log-mel and the S3 FSQ tokenizer's 25 Hz tokens, aligned at exactly two
//     mel frames per token) -- the S3Gen flow conditioning;
//   - flow_embedding: the CAM++ 192-d x-vector of that same 10 s clip;
//   - cond_prompt_tokens: up to 150 S3 tokens of the first 6 s at 16 kHz --
//     the T3 perceiver prompt;
//   - speaker_embedding: the 256-d utterance (RTC-style LSTM) voice-encoder
//     embedding of the WHOLE clip, L2-normalized.
//
// All resampling is loudkit's torchaudio `sinc_interp_hann` law (float64 kernel
// computation stored as float32, float32 accumulation), because that is what
// the reference enrollment ran with. The frontend stage outputs are retained
// in LoudrEnrollmentResult so the parity harness can compare them against
// loudkit's committed enrollment fixture stage by stage.
struct LoudrEnrollmentResult {
    LoudrVoiceProfile profile;

    // Intermediates (parity-fixture comparison; empty unless requested via
    // LoudrEnroller::enroll with stages=true).
    std::vector<float> wav24_full;    // input resampled to 24 kHz (whole clip)
    std::vector<float> wav24;         // first 10 s of wav24_full
    std::vector<float> wav16_flow;    // wav24 resampled 24k -> 16k
    std::vector<float> wav16_t3;      // wav24_full resampled 24k -> 16k
    std::vector<float> tokenizer_mel;      // [128 * frames] feature-major
    int64_t tokenizer_mel_frames = 0;
    std::vector<float> tokenizer_mel_cond; // [128 * frames] feature-major
    int64_t tokenizer_mel_cond_frames = 0;
    std::vector<float> matcha_mel;         // [80 * frames] feature-major
    int64_t matcha_mel_frames = 0;
    std::vector<float> kaldi_fbank;        // [frames * 80] time-major
    int64_t kaldi_fbank_frames = 0;
    std::vector<float> voiceenc_trimmed;   // librosa-trimmed 16 kHz waveform
    std::vector<float> voiceenc_mel;       // [frames * 40] time-major power mel
    int64_t voiceenc_mel_frames = 0;
};

// One 3-layer LSTM block of the utterance voice encoder.
struct LoudrVoiceEncoderLayerWeights {
    std::vector<float> weight_ih;  // [1024, in]
    std::vector<float> weight_hh;  // [1024, 256]
    std::vector<float> bias_ih;
    std::vector<float> bias_hh;
    int64_t input_size = 0;
};

class LoudrEnroller {
public:
    // Builds the S3 tokenizer, CAM++ speaker encoder and utterance voice
    // encoder from the assets' enrollment/voice_encoder tensor sources.
    // Throws when either namespace is absent. `execution` must outlive this.
    LoudrEnroller(const LoudrAssets & assets, const engine::core::ExecutionContext & execution);

    // loudkit's validate_reference_audio: positive sample rate, mono, finite,
    // 1..30 s, peak >= 1e-4. Throws std::invalid_argument with loudkit's
    // wording on refusal.
    static void validate_reference_audio(const std::vector<float> & wav, int sample_rate);

    // Enroll one mono (or downmixable) reference recording. `stages` retains
    // the frontend intermediates for the parity harness.
    LoudrEnrollmentResult enroll(
        const runtime::AudioBuffer & audio,
        const std::string & name = "",
        bool stages = false) const;

    static constexpr int64_t kSampleRate24k = 24000;
    static constexpr int64_t kSampleRate16k = 16000;
    static constexpr int64_t kMaxRefSeconds = 10;      // prompt window cap
    static constexpr int64_t kCondPromptSeconds = 6;   // T3 cond prompt cap
    static constexpr int64_t kCondPromptTokens = 150;  // loudkit _COND_PROMPT_TOKENS
    static constexpr int64_t kTokenMelRatio = 2;       // mel frames per token

private:
    std::unique_ptr<modules::S3TokenizerRuntime> tokenizer_runtime_;
    std::unique_ptr<modules::CampplusEncoderRuntime> speaker_encoder_;
    std::vector<LoudrVoiceEncoderLayerWeights> voice_layers_;  // 3 x LSTM(256)
    std::vector<float> proj_weight_;        // [256, 256]
    std::vector<float> proj_bias_;          // [256]
};

}  // namespace engine::community_models::loudr