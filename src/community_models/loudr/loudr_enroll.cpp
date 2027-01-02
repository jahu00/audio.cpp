// loudR reference-audio enrollment -- a port of loudkit's enroll.py recipe
// (loudkit 0.2.0, Apache-2.0): reference recording -> LoudrVoiceProfile.
//
// The frontend laws mirror the reference implementation stage for stage:
//   - resampling: loudkit models/resample.py, torchaudio's sinc_interp_hann
//     with gcd reduction -- float64 kernel computation stored as float32,
//     float32 accumulation, constant padding, ceil output length;
//   - matcha prompt mel: reflect-padded (n_fft-hop)/2, uncentered STFT at
//     24 kHz (n_fft = win = 1920, hop = 480), |X|^2 + 1e-9 magnitude, Slaney
//     80-bin projection, log(clamp(mel, 1e-5));
//   - S3 tokenizer mel: the framework s3_log_mel frontend (torch.stft-style
//     centered STFT, checkpoint Slaney filterbank verified against it);
//   - CAM++ fbank: the framework ReferenceAudioFrontend::campplus_fbank_16k
//     (kaldi law: povey window, 0.97 pre-emphasis, log-fbank);
//   - voice encoder: librosa.effects.trim(top_db=20) (2048/512 zero-padded
//     frames, max-RMS reference, strict > -top_db), 40-bin power mel at
//     16 kHz (centered reflect STFT, n_fft = win = 400, hop = 160), 160-frame
//     partials strided at round((16000/1.3)/160) = 77 frames, 3x256 LSTM,
//     ReLU(proj(h)), per-partial L2 norm, mean, L2 norm.
//
// The LSTM and trimming ports follow the framework-side chatterbox voice
// encoder (src/models/chatterbox/voice_encoder_impl.cpp), re-parameterized to
// loudkit's enrollment constants; loudR keeps its own copy because the
// enrollment constants (n_fft 400, rate 1.3, min coverage 0.8) differ from
// chatterbox's and the model library must not link another model's sources.

#include "engine/community_models/loudr/loudr_enroll.h"

#include "engine/framework/audio/conversion.h"
#include "engine/framework/audio/dsp.h"
#include "engine/framework/audio/mel_spectrogram_frontend.h"
#include "engine/framework/audio/reference_audio_frontend.h"
#include "engine/framework/audio/resampling.h"
#include "engine/framework/modules/speaker_encoders/campplus_encoder_runtime.h"
#include "engine/framework/modules/speech_encoders/s3_tokenizer_runtime.h"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <utility>

namespace engine::community_models::loudr {

namespace {

constexpr int64_t kMinEnrollSeconds = 1;
constexpr int64_t kMaxEnrollSeconds = 30;
constexpr float kSilencePeak = 1e-4F;
constexpr const char * kGoodInput =
    "A good input is 5 to 10 seconds of one person speaking, clean, "
    "without music or a second voice.";

float sigmoid(float value) {
    if (value >= 0.0f) {
        return 1.0F / (1.0F + std::exp(-value));
    }
    const float z = std::exp(value);
    return z / (1.0F + z);
}

std::vector<float> l2_normalize(std::vector<float> values) {
    double sum = 0.0;
    for (float value : values) {
        sum += static_cast<double>(value) * static_cast<double>(value);
    }
    const float norm = static_cast<float>(std::sqrt(sum));
    if (norm > 0.0F) {
        for (float & value : values) {
            value /= norm;
        }
    }
    return values;
}

// loudkit models/resample.py: torchaudio sinc_interp_hann, gcd-reduced, with
// loudkit's float64-kernel / float32-accumulation dataloa.
std::vector<float> loudr_resample(const std::vector<float> & input, int source_rate, int target_rate) {
    if (source_rate == target_rate) {
        return input;
    }
    engine::audio::TorchaudioSincHannResampleOptions options;
    options.kernel_mode = engine::audio::TorchaudioSincHannKernelMode::Float64ComputationStoredAsFloat32;
    options.accumulation = engine::audio::TorchaudioSincHannAccumulation::Float32;
    return engine::audio::resample_mono_torchaudio_sinc_hann(input, source_rate, target_rate, options);
}

// librosa.effects.trim(top_db): frame 2048, hop 512, zero-padded by
// frame_length/2, reference = max frame RMS, non-silent frames strictly
// above -top_db.
std::vector<float> librosa_trim(const std::vector<float> & audio, float top_db) {
    if (audio.empty()) {
        return audio;
    }
    constexpr int64_t frame_length = 2048;
    constexpr int64_t hop_length = 512;
    const int64_t pad = frame_length / 2;
    std::vector<float> padded(static_cast<size_t>(audio.size() + 2 * pad), 0.0F);
    std::copy(audio.begin(), audio.end(), padded.begin() + pad);
    const int64_t frames = 1 + (static_cast<int64_t>(padded.size()) - frame_length) / hop_length;
    std::vector<float> rms(static_cast<size_t>(frames), 0.0F);
    float ref = 0.0F;
    for (int64_t frame = 0; frame < frames; ++frame) {
        const int64_t start = frame * hop_length;
        double power = 0.0;
        for (int64_t i = 0; i < frame_length; ++i) {
            const double sample = static_cast<double>(padded[static_cast<size_t>(start + i)]);
            power += sample * sample;
        }
        const float value = static_cast<float>(std::sqrt(power / static_cast<double>(frame_length)));
        rms[static_cast<size_t>(frame)] = value;
        ref = std::max(ref, value);
    }
    if (ref <= 0.0F) {
        return {};
    }
    int64_t first = -1;
    int64_t last = -1;
    for (int64_t frame = 0; frame < frames; ++frame) {
        const float value = rms[static_cast<size_t>(frame)];
        const float db = 20.0F * std::log10(std::max(value, 1.0e-10F) / ref);
        if (db > -top_db) {
            if (first < 0) {
                first = frame;
            }
            last = frame;
        }
    }
    if (first < 0) {
        return {};
    }
    const int64_t start = first * hop_length;
    const int64_t end = std::min<int64_t>(static_cast<int64_t>(audio.size()), (last + 1) * hop_length);
    if (end <= start) {
        return {};
    }
    return std::vector<float>(audio.begin() + static_cast<ptrdiff_t>(start),
                              audio.begin() + static_cast<ptrdiff_t>(end));
}

// The voice-encoder power mel, loudkit's law: centered reflect-padded STFT
// (n_fft = win = 400, hop = 160, periodic Hann at 16 kHz), |X|^2 power, and
// the Slaney 40-bin basis at 0..8 kHz, time-major. This stage carries its own
// STFT instead of the shared mel frontend because the frontend's magnitude
// path squares a sqrt (|X| -> sqrt(|X|^2+eps) -> ^2), and the resulting ~1e-6
// power noise is amplified roughly 500x through the enrollment LSTM into the
// speaker embedding; taking the power straight from the complex spectrum
// keeps this stage at the reference's own f32 noise floor. The projection
// accumulates in float64 like the matcha path.
std::vector<float> voice_encoder_power_mel(const std::vector<float> & trimmed) {
    constexpr int64_t kNfft = 400;
    constexpr int64_t kHop = 160;
    constexpr int64_t kMels = 40;
    const int64_t pad = kNfft / 2;
    const int64_t n = static_cast<int64_t>(trimmed.size());
    std::vector<float> padded(static_cast<size_t>(n + 2 * pad), 0.0F);
    std::copy(trimmed.begin(), trimmed.end(), padded.begin() + pad);
    for (int64_t k = 1; k <= pad; ++k) {
        padded[static_cast<size_t>(pad - k)] = trimmed[static_cast<size_t>(k)];
        padded[static_cast<size_t>(pad + n + k - 1)] = trimmed[static_cast<size_t>(n - 1 - k)];
    }
    const int64_t frames = 1 + n / kHop;
    const int64_t bins = kNfft / 2 + 1;
    // Periodic Hann and the DFT twiddles in double precision: the reference
    // (librosa/scipy) computes both in double, and an exact f64 DFT puts this
    // stage at the reference's own generation noise (~5e-7) instead of the
    // ~2.6e-6 an f32 FFT leaves behind. Enrollment is one-shot, so the naive
    // O(bins * n_fft) transform (~0.5 GFlop for a 30 s clip) is fine.
    constexpr double kPi = 3.14159265358979323846;
    std::vector<double> window(static_cast<size_t>(kNfft));
    for (int64_t i = 0; i < kNfft; ++i) {
        window[static_cast<size_t>(i)] = 0.5 - 0.5 * std::cos(2.0 * kPi * static_cast<double>(i) / static_cast<double>(kNfft));
    }
    std::vector<double> cos_tab(static_cast<size_t>(bins * kNfft));
    std::vector<double> sin_tab(static_cast<size_t>(bins * kNfft));
    for (int64_t bin = 0; bin < bins; ++bin) {
        for (int64_t i = 0; i < kNfft; ++i) {
            const double angle = 2.0 * kPi * static_cast<double>(bin * i) / static_cast<double>(kNfft);
            cos_tab[static_cast<size_t>(bin * kNfft + i)] = std::cos(angle);
            sin_tab[static_cast<size_t>(bin * kNfft + i)] = std::sin(angle);
        }
    }
    engine::audio::MelFilterbankConfig bank_config;
    bank_config.sample_rate = 16000;
    bank_config.n_fft = kNfft;
    bank_config.n_mels = kMels;
    bank_config.lowfreq = 0.0F;
    bank_config.highfreq = 8000.0F;
    bank_config.slaney_norm = true;
    const auto bank = engine::audio::MelFilterbank().build(bank_config);
    std::vector<float> out(static_cast<size_t>(frames * kMels), 0.0F);
    std::vector<double> frame(static_cast<size_t>(kNfft));
    std::vector<double> power(static_cast<size_t>(bins));
    for (int64_t f = 0; f < frames; ++f) {
        const float * base = padded.data() + static_cast<ptrdiff_t>(f * kHop);
        for (int64_t i = 0; i < kNfft; ++i) {
            frame[static_cast<size_t>(i)] = static_cast<double>(base[i]) * window[static_cast<size_t>(i)];
        }
        for (int64_t bin = 0; bin < bins; ++bin) {
            const double * cos_row = cos_tab.data() + static_cast<ptrdiff_t>(bin * kNfft);
            const double * sin_row = sin_tab.data() + static_cast<ptrdiff_t>(bin * kNfft);
            double re = 0.0;
            double im = 0.0;
            for (int64_t i = 0; i < kNfft; ++i) {
                re += frame[static_cast<size_t>(i)] * cos_row[i];
                im += frame[static_cast<size_t>(i)] * sin_row[i];
            }
            power[static_cast<size_t>(bin)] = re * re + im * im;
        }
        for (int64_t mel = 0; mel < kMels; ++mel) {
            double sum = 0.0;
            const float * bank_row = bank.values.data() + static_cast<ptrdiff_t>(mel * bins);
            for (int64_t bin = 0; bin < bins; ++bin) {
                sum += static_cast<double>(bank_row[bin]) * power[static_cast<size_t>(bin)];
            }
            out[static_cast<size_t>(f * kMels + mel)] = static_cast<float>(sum);
        }
    }
    return out;
}

void run_lstm_layer(
    const LoudrVoiceEncoderLayerWeights & layer,
    const std::vector<float> & sequence,
    int64_t frames,
    std::vector<float> & hidden,
    std::vector<float> & output) {
    const int64_t input_size = layer.input_size;
    const int64_t hidden_size = 256;
    std::vector<float> cell(static_cast<size_t>(hidden_size), 0.0F);
    std::vector<float> gates(static_cast<size_t>(4 * hidden_size), 0.0F);
    for (int64_t frame = 0; frame < frames; ++frame) {
        const float * x = sequence.data() + static_cast<ptrdiff_t>(frame * input_size);
        for (int64_t gate = 0; gate < 4 * hidden_size; ++gate) {
            double value = static_cast<double>(layer.bias_ih[static_cast<size_t>(gate)]) +
                static_cast<double>(layer.bias_hh[static_cast<size_t>(gate)]);
            const float * w_ih = layer.weight_ih.data() + static_cast<ptrdiff_t>(gate * input_size);
            const float * w_hh = layer.weight_hh.data() + static_cast<ptrdiff_t>(gate * hidden_size);
            for (int64_t i = 0; i < input_size; ++i) {
                value += static_cast<double>(w_ih[i]) * static_cast<double>(x[i]);
            }
            for (int64_t i = 0; i < hidden_size; ++i) {
                value += static_cast<double>(w_hh[i]) *
                    static_cast<double>(hidden[static_cast<size_t>(i)]);
            }
            gates[static_cast<size_t>(gate)] = static_cast<float>(value);
        }
        for (int64_t i = 0; i < hidden_size; ++i) {
            const float in_gate = sigmoid(gates[static_cast<size_t>(i)]);
            const float forget_gate = sigmoid(gates[static_cast<size_t>(hidden_size + i)]);
            const float cell_gate = std::tanh(gates[static_cast<size_t>(2 * hidden_size + i)]);
            const float out_gate = sigmoid(gates[static_cast<size_t>(3 * hidden_size + i)]);
            cell[static_cast<size_t>(i)] =
                forget_gate * cell[static_cast<size_t>(i)] + in_gate * cell_gate;
            hidden[static_cast<size_t>(i)] = out_gate * std::tanh(cell[static_cast<size_t>(i)]);
            output[static_cast<size_t>(frame * hidden_size + i)] = hidden[static_cast<size_t>(i)];
        }
    }
}

}  // namespace

void LoudrEnroller::validate_reference_audio(const std::vector<float> & wav, int sample_rate) {
    if (sample_rate <= 0) {
        throw std::invalid_argument("sample rate must be positive, got " + std::to_string(sample_rate));
    }
    for (float sample : wav) {
        if (!std::isfinite(sample)) {
            throw std::invalid_argument(
                std::string("the recording contains NaN or Inf samples, so no voice can be ") +
                "derived from it. Re-export the file. " + kGoodInput);
        }
    }
    const double seconds = static_cast<double>(wav.size()) / static_cast<double>(sample_rate);
    if (seconds < static_cast<double>(kMinEnrollSeconds)) {
        throw std::invalid_argument("the recording is " + std::to_string(seconds) +
            " s: too short to enroll a speaker from (minimum 1 s). " + kGoodInput);
    }
    if (seconds > static_cast<double>(kMaxEnrollSeconds)) {
        throw std::invalid_argument("the recording is " + std::to_string(seconds) +
            " s. Only the first 10 s become the voice prompt, and the whole clip shapes the "
            "speaker embedding, so a long recording enrolls something the prompt does not "
            "carry. Trim it to the best 5 to 10 seconds (at most 30 s). " + kGoodInput);
    }
    float peak = 0.0F;
    for (float sample : wav) {
        peak = std::max(peak, std::fabs(sample));
    }
    if (peak < kSilencePeak) {
        throw std::invalid_argument("the recording is silent (peak " + std::to_string(peak) +
            "); there is no voice in it to enroll. " + kGoodInput);
    }
}

LoudrEnroller::LoudrEnroller(const LoudrAssets & assets, const engine::core::ExecutionContext & execution) {
    if (assets.enrollment == nullptr) {
        throw std::runtime_error(
            "this loudR package does not carry the enrollment weights "
            "(loudr-1-enrollment.safetensors / ve.safetensors) -- reconvert the "
            "checkpoint to enable reference-audio voice cloning");
    }
    if (assets.voice_encoder == nullptr) {
        throw std::runtime_error(
            "this loudR package does not carry ve.safetensors (the utterance voice "
            "encoder) -- reconvert the checkpoint to enable reference-audio voice cloning");
    }

    modules::S3TokenizerConfig tokenizer_config;  // prefix "tokenizer", 128 mels, 1280 channels
    tokenizer_runtime_ = std::make_unique<modules::S3TokenizerRuntime>(
        execution, *assets.enrollment, tokenizer_config);

    modules::CampplusEncoderConfig speaker_config;  // 80-d features, 192-d embedding
    modules::CampplusEncoderOptions speaker_options;
    speaker_options.tensor_prefix = "speaker_encoder";
    speaker_encoder_ = std::make_unique<modules::CampplusEncoderRuntime>(
        *assets.enrollment, execution, speaker_config, speaker_options);

    voice_layers_.resize(3);
    const int64_t layer_inputs[3] = {40, 256, 256};
    for (int layer = 0; layer < 3; ++layer) {
        const std::string suffix = std::to_string(layer);
        voice_layers_[static_cast<size_t>(layer)].weight_ih =
            assets.voice_encoder->require_f32("lstm.weight_ih_l" + suffix, {1024, layer_inputs[static_cast<size_t>(layer)]});
        voice_layers_[static_cast<size_t>(layer)].weight_hh =
            assets.voice_encoder->require_f32("lstm.weight_hh_l" + suffix, {1024, 256});
        voice_layers_[static_cast<size_t>(layer)].bias_ih =
            assets.voice_encoder->require_f32("lstm.bias_ih_l" + suffix, {1024});
        voice_layers_[static_cast<size_t>(layer)].bias_hh =
            assets.voice_encoder->require_f32("lstm.bias_hh_l" + suffix, {1024});
        voice_layers_[static_cast<size_t>(layer)].input_size = layer_inputs[static_cast<size_t>(layer)];
    }
    proj_weight_ = assets.voice_encoder->require_f32("proj.weight", {256, 256});
    proj_bias_ = assets.voice_encoder->require_f32("proj.bias", {256});
}

LoudrEnrollmentResult LoudrEnroller::enroll(
    const runtime::AudioBuffer & audio,
    const std::string & name,
    bool stages) const {
    if (audio.channels != 1) {
        throw std::invalid_argument(
            "audio must be mono 1-D, got " + std::to_string(audio.channels) + " channels");
    }
    validate_reference_audio(audio.samples, audio.sample_rate);

    LoudrEnrollmentResult out;
    LoudrVoiceProfile & profile = out.profile;
    profile.name = name.empty() ? "enrolled" : name;
    profile.prompt_mel_dims = 80;

    // The resample chain: 24 kHz first, the prompt capped at 10 s, and both
    // 16 kHz paths derived from 24 kHz waveforms exactly like loudkit does.
    std::vector<float> wav24_full =
        audio.sample_rate == kSampleRate24k ? audio.samples : loudr_resample(audio.samples, audio.sample_rate, 24000);
    const size_t capped = std::min(
        static_cast<size_t>(kMaxRefSeconds * kSampleRate24k), wav24_full.size());
    std::vector<float> wav24(wav24_full.begin(), wav24_full.begin() + static_cast<ptrdiff_t>(capped));
    std::vector<float> wav16_flow = loudr_resample(wav24, 24000, 16000);
    std::vector<float> wav16_t3 = loudr_resample(wav24_full, 24000, 16000);
    if (stages) {
        out.wav24_full = std::move(wav24_full);
        out.wav24 = wav24;
        out.wav16_flow = wav16_flow;
        out.wav16_t3 = wav16_t3;
    }

    // Prompt mel: 24 kHz matcha log-mel of the capped clip.
    engine::audio::MelSpectrogramFrontendConfig matcha_config;
    matcha_config.sample_rate = kSampleRate24k;
    matcha_config.n_fft = 1920;
    matcha_config.hop_length = 480;
    matcha_config.win_length = 1920;
    matcha_config.n_mels = 80;
    matcha_config.mel_fmin = 0.0F;
    matcha_config.mel_fmax = 8000.0F;
    matcha_config.filterbank_normalization = engine::audio::MelFilterbankNormalization::Slaney;
    matcha_config.window = engine::audio::MelHannWindow::Periodic;
    matcha_config.stft_center = false;
    matcha_config.waveform_padding = engine::audio::MelWaveformPadding::Reflect;
    matcha_config.filterbank_projection = engine::audio::MelFilterbankProjection::DenseF64;
    // loudkit projects the magnitude with the epsilon inside the sqrt:
    // mag = sqrt(re^2 + im^2 + 1e-9), NOT the power.
    matcha_config.spectrum_mode = engine::audio::MelSpectrumMode::Magnitude;
    matcha_config.magnitude_epsilon = 1.0e-9F;
    matcha_config.log_floor = 1.0e-5;
    matcha_config.value_transform = engine::audio::MelValueTransform::Ln;
    matcha_config.layout = engine::audio::MelOutputLayout::FeatureMajor;
    matcha_config.resample_mode = engine::audio::MelResampleMode::RequireMatch;
    matcha_config.require_mono = true;
    const auto matcha = engine::audio::get_cached_mel_spectrogram_frontend(matcha_config)
                            ->extract_mono(wav24)
                            .values;
    const int64_t matcha_frames =
        matcha.empty() ? 0 : static_cast<int64_t>(matcha.size()) / 80;

    // Prompt tokens: S3 FSQ codes of the capped clip at 16 kHz, aligned with
    // the mel at exactly two frames per token.
    const runtime::AudioBuffer flow_audio{16000, 1, wav16_flow};
    const auto prompt_tokenized = tokenizer_runtime_->tokenize(flow_audio);
    const int64_t token_limit = matcha_frames / kTokenMelRatio;
    const int64_t n_tok = std::min<int64_t>(prompt_tokenized.token_count, token_limit);
    profile.prompt_tokens.assign(
        prompt_tokenized.tokens.begin(),
        prompt_tokenized.tokens.begin() + static_cast<ptrdiff_t>(n_tok));

    // The profile stores the prompt mel row-major [frames * dims]; loudkit
    // ships [mel_dim, frames], so transpose the retained region.
    const int64_t mel_frames = kTokenMelRatio * n_tok;
    profile.prompt_mel.assign(static_cast<size_t>(mel_frames * 80), 0.0F);
    for (int64_t bin = 0; bin < 80; ++bin) {
        for (int64_t frame = 0; frame < mel_frames; ++frame) {
            profile.prompt_mel[static_cast<size_t>(frame * 80 + bin)] =
                matcha[static_cast<size_t>(bin * matcha_frames + frame)];
        }
    }
    profile.prompt_mel_frames = mel_frames;
    if (stages) {
        out.matcha_mel = matcha;
        out.matcha_mel_frames = matcha_frames;
    }

    // CAM++ 192-d flow embedding of the capped clip at 16 kHz.
    const auto fbank = engine::audio::ReferenceAudioFrontend::campplus_fbank_16k(wav16_flow);
    const auto xvector = speaker_encoder_->embed_from_features(fbank.values, fbank.frames, fbank.feature_dim);
    profile.flow_embedding = std::move(xvector.embedding);
    if (stages) {
        out.kaldi_fbank = std::move(fbank.values);
        out.kaldi_fbank_frames = fbank.frames;
    }

    // T3 conditioning prompt: the first 6 s of the FULL clip at 16 kHz,
    // capped at 150 tokens.
    const size_t cond_samples =
        std::min(static_cast<size_t>(kCondPromptSeconds * kSampleRate16k), wav16_t3.size());
    const runtime::AudioBuffer cond_audio{16000, 1, std::vector<float>(wav16_t3.begin(), wav16_t3.begin() + static_cast<ptrdiff_t>(cond_samples))};
    const auto cond_tokenized = tokenizer_runtime_->tokenize(cond_audio, kCondPromptTokens);
    profile.cond_prompt_tokens.assign(cond_tokenized.tokens.begin(), cond_tokenized.tokens.end());

    // Utterance speaker embedding: the whole clip at 16 kHz through the RTC
    // voice encoder (librosa trim -> 40-mel -> 160-frame partials at stride
    // 77 -> 3x256 LSTM -> ReLU(proj) -> per-partial L2 -> mean -> L2).
    std::vector<float> trimmed = librosa_trim(wav16_t3, 20.0F);
    if (stages) {
        out.voiceenc_trimmed = trimmed;
    }
    std::vector<float> embed(static_cast<size_t>(256), 0.0F);
    if (!trimmed.empty()) {
        const auto ve_mel = voice_encoder_power_mel(trimmed);
        const int64_t ve_frames = ve_mel.empty() ? 0 : static_cast<int64_t>(ve_mel.size()) / 40;
        if (stages) {
            out.voiceenc_mel = ve_mel;
            out.voiceenc_mel_frames = ve_frames;
        }

        constexpr int64_t partial_frames = 160;
        constexpr double partial_rate = 1.3;
        constexpr double min_coverage = 0.8;
        const int64_t step = static_cast<int64_t>(
            std::llround((static_cast<double>(16000) / partial_rate) / static_cast<double>(partial_frames)));
        const int64_t numerator = std::max<int64_t>(ve_frames - partial_frames + step, 0);
        int64_t n_wins = step > 0 ? numerator / step : 0;
        const int64_t remainder = step > 0 ? numerator % step : 0;
        const double coverage =
            static_cast<double>(remainder + (partial_frames - step)) / static_cast<double>(partial_frames);
        if (n_wins == 0 || coverage >= min_coverage) {
            ++n_wins;
        }
        std::vector<float> hidden(256, 0.0F);
        std::vector<float> layer_out(static_cast<size_t>(partial_frames * 256), 0.0F);
        std::vector<float> partial_mel(static_cast<size_t>(partial_frames * 40), 0.0F);
        std::vector<float> per_partial(static_cast<size_t>(n_wins * 256), 0.0F);
        for (int64_t win = 0; win < n_wins; ++win) {
            const int64_t start = win * step;
            for (int64_t frame = 0; frame < partial_frames; ++frame) {
                const int64_t source_frame = start + frame;
                if (source_frame < ve_frames) {
                    std::copy_n(
                        ve_mel.data() + static_cast<ptrdiff_t>(source_frame * 40),
                        40,
                        partial_mel.data() + static_cast<ptrdiff_t>(frame * 40));
                } else {
                    std::fill(partial_mel.begin() + static_cast<ptrdiff_t>(frame * 40),
                              partial_mel.begin() + static_cast<ptrdiff_t>((frame + 1) * 40), 0.0F);
                }
            }
            // torch resets the hidden state at every layer, not just at the
            // start of the partial.
            hidden.assign(256, 0.0F);
            run_lstm_layer(voice_layers_[0], partial_mel, partial_frames, hidden, layer_out);
            hidden.assign(256, 0.0F);
            run_lstm_layer(voice_layers_[1], layer_out, partial_frames, hidden, layer_out);
            hidden.assign(256, 0.0F);
            run_lstm_layer(voice_layers_[2], layer_out, partial_frames, hidden, layer_out);
            // ReLU(proj(h)) then per-partial L2 norm.
            std::vector<float> raw(256, 0.0F);
            for (int out_i = 0; out_i < 256; ++out_i) {
                double value = static_cast<double>(proj_bias_[static_cast<size_t>(out_i)]);
                const float * row = proj_weight_.data() + static_cast<ptrdiff_t>(out_i * 256);
                for (int in_i = 0; in_i < 256; ++in_i) {
                    value += static_cast<double>(row[in_i]) * static_cast<double>(hidden[static_cast<size_t>(in_i)]);
                }
                raw[static_cast<size_t>(out_i)] = value < 0.0 ? 0.0F : static_cast<float>(value);
            }
            const auto normalized = l2_normalize(raw);
            std::copy(normalized.begin(), normalized.end(), per_partial.begin() + static_cast<ptrdiff_t>(win * 256));
        }
        for (int64_t i = 0; i < 256; ++i) {
            double sum = 0.0;
            for (int64_t win = 0; win < n_wins; ++win) {
                sum += static_cast<double>(per_partial[static_cast<size_t>(win * 256 + i)]);
            }
            embed[static_cast<size_t>(i)] = static_cast<float>(sum / static_cast<double>(n_wins));
        }
        embed = l2_normalize(embed);
    }
    profile.speaker_embedding = std::move(embed);

    return out;
}

}  // namespace engine::community_models::loudr