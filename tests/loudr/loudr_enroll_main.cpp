// loudR enrollment parity probe: enrolls loudkit's committed enrollment
// fixture clip (tests/loudr/fixtures/enrollment, vendored from loudkit 0.2.0)
// and compares every stage of audio.cpp's enrollment against the fixture --
// resampled waveforms, the three frontends, the FSQ token rows, and both
// embeddings. The fixture is loudkit's own parity spec; tokens must match
// exactly, float stages report max abs / rel deviations.
//
//   loudr_enroll <model.gguf> [fixture_dir]
#include "engine/community_models/loudr/loudr_enroll.h"
#include "engine/community_models/loudr/loader.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace {

std::vector<float> read_f32(const std::filesystem::path & path) {
    std::ifstream file(path, std::ios::binary);
    if (!file) {
        throw std::runtime_error("cannot read " + path.string());
    }
    std::vector<float> values(
        static_cast<size_t>(std::filesystem::file_size(path) / sizeof(float)));
    file.read(reinterpret_cast<char *>(values.data()),
              static_cast<std::streamsize>(values.size() * sizeof(float)));
    return values;
}

std::vector<int64_t> read_i64(const std::filesystem::path & path) {
    std::ifstream file(path, std::ios::binary);
    if (!file) {
        throw std::runtime_error("cannot read " + path.string());
    }
    std::vector<int64_t> values(
        static_cast<size_t>(std::filesystem::file_size(path) / sizeof(int64_t)));
    file.read(reinterpret_cast<char *>(values.data()),
              static_cast<std::streamsize>(values.size() * sizeof(int64_t)));
    return values;
}

struct WaveReport {
    size_t expected = 0;
    size_t got = 0;
    double max_abs = 0.0;
    size_t exact = 0;
};

WaveReport compare_wave(const std::vector<float> & expected, const std::vector<float> & got) {
    WaveReport report;
    report.expected = expected.size();
    report.got = got.size();
    const size_t n = std::min(expected.size(), got.size());
    for (size_t i = 0; i < n; ++i) {
        const double diff = std::fabs(static_cast<double>(expected[i]) - static_cast<double>(got[i]));
        report.max_abs = std::max(report.max_abs, diff);
        report.exact += expected[i] == got[i] ? 1 : 0;
    }
    return report;
}

bool g_failed = false;

void expect_exact(const char * name, const std::vector<int64_t> & expected,
                  const std::vector<int32_t> & got) {
    if (expected.size() != got.size()) {
        std::printf("FAIL %-22s length %zu != %zu\n", name, expected.size(), got.size());
        g_failed = true;
        return;
    }
    size_t mismatches = 0;
    int64_t first_expected = 0;
    int64_t first_got = 0;
    for (size_t i = 0; i < expected.size(); ++i) {
        if (expected[i] != got[i]) {
            ++mismatches;
            if (mismatches == 1) {
                first_expected = expected[i];
                first_got = got[i];
            }
        }
    }
    if (mismatches != 0) {
        std::printf("FAIL %-22s %zu/%zu token mismatches (first: %lld != %lld)\n", name,
                    mismatches, expected.size(), static_cast<long long>(first_expected),
                    static_cast<long long>(first_got));
        g_failed = true;
        return;
    }
    std::printf("ok   %-22s %zu tokens exact\n", name, expected.size());
}

void expect_wave(const char * name, const std::vector<float> & expected,
                 const std::vector<float> & got, double max_abs_bound) {
    const auto report = compare_wave(expected, got);
    const bool length_ok = report.expected == report.got;
    const bool tolerance_ok = report.max_abs <= max_abs_bound;
    std::printf("%s %-22s n=%zu%s/%zu max_abs=%.3e exact=%.2f%%\n",
                length_ok && tolerance_ok ? "ok  " : "FAIL", name, report.got,
                length_ok ? "" : "EXPECTED ", report.expected, report.max_abs,
                report.got == 0 ? 0.0 : 100.0 * static_cast<double>(report.exact) /
                    static_cast<double>(report.got));
    g_failed = g_failed || !length_ok || !tolerance_ok;
}

void expect_embedding(const char * name, const std::vector<float> & expected,
                      const std::vector<float> & got, double max_abs_bound) {
    expect_wave(name, expected, got, max_abs_bound);
}

}  // namespace

int main(int argc, char ** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: loudr_enroll <model.gguf> [fixture_dir]\n");
        return 2;
    }
    const std::filesystem::path fixture = argc > 2
        ? std::filesystem::path(argv[2])
        : std::filesystem::path("tests/loudr/fixtures/enrollment");
    try {
        auto assets = engine::community_models::loudr::load_loudr_assets(argv[1]);
        if (assets->enrollment == nullptr || assets->voice_encoder == nullptr) {
            std::fprintf(stderr, "package carries no enrollment weights\n");
            return 1;
        }
        engine::runtime::SessionOptions session_options;
        engine::core::ExecutionContext execution(session_options.backend);
        engine::community_models::loudr::LoudrEnroller enroller(*assets, execution);

        const auto ref = read_f32(fixture / "ref_audio.f32");
        engine::runtime::AudioBuffer audio{24000, 1, ref};
        const auto result = enroller.enroll(audio, "en_reader1", /*stages=*/true);

        std::printf("fixture: %s\n", fixture.string());
        std::printf("profile: prompt_tokens=%zu cond_prompt_tokens=%zu "
                    "prompt_mel=%lldx%lld flow=%zu speaker=%zu\n",
                    result.profile.prompt_tokens.size(), result.profile.cond_prompt_tokens.size(),
                    static_cast<long long>(result.profile.prompt_mel_frames),
                    static_cast<long long>(result.profile.prompt_mel_dims),
                    result.profile.flow_embedding.size(), result.profile.speaker_embedding.size());

        // Resampled waveforms: same sinc-hann law as the reference, so these
        // should be bit-close; allow one float ulp of drift on 24k->16k.
        expect_wave("wav16_flow", read_f32(fixture / "wav16_flow.f32"), result.wav16_flow, 2.0e-6);
        expect_wave("wav16_t3", read_f32(fixture / "wav16_t3.f32"), result.wav16_t3, 2.0e-6);

        // S3 tokenizer mel (the free frontend the tokenizer runtime binds):
        // prompt clip (10 s) and the cond clip (first 6 s).
        {
            const engine::runtime::AudioBuffer flow{16000, 1, result.wav16_flow};
            const auto mel = engine::modules::s3_log_mel(flow, 128);
            expect_wave("tokenizer_mel", read_f32(fixture / "tokenizer_mel.f32"), mel.values,
                        2.0e-4);
            const engine::runtime::AudioBuffer cond{
                16000, 1,
                std::vector<float>(result.wav16_t3.begin(),
                                   result.wav16_t3.begin() + 6 * 16000)};
            const auto cond_mel = engine::modules::s3_log_mel(cond, 128);
            expect_wave("tokenizer_mel_cond", read_f32(fixture / "tokenizer_mel_cond.f32"),
                        cond_mel.values, 2.0e-4);
        }

        // Frontends.
        expect_wave("matcha_mel", read_f32(fixture / "matcha_mel.f32"), result.matcha_mel, 2.0e-3);
        expect_wave("kaldi_fbank", read_f32(fixture / "kaldi_fbank.f32"), result.kaldi_fbank, 2.0e-3);
        expect_wave("voiceenc_trimmed", read_f32(fixture / "voiceenc_trimmed.f32"),
                    result.voiceenc_trimmed, 0.0);
        expect_wave("voiceenc_mel", read_f32(fixture / "voiceenc_mel.f32"), result.voiceenc_mel,
                    2.0e-4);
        if (std::getenv("LOUDR_ENROLL_DUMP_VE_MEL") != nullptr) {
            std::ofstream dump(std::getenv("LOUDR_ENROLL_DUMP_VE_MEL"), std::ios::binary);
            dump.write(reinterpret_cast<const char *>(result.voiceenc_mel.data()),
                       static_cast<std::streamsize>(result.voiceenc_mel.size() * sizeof(float)));
        }

        // FSQ tokens: discrete codes, must match exactly.
        expect_exact("prompt_tokens", read_i64(fixture / "prompt_tokens.i64"),
                     result.profile.prompt_tokens);
        expect_exact("cond_prompt_tokens", read_i64(fixture / "cond_prompt_tokens.i64"),
                     result.profile.cond_prompt_tokens);

        // Embeddings.
        expect_embedding("flow_embedding", read_f32(fixture / "flow_embedding.f32"),
                         result.profile.flow_embedding, 2.0e-4);
        // The exact-f64-DFT mel lands within the reference's own f32 storage
        // noise, and the LSTM runs its matmuls in double, so the embedding
        // matches to float rounding.
        expect_embedding("speaker_embedding", read_f32(fixture / "speaker_embedding.f32"),
                         result.profile.speaker_embedding, 2.0e-6);

        if (g_failed) {
            std::printf("ENROLL PARITY: FAIL\n");
            return 1;
        }
        std::printf("ENROLL PARITY: PASS\n");
        return 0;
    } catch (const std::exception & error) {
        std::fprintf(stderr, "error: %s\n", error.what());
        return 1;
    }
}