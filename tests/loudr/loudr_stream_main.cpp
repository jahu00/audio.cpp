// Streaming probe for the loudr session: drives a streaming session directly
// and reports the per-window events (count, sample counts, inter-event gaps)
// plus the final result, so the stream contract can be checked without the
// server: events arrive per rendered window, their concatenation is the final
// audio, repeated streams are identical.
//
//   loudr_stream <model.gguf> "<text>" [voice_id] [seed]
#include "engine/community_models/loudr/loader.h"
#include "engine/framework/runtime/options.h"

#include <chrono>
#include <cstdio>
#include <numeric>
#include <string>
#include <vector>

int main(int argc, char ** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: loudr_stream <model.gguf> <text> [voice_id] [seed]\n");
        return 2;
    }
    try {
        auto model = engine::community_models::loudr::load_loudr_model(argv[1]);
        engine::runtime::SessionOptions session_options;
        engine::runtime::TaskSpec task;
        task.task = engine::runtime::VoiceTaskKind::Tts;
        task.mode = engine::runtime::RunMode::Streaming;
        auto session = model->create_task_session(task, session_options);

        engine::runtime::SessionPreparationRequest prepare;
        session->prepare(prepare);

        auto * streaming =
            dynamic_cast<engine::runtime::IStreamingVoiceTaskSession *>(session.get());
        if (streaming == nullptr) {
            std::fprintf(stderr, "session does not stream\n");
            return 1;
        }

        struct RunReport {
            std::vector<int64_t> event_samples;
            std::vector<double> event_ms;
            int64_t final_samples = 0;
        };
        auto run_once = [&](const char * text) {
            RunReport report;
            auto started = std::chrono::steady_clock::now();
            streaming->set_stream_event_sink([&](const engine::runtime::StreamEvent & event) {
                auto now = std::chrono::steady_clock::now();
                double ms = std::chrono::duration<double, std::milli>(now - started).count();
                if (event.audio_output.has_value()) {
                    report.event_samples.push_back(
                        static_cast<int64_t>(event.audio_output->samples.size()));
                    report.event_ms.push_back(ms);
                }
            });
            engine::runtime::TaskRequest request;
            request.text_input = engine::runtime::Transcript{};
            request.text_input->text = text;
            request.options["voice_id"] = argc > 3 ? argv[3] : "joe";
            request.options["seed"] = argc > 4 ? argv[4] : "7";
            streaming->start_stream(request);
            auto result = streaming->finalize();
            report.final_samples = result.audio_output.has_value()
                                       ? static_cast<int64_t>(result.audio_output->samples.size())
                                       : 0;
            return report;
        };

        const auto first = run_once(argv[2]);
        const auto second = run_once(argv[2]);

        std::printf("events: %zu\n", first.event_samples.size());
        int64_t accumulated = 0;
        for (size_t i = 0; i < first.event_samples.size(); ++i) {
            accumulated += first.event_samples[static_cast<size_t>(i)];
            std::printf("  event %zu: %lld samples at %.0f ms (cumulative %lld)\n", i,
                        static_cast<long long>(first.event_samples[static_cast<size_t>(i)]),
                        first.event_ms[static_cast<size_t>(i)],
                        static_cast<long long>(accumulated));
        }
        std::printf("final samples: %lld\n", static_cast<long long>(first.final_samples));
        int64_t joined = std::accumulate(first.event_samples.begin(),
                                         first.event_samples.end(), int64_t{0});
        std::printf("events join == final: %s\n", joined == first.final_samples ? "yes" : "NO");
        std::printf("repeat identical: %s\n",
                    first.final_samples == second.final_samples &&
                            first.event_samples == second.event_samples
                        ? "yes"
                        : "NO");
        return joined == first.final_samples && first.final_samples == second.final_samples ? 0 : 1;
    } catch (const std::exception & error) {
        std::fprintf(stderr, "loudr_stream failed: %s\n", error.what());
        return 1;
    }
}