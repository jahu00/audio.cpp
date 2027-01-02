// Standalone harness for the loudr postprocess (inspect/retry/trim detectors)
// and sampler eos_peak ports: runs the same cases through the C++
// implementation that tests/loudr drive through loudkit's Python, so the two
// outputs can be diffed case by case. Driven by
// tests/loudr/loudr_postprocess_compare.py against
// loudkit/tests/data/conformance/postprocess.json (+ vectors.json eos_peak).
//
//   loudr_postprocess --cases cases.json --out results.json
//
// cases.json is an array of {kind, ...}; kinds:
//   ceiling     {text_tokens, window, config?}                -> int
//   filler      {tokens, index, silence, config?}             -> bool
//   loop        {tokens, silence, config?}                    -> [cut|-1, resumed] | null
//   stall       {tokens, hit_ceiling, silence, config?}       -> bool
//   desperation {tokens, text_tokens, min_tokens, eos_peak_at,
//                silence, peak_allowed?, config?}             -> cut|-1
//   ended_tail  {tokens, silence, is_terminal?, config?}      -> cut|-1
//   echo        {token_count, eos_peak_at, eos_peak_prob, min_tokens,
//                is_terminal, hit_ceiling, config?}           -> cut|-1
//   inspect     {tokens, text_tokens, min_tokens, eos_peak_at, eos_peak_prob,
//                ended, is_terminal, hit_ceiling, silence, config?}
//                                                            -> {keep, reason, suspect}
//   eos_peak    {seed, stop_token, eos_floor, config, steps,
//                logits: {seed, stream, scale, offset, vocab}} -> {at, prob}
//
// "config" is an object of LoudrPostprocessConfig overrides applied over the
// shipped defaults (the fixture's config block plus any section overrides).

#include "engine/framework/io/json.h"
#include "components/loudr_postprocess.h"
#include "components/loudr_sampler.h"

#include <cstdio>
#include <fstream>
#include <sstream>

using namespace engine::community_models::loudr::components;

namespace {

const engine::io::json::Value * require_obj(const engine::io::json::Value & value, const char * what) {
    if (!value.is_object()) {
        throw std::runtime_error(std::string(what) + " is not an object");
    }
    return &value;
}

int64_t get_i64(const engine::io::json::Value & object, const char * key, int64_t fallback = 0) {
    const auto * v = object.find(key);
    return (v != nullptr && v->is_number()) ? v->as_i64() : fallback;
}

double get_f64(const engine::io::json::Value & object, const char * key, double fallback = 0.0) {
    const auto * v = object.find(key);
    return (v != nullptr && v->is_number()) ? v->as_number() : fallback;
}

bool get_bool(const engine::io::json::Value & object, const char * key, bool fallback = false) {
    const auto * v = object.find(key);
    if (v == nullptr) {
        return fallback;
    }
    if (v->is_bool()) {
        return v->as_bool();
    }
    return v->is_number() ? v->as_i64() != 0 : fallback;
}

std::vector<int32_t> get_ids(const engine::io::json::Value & object, const char * key) {
    std::vector<int32_t> ids;
    const auto * v = object.find(key);
    if (v != nullptr) {
        for (const auto & item : v->as_array()) {
            ids.push_back(static_cast<int32_t>(item.as_i64()));
        }
    }
    return ids;
}

std::string get_string(const engine::io::json::Value & object, const char * key,
                       const std::string & fallback) {
    const auto * v = object.find(key);
    return (v != nullptr && v->is_string()) ? v->as_string() : fallback;
}

LoudrPostprocessConfig get_config(const engine::io::json::Value & case_object) {
    LoudrPostprocessConfig config;  // the shipped dataclass defaults
    const auto * overrides = case_object.find("config");
    if (overrides == nullptr || !overrides->is_object()) {
        return config;
    }
    const auto & o = *overrides;
    auto set_f = [&o](const char * key, double & target) {
        const auto * v = o.find(key);
        if (v != nullptr && v->is_number()) {
            target = v->as_number();
        }
    };
    auto set_i = [&o](const char * key, int64_t & target) {
        const auto * v = o.find(key);
        if (v != nullptr && v->is_number()) {
            target = v->as_i64();
        }
    };
    config.mode = get_string(o, "mode", config.mode);
    set_f("ceiling_speech_per_text_token", config.ceiling_speech_per_text_token);
    set_i("ceiling_slack_tokens", config.ceiling_slack_tokens);
    set_f("trailing_filler_threshold", config.trailing_filler_threshold);
    set_i("trailing_silence_run_tokens", config.trailing_silence_run_tokens);
    set_f("desperation_band_ratio", config.desperation_band_ratio);
    set_i("desperation_band_floor", config.desperation_band_floor);
    set_f("filler_min_eos_probability", config.filler_min_eos_probability);
    set_f("desperation_speech_per_text_token", config.desperation_speech_per_text_token);
    set_i("desperation_min_text_tokens", config.desperation_min_text_tokens);
    set_f("desperation_min_keep_per_text_token", config.desperation_min_keep_per_text_token);
    set_i("ended_tail_silence_run", config.ended_tail_silence_run);
    set_i("ended_tail_blip_max", config.ended_tail_blip_max);
    set_i("ended_tail_word_max", config.ended_tail_word_max);
    set_i("filler_max_speech_after_run", config.filler_max_speech_after_run);
    set_i("ended_tail_keep", config.ended_tail_keep);
    set_f("echo_strong_eos_probability", config.echo_strong_eos_probability);
    set_i("echo_strong_max_tail", config.echo_strong_max_tail);
    set_i("echo_strong_min_position_pct", config.echo_strong_min_position_pct);
    set_f("echo_weak_eos_probability", config.echo_weak_eos_probability);
    set_i("echo_weak_max_tail", config.echo_weak_max_tail);
    set_i("echo_weak_min_position_pct", config.echo_weak_min_position_pct);
    set_i("retry_max_attempts", config.retry_max_attempts);
    set_f("pacing_tolerance", config.pacing_tolerance);
    set_i("repetition_max_period", config.repetition_max_period);
    set_i("repetition_min_cycles", config.repetition_min_cycles);
    set_i("dropout_min_tokens", config.dropout_min_tokens);
    set_i("stall_run_tokens", config.stall_run_tokens);
    set_i("repetition_min_span", config.repetition_min_span);
    config.silence_render_ids = get_ids(o, "silence_render_ids");
    config.quiet_render_ids = get_ids(o, "quiet_render_ids");
    config.repetition_resume = get_string(o, "repetition_resume", config.repetition_resume);
    config.repetition_silence = get_string(o, "repetition_silence", config.repetition_silence);
    return config;
}

std::string json_escape(const std::string & s) {
    std::string out;
    for (const char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            default: out.push_back(c);
        }
    }
    return out;
}

}  // namespace

int main(int argc, char ** argv) {
    std::string cases_path;
    std::string out_path;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--cases" && i + 1 < argc) {
            cases_path = argv[++i];
        } else if (arg == "--out" && i + 1 < argc) {
            out_path = argv[++i];
        } else {
            std::fprintf(stderr, "usage: loudr_postprocess --cases F --out F\n");
            return 2;
        }
    }
    if (cases_path.empty() || out_path.empty()) {
        std::fprintf(stderr, "usage: loudr_postprocess --cases F --out F\n");
        return 2;
    }

    try {
        const auto cases = engine::io::json::parse_file(cases_path);
        std::ostringstream out;
        out << "[\n";
        bool first = true;
        for (const auto & case_value : cases.as_array()) {
            const auto & case_object = *require_obj(case_value, "case");
            const std::string kind = get_string(case_object, "kind", "");
            std::string result;
            if (kind == "ceiling") {
                const auto config = get_config(case_object);
                result = std::to_string(loudr_ceiling_for(
                    get_i64(case_object, "text_tokens"), config, get_i64(case_object, "window")));
            } else if (kind == "filler") {
                const auto config = get_config(case_object);
                const auto tokens = get_ids(case_object, "tokens");
                const auto silence = get_ids(case_object, "silence");
                result = loudr_is_trailing_filler(
                             tokens, get_i64(case_object, "index"), silence, config)
                             ? "true"
                             : "false";
            } else if (kind == "loop") {
                const auto config = get_config(case_object);
                const auto tokens = get_ids(case_object, "tokens");
                const auto silence = get_ids(case_object, "silence");
                const auto found = loudr_loop_candidate(tokens, silence, config);
                result = found.has_value()
                             ? ("[" + std::to_string(found->first) + ", " +
                                (found->second ? "true" : "false") + "]")
                             : "null";
            } else if (kind == "stall") {
                const auto config = get_config(case_object);
                const auto tokens = get_ids(case_object, "tokens");
                const auto silence = get_ids(case_object, "silence");
                result = loudr_is_stalled(
                             tokens, get_bool(case_object, "hit_ceiling"), silence, config)
                             ? "true"
                             : "false";
            } else if (kind == "desperation") {
                const auto config = get_config(case_object);
                const auto tokens = get_ids(case_object, "tokens");
                const auto silence = get_ids(case_object, "silence");
                const auto cut = loudr_desperation_cut(
                    tokens,
                    get_i64(case_object, "text_tokens"),
                    get_i64(case_object, "min_tokens"),
                    get_i64(case_object, "eos_peak_at", -1),
                    silence,
                    config,
                    get_bool(case_object, "peak_allowed", true));
                result = cut.has_value() ? std::to_string(*cut) : "-1";
            } else if (kind == "ended_tail") {
                const auto config = get_config(case_object);
                const auto tokens = get_ids(case_object, "tokens");
                const auto silence = get_ids(case_object, "silence");
                const auto cut = loudr_ended_tail_trim(
                    tokens, silence, config, get_bool(case_object, "is_terminal"));
                result = cut.has_value() ? std::to_string(*cut) : "-1";
            } else if (kind == "echo") {
                const auto config = get_config(case_object);
                const auto cut = loudr_terminal_echo_cut(
                    get_i64(case_object, "token_count"),
                    get_i64(case_object, "eos_peak_at", -1),
                    get_f64(case_object, "eos_peak_prob"),
                    get_i64(case_object, "min_tokens"),
                    get_bool(case_object, "is_terminal"),
                    get_bool(case_object, "hit_ceiling"),
                    config);
                result = cut.has_value() ? std::to_string(*cut) : "-1";
            } else if (kind == "inspect") {
                const auto config = get_config(case_object);
                const auto tokens = get_ids(case_object, "tokens");
                const auto silence = get_ids(case_object, "silence");
                LoudrInspectArgs args;
                args.text_token_count = get_i64(case_object, "text_tokens");
                args.min_tokens = get_i64(case_object, "min_tokens");
                args.eos_peak_at = get_i64(case_object, "eos_peak_at", -1);
                args.eos_peak_prob = get_f64(case_object, "eos_peak_prob");
                args.ended = get_bool(case_object, "ended");
                args.is_terminal = get_bool(case_object, "is_terminal");
                args.hit_ceiling = get_bool(case_object, "hit_ceiling");
                args.silence = &silence;
                const auto verdict = loudr_inspect(tokens, args, config);
                result = "{\"keep\": " + std::to_string(verdict.keep) +
                         ", \"reason\": \"" + json_escape(verdict.reason) +
                         "\", \"suspect\": " + (verdict.suspect ? "true" : "false") + "}";
            } else if (kind == "eos_peak") {
                // One decode's worth of draws; the running eos_peak is the
                // verdict (loudkit vectors.json eos_peak cases).
                const auto & recipe = *require_obj(*case_object.find("logits"), "logits");
                const int64_t vocab = get_i64(recipe, "vocab");
                const int64_t steps = get_i64(case_object, "steps", get_i64(recipe, "steps"));
                LoudrSamplingParams params;
                const auto * config = case_object.find("config");
                if (config != nullptr && config->is_object()) {
                    params.temperature =
                        get_f64(*config, "temperature", params.temperature);
                    params.repetition_penalty =
                        get_f64(*config, "repetition_penalty", params.repetition_penalty);
                    params.min_p = get_f64(*config, "min_p", params.min_p);
                    params.silence_token_ids = get_ids(*config, "silence_token_ids");
                }
                params.stop_token = static_cast<int32_t>(get_i64(case_object, "stop_token", -1));
                params.eos_floor = get_i64(case_object, "eos_floor");
                params.seed = static_cast<uint64_t>(get_i64(case_object, "seed"));

                int64_t peak_at = -1;
                double peak_prob = 0.0;
                std::vector<int32_t> generated;
                std::vector<float> logits(static_cast<size_t>(vocab), 0.0f);
                const double scale = get_f64(recipe, "scale", 1.0);
                const double offset = get_f64(recipe, "offset", 0.0);
                const uint64_t logits_seed = static_cast<uint64_t>(get_i64(recipe, "seed"));
                const uint32_t logits_stream =
                    static_cast<uint32_t>(get_i64(recipe, "stream"));
                for (int64_t step = 0; step < steps; ++step) {
                    const std::vector<double> row =
                        loudr_uniforms_row(logits_seed, logits_stream, step, vocab);
                    for (int64_t i = 0; i < vocab; ++i) {
                        logits[static_cast<size_t>(i)] = static_cast<float>(
                            row[static_cast<size_t>(i)] * scale + offset);
                    }
                    LoudrEosObservation observation;
                    const int32_t drawn = loudr_sample(
                        logits, generated, params, params.stop_token >= 0 ? &observation : nullptr);
                    if (observation.observed && observation.prob > peak_prob) {
                        peak_prob = observation.prob;
                        peak_at = observation.step;
                    }
                    generated.push_back(drawn);
                }
                char buffer[128];
                std::snprintf(buffer, sizeof(buffer), "{\"at\": %lld, \"prob\": %.17g}",
                              static_cast<long long>(peak_at), peak_prob);
                result = buffer;
            } else {
                throw std::runtime_error("unknown case kind: " + kind);
            }
            if (!first) {
                out << ",\n";
            }
            first = false;
            out << "  " << result;
        }
        out << "\n]\n";

        std::ofstream handle(out_path, std::ios::binary);
        if (!handle) {
            throw std::runtime_error("cannot write " + out_path);
        }
        handle << out.str();
        std::fprintf(stderr, "wrote %zu results\n", cases.as_array().size());
        return 0;
    } catch (const std::exception & error) {
        std::fprintf(stderr, "loudr_postprocess failed: %s\n", error.what());
        return 1;
    }
}