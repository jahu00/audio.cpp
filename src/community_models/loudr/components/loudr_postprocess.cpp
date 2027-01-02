// Port of loudkit's postprocess.py -- see the header. Line-for-line faithful:
// the precedence order, the integer vs float comparisons, the fixed-order
// accumulations and the boundary exclusivity (`<`, not `<=`) are all part of
// the law the reference's conformance fixture pins.

#include "loudr_postprocess.h"

#include <algorithm>
#include <cmath>
#include <unordered_set>

namespace engine::community_models::loudr::components {

namespace {

// _EARLIEST_CUT_TOKENS: no tail rule cuts earlier than this, whatever the
// floor allows.
constexpr int64_t kEarliestCutTokens = 10;

int64_t earliest_cut(int64_t min_tokens) {
    return std::max(min_tokens, kEarliestCutTokens);
}

std::vector<char> silence_flags(
    const std::vector<int32_t> & tokens, const std::vector<int32_t> & silence) {
    const std::unordered_set<int32_t> ids(silence.begin(), silence.end());
    std::vector<char> flags(tokens.size(), 0);
    for (size_t i = 0; i < tokens.size(); ++i) {
        flags[i] = ids.count(tokens[i]) != 0 ? 1 : 0;
    }
    return flags;
}

std::unordered_set<int32_t> union_ids(
    const std::vector<int32_t> & first,
    const std::vector<int32_t> & second,
    const std::vector<int32_t> & third) {
    std::unordered_set<int32_t> ids(first.begin(), first.end());
    ids.insert(second.begin(), second.end());
    ids.insert(third.begin(), third.end());
    return ids;
}

}  // namespace

int64_t loudr_ceiling_for(
    int64_t text_token_count, const LoudrPostprocessConfig & config, int64_t window) {
    const int64_t proportional =
        static_cast<int64_t>(static_cast<double>(text_token_count) * config.ceiling_speech_per_text_token);
    return std::min(window, proportional + config.ceiling_slack_tokens);
}

bool loudr_is_trailing_filler(
    const std::vector<int32_t> & tokens,
    int64_t index,
    const std::vector<int32_t> & silence,
    const LoudrPostprocessConfig & config) {
    if (index < 0 || index >= static_cast<int64_t>(tokens.size())) {
        return false;
    }
    const std::vector<int32_t> tail(tokens.begin() + static_cast<ptrdiff_t>(index), tokens.end());
    const std::vector<char> flags = silence_flags(tail, silence);
    const int64_t length = static_cast<int64_t>(flags.size());

    int64_t silent = 0;
    int64_t run = 0;
    int64_t longest_run = 0;
    for (const char is_silent : flags) {
        if (is_silent) {
            ++silent;
            ++run;
            longest_run = std::max(longest_run, run);
        } else {
            run = 0;
        }
    }
    if (length > 0 &&
        static_cast<double>(silent) / static_cast<double>(length) >= config.trailing_filler_threshold) {
        return true;
    }
    if (longest_run < config.trailing_silence_run_tokens) {
        return false;
    }

    // Collect qualifying runs; every gap of speech between them (and after the
    // last) must be a stray word or less.
    std::vector<std::pair<int64_t, int64_t>> runs;  // (start, end)
    int64_t scan_run = 0;
    int64_t scan_start = 0;
    for (int64_t i = 0; i < length; ++i) {
        if (flags[static_cast<size_t>(i)]) {
            if (scan_run == 0) {
                scan_start = i;
            }
            ++scan_run;
            if (scan_run == config.trailing_silence_run_tokens) {
                runs.emplace_back(scan_start, i + 1);
            }
        } else {
            scan_run = 0;
        }
    }
    if (runs.empty()) {
        return false;
    }
    if (runs.front().first > config.filler_max_speech_after_run) {
        return false;
    }
    const int64_t speech_after_run = length - runs.back().second;
    if (speech_after_run > config.filler_max_speech_after_run) {
        return false;
    }
    for (size_t i = 0; i + 1 < runs.size(); ++i) {
        if (runs[i + 1].first - runs[i].second > config.filler_max_speech_after_run) {
            return false;
        }
    }
    return true;
}

std::optional<std::pair<int64_t, bool>> loudr_loop_candidate(
    const std::vector<int32_t> & tokens,
    const std::vector<int32_t> & silence,
    const LoudrPostprocessConfig & config) {
    const int64_t n = static_cast<int64_t>(tokens.size());
    if (n < config.repetition_min_span || config.repetition_min_cycles <= 0) {
        return std::nullopt;
    }
    // The exemption's family: "acoustic" unions the censuses onto the
    // sampler's silence list (empty for the shipped checkpoints, so this is
    // the sampler list unchanged).
    std::unordered_set<int32_t> quiet_ids;
    if (config.repetition_silence == "acoustic") {
        quiet_ids = union_ids(silence, config.silence_render_ids, config.quiet_render_ids);
    } else {
        quiet_ids = std::unordered_set<int32_t>(silence.begin(), silence.end());
    }
    std::vector<char> quiet(tokens.size(), 0);
    for (size_t i = 0; i < tokens.size(); ++i) {
        quiet[i] = quiet_ids.count(tokens[i]) != 0 ? 1 : 0;
    }

    std::optional<std::pair<int64_t, bool>> best;
    const int64_t longest_period =
        std::min(config.repetition_max_period, n / config.repetition_min_cycles);
    for (int64_t period = 1; period <= longest_period; ++period) {
        int64_t start = 0;
        while (start + period * config.repetition_min_cycles <= n) {
            int64_t cycles = 1;
            int64_t at = start + period;
            while (at + period <= n) {
                bool equal = true;
                for (int64_t i = 0; i < period; ++i) {
                    if (tokens[static_cast<size_t>(at + i)] !=
                        tokens[static_cast<size_t>(start + i)]) {
                        equal = false;
                        break;
                    }
                }
                if (!equal) {
                    break;
                }
                ++cycles;
                at += period;
            }
            if (cycles >= config.repetition_min_cycles &&
                cycles * period >= config.repetition_min_span) {
                bool all_quiet = true;
                for (int64_t i = 0; i < period; ++i) {
                    if (!quiet[static_cast<size_t>(start + i)]) {
                        all_quiet = false;
                        break;
                    }
                }
                if (!all_quiet) {
                    const int64_t candidate = start + period;
                    const bool resumed = n - at >= period;
                    if (!best.has_value() || candidate < best->first) {
                        best = std::make_pair(candidate, resumed);
                    }
                    break;
                }
            }
            ++start;
        }
    }
    return best;
}

std::optional<int64_t> loudr_repetition_cut(
    const std::vector<int32_t> & tokens,
    const std::vector<int32_t> & silence,
    const LoudrPostprocessConfig & config) {
    const auto found = loudr_loop_candidate(tokens, silence, config);
    if (!found.has_value()) {
        return std::nullopt;
    }
    return found->first;
}

bool loudr_is_stalled(
    const std::vector<int32_t> & tokens,
    bool hit_ceiling,
    const std::vector<int32_t> & silence,
    const LoudrPostprocessConfig & config) {
    if (tokens.empty()) {
        return false;
    }
    const bool census = !config.silence_render_ids.empty();
    const std::unordered_set<int32_t> gate =
        census ? std::unordered_set<int32_t>(config.silence_render_ids.begin(),
                                             config.silence_render_ids.end())
               : std::unordered_set<int32_t>(silence.begin(), silence.end());
    std::unordered_set<int32_t> family = gate;
    family.insert(config.quiet_render_ids.begin(), config.quiet_render_ids.end());

    std::vector<char> in_family(tokens.size(), 0);
    for (size_t i = 0; i < tokens.size(); ++i) {
        in_family[i] = family.count(tokens[i]) != 0 ? 1 : 0;
    }
    const int64_t n = static_cast<int64_t>(tokens.size());
    if (census) {
        int64_t all = 0;
        for (const char flag : in_family) {
            all += flag;
        }
        if (all == n) {
            return true;
        }
        if (hit_ceiling && 2 * all > n) {
            return true;
        }
    }

    int64_t gate_count = 0;
    for (int64_t i = 0; i < n; ++i) {
        if (in_family[static_cast<size_t>(i)]) {
            if (gate.count(tokens[static_cast<size_t>(i)]) != 0) {
                ++gate_count;
            }
        } else {
            // The run ended before the row did, so it is not the tail.
            if (gate_count >= config.stall_run_tokens) {
                return true;
            }
            gate_count = 0;
        }
    }
    return false;
}

std::optional<int64_t> loudr_desperation_cut(
    const std::vector<int32_t> & tokens,
    int64_t text_token_count,
    int64_t min_tokens,
    int64_t eos_peak_at,
    const std::vector<int32_t> & silence,
    const LoudrPostprocessConfig & config,
    bool peak_allowed) {
    if (text_token_count < config.desperation_min_text_tokens) {
        return std::nullopt;
    }
    if (static_cast<int64_t>(tokens.size()) <
        static_cast<int64_t>(static_cast<double>(text_token_count) *
                             config.desperation_speech_per_text_token)) {
        return std::nullopt;
    }

    const int64_t earliest = earliest_cut(min_tokens);
    const std::vector<char> flags = silence_flags(tokens, silence);

    int64_t run_start = -1;
    int64_t run = 0;
    for (int64_t i = 0; i < static_cast<int64_t>(flags.size()); ++i) {
        if (flags[static_cast<size_t>(i)]) {
            if (run == 0) {
                run_start = i;
            }
            ++run;
            if (run >= config.trailing_silence_run_tokens && run_start >= earliest) {
                return run_start;
            }
        } else {
            run = 0;
        }
    }

    // No seam: fall back to the model's own best stop, if it lands where a
    // real read could have ended.
    if (!peak_allowed) {
        return std::nullopt;
    }
    const int64_t band_top = static_cast<int64_t>(config.desperation_band_ratio *
                                                  static_cast<double>(text_token_count)) +
                             config.desperation_band_floor;
    if (earliest <= eos_peak_at && eos_peak_at <= band_top &&
        eos_peak_at < static_cast<int64_t>(tokens.size())) {
        return eos_peak_at;
    }
    return std::nullopt;
}

std::optional<int64_t> loudr_ended_tail_trim(
    const std::vector<int32_t> & tokens,
    const std::vector<int32_t> & silence,
    const LoudrPostprocessConfig & config,
    bool is_terminal) {
    const std::vector<char> flags = silence_flags(tokens, silence);
    int64_t j = static_cast<int64_t>(tokens.size()) - 1;

    int64_t r2 = 0;
    while (j >= 0 && flags[static_cast<size_t>(j)]) {
        ++r2;
        --j;
    }
    if (j < 0) {
        return std::nullopt;
    }
    if (r2 >= config.trailing_silence_run_tokens) {
        const int64_t new_count = j + 1 + std::min(r2, config.ended_tail_keep);
        return new_count < static_cast<int64_t>(tokens.size())
                   ? std::optional<int64_t>(new_count)
                   : std::nullopt;
    }

    int64_t burst = 0;
    while (j >= 0 && !flags[static_cast<size_t>(j)]) {
        ++burst;
        --j;
    }
    int64_t r1 = 0;
    while (j >= 0 && flags[static_cast<size_t>(j)]) {
        ++r1;
        --j;
    }
    if (j < 0) {
        return std::nullopt;  // the "burst" was the sentence
    }

    const bool stranded_click =
        burst <= config.ended_tail_blip_max && r1 >= config.ended_tail_silence_run;
    const bool stranded_word = is_terminal && burst <= config.ended_tail_word_max &&
                               r1 >= config.trailing_silence_run_tokens;
    if (!stranded_click && !stranded_word) {
        return std::nullopt;
    }
    const int64_t new_count = j + 1 + std::min(r1, config.ended_tail_keep);
    return new_count < static_cast<int64_t>(tokens.size())
               ? std::optional<int64_t>(new_count)
               : std::nullopt;
}

std::optional<int64_t> loudr_terminal_echo_cut(
    int64_t token_count,
    int64_t eos_peak_at,
    double eos_peak_prob,
    int64_t min_tokens,
    bool is_terminal,
    bool hit_ceiling,
    const LoudrPostprocessConfig & config) {
    if (!is_terminal) {
        return std::nullopt;
    }
    if (!(earliest_cut(min_tokens) < eos_peak_at && eos_peak_at < token_count)) {
        return std::nullopt;
    }

    const int64_t tail = token_count - eos_peak_at;
    const bool strong_peak = eos_peak_prob >= config.echo_strong_eos_probability &&
                             tail <= config.echo_strong_max_tail &&
                             eos_peak_at * 100 >= token_count * config.echo_strong_min_position_pct;
    const bool weak_late_peak_at_ceiling =
        hit_ceiling && eos_peak_prob >= config.echo_weak_eos_probability &&
        tail <= config.echo_weak_max_tail &&
        eos_peak_at * 100 >= token_count * config.echo_weak_min_position_pct;
    if (strong_peak || weak_late_peak_at_ceiling) {
        return eos_peak_at;
    }
    return std::nullopt;
}

bool loudr_is_dropout(
    int64_t token_count, int64_t text_token_count, const LoudrPostprocessConfig & config) {
    if (token_count >= config.dropout_min_tokens) {
        return false;
    }
    return text_token_count > 0 && token_count < text_token_count;
}

LoudrInspection loudr_inspect(
    const std::vector<int32_t> & tokens,
    const LoudrInspectArgs & args,
    const LoudrPostprocessConfig & config) {
    LoudrInspection verdict;
    const int64_t length = static_cast<int64_t>(tokens.size());
    const std::vector<int32_t> silence =
        args.silence != nullptr ? *args.silence : std::vector<int32_t>{};
    if (config.mode == "off" || tokens.empty()) {
        verdict.keep = length;
        return verdict;
    }

    // Early truncation, before anything else is considered.
    if (loudr_is_dropout(length, args.text_token_count, config)) {
        verdict.keep = length;
        verdict.reason = "dropout";
        verdict.suspect = true;
        return verdict;
    }

    const bool filler_cut =
        // Terminal chunks only, like its three siblings.
        args.is_terminal && !args.ended &&
        args.eos_peak_prob > config.filler_min_eos_probability &&
        args.eos_peak_at > earliest_cut(args.min_tokens) && args.eos_peak_at < length &&
        loudr_is_trailing_filler(tokens, args.eos_peak_at, silence, config);

    std::optional<int64_t> cut;
    verdict.reason = "clean";
    bool starved = false;
    // The exact repeated cycle outranks every inferred anchor.
    const auto looped = loudr_loop_candidate(tokens, silence, config);
    if (looped.has_value() && looped->second && config.repetition_resume == "condemn") {
        // The decoder came back after the repeating region: the cut would
        // delete whatever it came back to say. Condemn, keep whole.
        verdict.keep = length;
        verdict.reason = "repetition";
        verdict.suspect = true;
        return verdict;
    }
    if (looped.has_value()) {
        cut = looped->first;
        verdict.reason = "repetition";
    } else if (loudr_is_stalled(tokens, args.hit_ceiling, silence, config)) {
        // Condemned, never cut: a mid-row hole is not removable by a tail cut.
        verdict.keep = length;
        verdict.reason = "stall";
        verdict.suspect = true;
        return verdict;
    } else if (filler_cut) {
        cut = args.eos_peak_at;
        verdict.reason = "silence_tail";
    } else {
        const auto echo = loudr_terminal_echo_cut(
            length, args.eos_peak_at, args.eos_peak_prob, args.min_tokens, args.is_terminal,
            args.hit_ceiling, config);
        if (echo.has_value()) {
            cut = *echo;
            verdict.reason = "terminal_echo";
        } else {
            const auto desperate = loudr_desperation_cut(
                tokens, args.text_token_count, args.min_tokens, args.eos_peak_at, silence,
                config, args.is_terminal);
            if (desperate.has_value()) {
                cut = *desperate;
                verdict.reason = "desperation";
                // The starved rescue.
                starved = args.hit_ceiling &&
                          static_cast<double>(*desperate) <
                              static_cast<double>(args.text_token_count) *
                                  config.desperation_min_keep_per_text_token;
            }
        }
    }

    if (!cut.has_value() && args.ended) {
        const auto trimmed =
            loudr_ended_tail_trim(tokens, silence, config, args.is_terminal);
        if (trimmed.has_value()) {
            cut = *trimmed;
            verdict.reason = "ended_tail";
        }
    }

    verdict.keep = cut.has_value() ? *cut : length;
    // A condemned row that dodged every token anchor: reported, never cut.
    verdict.suspect = starved || (!cut.has_value() &&
                                  args.text_token_count >= config.desperation_min_text_tokens &&
                                  length >= static_cast<int64_t>(
                                                static_cast<double>(args.text_token_count) *
                                                config.desperation_speech_per_text_token));
    return verdict;
}

}  // namespace engine::community_models::loudr::components