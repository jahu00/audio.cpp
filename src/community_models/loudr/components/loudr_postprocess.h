#pragma once

// Port of loudkit's postprocess.py -- the inspect/retry/trim layer that runs
// over each generated window's raw token row. loudkit ships mode "trim" in
// both checkpoints: a condemned row (dropout or suspect) re-rolls under a
// derived seed (up to retry_max_attempts, shipping the fewest-true-silence
// attempt), and a fired cut trims the row's tail before the specials strip.
//
// Every threshold is a measured constant from one checkpoint (the manifest's
// postprocess block overrides the dataclass defaults); a port computing with
// a different number produces different audio, so the numbers are pinned here
// and read from the manifest, never re-derived.
//
// pacing_outliers is deliberately not ported: loudkit's engine path never
// calls it (it is a reporting helper for the CLI's chunk timeline).

#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace engine::community_models::loudr::components {

// The detectors' preset: loudkit postprocess.PostprocessConfig, field for
// field, with the shipped dataclass defaults. mode is "off", "report" or
// "trim"; repetition_resume is "condemn" or "cut"; repetition_silence is
// "acoustic" or "sampling".
struct LoudrPostprocessConfig {
    std::string mode = "trim";

    double ceiling_speech_per_text_token = 4.0;
    int64_t ceiling_slack_tokens = 40;

    double trailing_filler_threshold = 0.7;
    int64_t trailing_silence_run_tokens = 12;

    double desperation_band_ratio = 2.6;
    int64_t desperation_band_floor = 12;
    double filler_min_eos_probability = 0.05;
    double desperation_speech_per_text_token = 4.5;
    int64_t desperation_min_text_tokens = 10;
    double desperation_min_keep_per_text_token = 1.7;

    int64_t ended_tail_silence_run = 6;
    int64_t ended_tail_blip_max = 2;
    int64_t ended_tail_word_max = 10;
    int64_t filler_max_speech_after_run = 10;
    int64_t ended_tail_keep = 5;

    double echo_strong_eos_probability = 0.10;
    int64_t echo_strong_max_tail = 30;
    int64_t echo_strong_min_position_pct = 68;
    double echo_weak_eos_probability = 0.003;
    int64_t echo_weak_max_tail = 16;
    int64_t echo_weak_min_position_pct = 85;

    int64_t retry_max_attempts = 2;
    double pacing_tolerance = 1.6;  // Carried for manifest fidelity; unused.

    int64_t repetition_max_period = 12;
    int64_t repetition_min_cycles = 3;
    int64_t dropout_min_tokens = 25;
    int64_t stall_run_tokens = 25;
    // Token ids that render as true digital silence / the contextually-quiet
    // breath family. The shipped checkpoints carry neither census (empty), so
    // the run rules read the sampler's silence list and the stall rule's gate
    // is the sampler list too.
    std::vector<int32_t> silence_render_ids;
    std::vector<int32_t> quiet_render_ids;
    int64_t repetition_min_span = 24;
    std::string repetition_resume = "condemn";
    std::string repetition_silence = "acoustic";
};

// What the detectors concluded about one window's row. `keep` is how many
// leading tokens survive (== the row length when nothing fired); `reason` is
// "clean" when no rule fired, otherwise the rule's name ("dropout",
// "repetition", "stall", "silence_tail", "terminal_echo", "desperation",
// "ended_tail"); `suspect` marks a row certainly wrong in a way no cut fixes.
struct LoudrInspection {
    int64_t keep = 0;
    std::string reason = "clean";
    bool suspect = false;
};

// The per-window context inspect() needs beyond the row and the config.
// `silence` is the sampler's silence_token_ids (the manifest's list).
struct LoudrInspectArgs {
    int64_t text_token_count = 0;
    int64_t min_tokens = 0;
    int64_t eos_peak_at = -1;
    double eos_peak_prob = 0.0;
    bool ended = false;
    bool is_terminal = false;
    bool hit_ceiling = false;
    const std::vector<int32_t> *silence = nullptr;
};

// The length ceiling: int(n * ratio) + slack, clamped to the window.
int64_t loudr_ceiling_for(
    int64_t text_token_count, const LoudrPostprocessConfig & config, int64_t window);

// Whether what follows `index` is a trailing tail rather than more sentence.
bool loudr_is_trailing_filler(
    const std::vector<int32_t> & tokens,
    int64_t index,
    const std::vector<int32_t> & silence,
    const LoudrPostprocessConfig & config);

// The earliest qualifying repetition loop: {cut index, decoder resumed}.
// Empty when no cycle qualifies.
std::optional<std::pair<int64_t, bool>> loudr_loop_candidate(
    const std::vector<int32_t> & tokens,
    const std::vector<int32_t> & silence,
    const LoudrPostprocessConfig & config);

// repetition_cut(): the loop's start, or empty.
std::optional<int64_t> loudr_repetition_cut(
    const std::vector<int32_t> & tokens,
    const std::vector<int32_t> & silence,
    const LoudrPostprocessConfig & config);

// Whether the decoder spent this row trapped in silence.
bool loudr_is_stalled(
    const std::vector<int32_t> & tokens,
    bool hit_ceiling,
    const std::vector<int32_t> & silence,
    const LoudrPostprocessConfig & config);

// The length-is-the-evidence rescue: a cut index, or empty.
std::optional<int64_t> loudr_desperation_cut(
    const std::vector<int32_t> & tokens,
    int64_t text_token_count,
    int64_t min_tokens,
    int64_t eos_peak_at,
    const std::vector<int32_t> & silence,
    const LoudrPostprocessConfig & config,
    bool peak_allowed = true);

// Dead air past the sentence on a row that stopped when it meant to.
std::optional<int64_t> loudr_ended_tail_trim(
    const std::vector<int32_t> & tokens,
    const std::vector<int32_t> & silence,
    const LoudrPostprocessConfig & config,
    bool is_terminal = false);

// A terminal chunk that ended correctly and then free-ran an extra word.
std::optional<int64_t> loudr_terminal_echo_cut(
    int64_t token_count,
    int64_t eos_peak_at,
    double eos_peak_prob,
    int64_t min_tokens,
    bool is_terminal,
    bool hit_ceiling,
    const LoudrPostprocessConfig & config);

// Whether the row is too short to be the text it was asked for.
bool loudr_is_dropout(
    int64_t token_count, int64_t text_token_count, const LoudrPostprocessConfig & config);

// Every detector in precedence order: one verdict for one row.
LoudrInspection loudr_inspect(
    const std::vector<int32_t> & tokens,
    const LoudrInspectArgs & args,
    const LoudrPostprocessConfig & config);

}  // namespace engine::community_models::loudr::components