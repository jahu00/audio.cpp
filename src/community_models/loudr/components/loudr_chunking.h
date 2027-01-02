#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace engine::community_models::loudr::components {

// How loudR splits text that is longer than one window. Port of loudkit's
// frontend/chunking.py -- the splitter budgets characters (0.5 chars per
// speech token) and cuts at prose separators, holding periods that are
// abbreviations or precede lower-case words. See
// loudkit/docs/design/text-funnel.md.
struct LoudrChunkConfig {
    bool enabled = true;
    int64_t max_tokens = 255;
    // Speech tokens of the previous chunk fed back as context; zero restarts
    // the pitch contour at every join.
    int64_t prefix_tokens = 6;
    // Split candidates, strongest first. The shipped manifests use the prose
    // separators; any other list selects the literal-match path.
    std::vector<std::string> split_on = {". ", "! ", "? ", "; ", ", "};
    // Words whose following period does not end a sentence. One list for
    // every language (loudkit ChunkConfig default).
    std::vector<std::string> abbreviations = {
        "A",    "B",    "Cpn", "D",    "Dr",  "F",    "H",   "Hr",  "I",
        "J",    "K",    "M",   "Mr",   "Mrs", "R",    "S",   "St",  "T",
        "V",    "Vors", "dr",  "mrs",  "prof", "św",
    };
    // "word": a chunk that filled its window is split at the middle word and
    // both halves generated under the same chunk index; "off": ship it.
    std::string cap_resplit = "word";
    // "hold": a period after an abbreviation or before a lower-case word is
    // not a boundary; "break": every separator match is.
    std::string mid_sentence_period = "hold";
    // Token budget for the first chunk only (time to first audio); unset
    // leaves every chunk at max_tokens.
    bool has_first_chunk_max_tokens = false;
    int64_t first_chunk_max_tokens = 0;
};

// Prose separators tuple identity: loudkit only interprets punctuation in its
// prose context when split_on is exactly this list; anything else keeps
// literal matching semantics.
bool loudr_is_prose_separators(const std::vector<std::string> & split_on);

// Conservative upper estimate of the speech tokens `text` will produce:
// int(len(text) / 0.5) + 1, counted in codepoints.
int64_t loudr_estimate_tokens(const std::vector<uint32_t> & text);

// Split `text` (codepoints) into pieces that each fit one window. Returns the
// chunks (stripped, empties removed). Port of loudkit split_text.
std::vector<std::vector<uint32_t>> loudr_split_text(
    const std::vector<uint32_t> & text,
    const LoudrChunkConfig & config,
    const std::string & language);

// Halve a chunk the window could not hold, at the word boundary nearest the
// middle. nullopt when no interior boundary exists (or a half would strip
// empty). Port of loudkit split_in_half.
bool loudr_split_in_half(
    const std::vector<uint32_t> & text,
    std::vector<uint32_t> & first,
    std::vector<uint32_t> & second);

// The conditioning tail a join takes: the last `wanted` tokens, extended to
// start where a pair does under fusion_mtp2 (the generator re-pairs a prefix
// from its own start). Port of loudkit carry_pair_aligned.
std::vector<int32_t> loudr_carry_pair_aligned(
    const std::vector<int32_t> & tokens,
    int64_t wanted,
    bool fusion);

// UTF-8 helpers (the chunker works in codepoints; the frontend works in UTF-8).
std::vector<uint32_t> loudr_utf8_to_codepoints(const std::string & text);
std::string loudr_codepoints_to_utf8(const std::vector<uint32_t> & text);

}  // namespace engine::community_models::loudr::components