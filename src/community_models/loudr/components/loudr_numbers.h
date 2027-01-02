#pragma once

// Port of loudkit's frontend/numbers.py -- the number grammar, cardinal
// composition, and the digit-run / roman / time / abbreviation passes. The
// per-language grammar is data (loudkit's models/data/numbers.json); the logic
// here is shared across languages, exactly as in the reference.
//
// Everything operates on codepoints so string indices, the \w boundary
// classes (Unicode-aware via utf8proc) and the regex backtracking order match
// Python's.

#include <cstdint>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

namespace engine::community_models::loudr::components {

struct LoudrScale {
    int64_t value = 0;
    std::vector<std::string> forms;
    bool multiplier_agrees = false;
    std::string one_word = "~";
    bool separate = false;
    std::string link;
    std::string multiplier_gender;
    std::string small_joiner;
};

struct LoudrNumberGrammar {
    std::vector<std::string> ones;
    std::vector<std::string> teens;
    std::vector<std::string> tens;
    std::string hundred;
    std::vector<std::string> hundreds;  // 0 or 9 entries
    std::vector<LoudrScale> scales;
    bool units_before_tens = false;
    std::string unit_tens_joiner;
    std::vector<std::pair<int64_t, std::string>> tens_joiner_exceptions;
    std::string hundred_joiner;
    std::string scale_joiner;
    int64_t scale_joiner_below = 0;
    std::vector<std::pair<int64_t, std::string>> combining_ones;
    bool scale_joiner_on_round_hundreds = false;
    bool one_before_hundred = false;
    bool one_before_scale = false;
    std::string word_join;
    std::vector<std::pair<int64_t, std::string>> exceptions;
    std::string minus_word;
    std::vector<std::pair<int64_t, std::string>> gender_scopes;
    std::vector<std::pair<std::string, std::vector<std::string>>> hundreds_gendered;
    std::string hundred_plural_final;
    std::string scale_large_joiner;
    std::string decimal_separator = ".";
    std::string decimal_word;
    std::string time_infix;
    // Sorted longest-first (the reference sorts abbreviations by -len(key)).
    std::vector<std::pair<std::string, std::string>> abbreviations;
    std::vector<std::pair<std::string, std::string>> title_abbreviations;
    std::vector<std::pair<std::string, std::string>> unit_words;
    std::vector<std::pair<std::string, std::vector<std::pair<int64_t, std::string>>>> genders;
};

using LoudrGrammarTable = std::unordered_map<std::string, LoudrNumberGrammar>;

// Parse loudkit's numbers.json ({"version": 1, "languages": {...}}). Throws
// std::runtime_error on a malformed entry, like Grammar.from_dict.
LoudrGrammarTable loudr_parse_number_grammars(const std::string & numbers_json);

const LoudrNumberGrammar * loudr_find_grammar(const LoudrGrammarTable & table,
                                              const std::string & language);

// Python str.isalnum()/isalpha()-equivalent boundary classes (Unicode-aware).
bool loudr_py_word_char(uint32_t codepoint);
bool loudr_py_alnum_char(uint32_t codepoint);
bool loudr_py_alpha_char(uint32_t codepoint);
bool loudr_py_upper_char(uint32_t codepoint);
bool loudr_py_space_char(uint32_t codepoint);

// cardinal(): the value as words. Throws when past the largest scale (the
// caller falls back to digit-by-digit, like _say_integer).
std::string loudr_cardinal(int64_t value, const LoudrNumberGrammar & grammar);
std::string loudr_cardinal(int64_t value,
                           const LoudrNumberGrammar & grammar,
                           const std::string * gender);

// expand(): every run of digits said as words (phone runs, unicode minus,
// identifier guards, quantity checks).
std::string loudr_expand_numbers(const std::string & text, const LoudrNumberGrammar & grammar);

std::string loudr_expand_roman_numerals(const std::string & text,
                                        const LoudrNumberGrammar & grammar);
std::string loudr_expand_times(const std::string & text,
                               const std::string & language,
                               const LoudrGrammarTable & table);
std::string loudr_expand_abbreviations(const std::string & text,
                                       const std::string & language,
                                       const LoudrGrammarTable & table);

// fold_foreign_digits(): foreign digit systems as this language spells them.
std::string loudr_fold_foreign_digits(const std::string & text,
                                      const std::string & language,
                                      const LoudrGrammarTable & table);
std::string loudr_decimal_separator(const std::string & language,
                                    const LoudrGrammarTable & table);
std::optional<std::string> loudr_unit_word(const std::string & symbol,
                                           const std::string & language,
                                           const LoudrGrammarTable & table);
std::optional<std::string> loudr_scale_suffix_word(const std::string & suffix,
                                                   int64_t count,
                                                   const std::string & language,
                                                   const LoudrGrammarTable & table);
// Every scale-noun form, longest first (alternation-safe).
std::vector<std::string> loudr_scale_nouns(const std::string & language,
                                           const LoudrGrammarTable & table);

// UTF-8 <-> codepoint helpers (shared with the chunker).
std::vector<uint32_t> loudr_utf8_to_codepoints(const std::string & text);
std::string loudr_codepoints_to_utf8(const std::vector<uint32_t> & text);

}  // namespace engine::community_models::loudr::components