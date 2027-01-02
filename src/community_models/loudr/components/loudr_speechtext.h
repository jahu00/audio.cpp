#pragma once

// Port of loudkit's frontend/speechtext.py -- the funnel pipeline that turns
// raw text into what the engine is handed, plus the Polish lexical respelling
// (frontend/speechtext.py's respelling half). The number/date/letter passes
// live in their own modules; this stitches them together with the symbol,
// markup, numeral-fold and punctuation passes around them.
//
// The data comes from loudkit's four funnel files: numbers.json (grammars,
// dates, letters), numerals.json (the numeral fold), pl_en_respell.json (the
// generated Polish long tail) and pl_respell_rules.json (the curated half).

#include <cstdint>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "loudr_dates.h"
#include "loudr_letters.h"
#include "loudr_numbers.h"

namespace engine::community_models::loudr::components {

struct LoudrNumerals {
    // Block start codepoints (sorted): a codepoint within [zero, zero+9] is
    // that digit of its block.
    std::vector<int64_t> decimal_zeros;
    // Codepoint -> spelled form (fractions, compatibility digits, ...).
    std::unordered_map<int64_t, std::string> spelled;
};

struct LoudrPolishRespell {
    // The generated long tail: CMUdict -> Polish orthography (~110k words).
    std::unordered_map<std::string, std::string> respell;
    // respell + the curated lexicon folded in (~118k words).
    std::unordered_map<std::string, std::string> respell_all;
    std::unordered_set<std::string> words;
    // Words that are Polish and must not be respelled (~51k).
    std::unordered_set<std::string> polish;
};

struct LoudrPolishRules {
    // Multi-word anglicisms respelled as a unit before the word pass, in file
    // order.
    std::vector<std::pair<std::string, std::string>> phrases;
    // The curated lexicon: always wins over the generated tail.
    std::unordered_map<std::string, std::string> lexicon;
    std::unordered_set<std::string> keep_polish;
    std::unordered_set<std::string> function_words;
    std::unordered_set<std::string> endings;
};

struct LoudrFunnelData {
    LoudrGrammarTable numbers;
    LoudrDateTable dates;
    LoudrLetterTables letters;
    LoudrNumerals numerals;
    LoudrPolishRespell respell;
    LoudrPolishRules rules;
};

// Every funnel table in one object. Each JSON argument is the file's contents;
// an empty respell/rules string loads an empty Polish respelling (the other
// passes still work).
LoudrFunnelData loudr_load_funnel_data(const std::string & numbers_json,
                                       const std::string & numerals_json,
                                       const std::string & respell_json,
                                       const std::string & rules_json);

// speech_text(text, language_id): the one place text becomes something the
// engine is handed. `language` may be empty (the reference reads English).
std::string loudr_speech_text(const std::string & text,
                              const std::string & language,
                              const LoudrFunnelData & data);

// lexical_respelling alone (Polish only; other languages return the text).
std::string loudr_lexical_respelling(const std::string & text,
                                     const std::string & language,
                                     const LoudrFunnelData & data);

}  // namespace engine::community_models::loudr::components