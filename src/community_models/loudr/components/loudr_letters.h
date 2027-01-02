#pragma once

// Port of loudkit's frontend/letters.py -- acronyms spelled in the language
// being read. Reads the `letter_names`/`word_acronyms`/`spoken_acronyms`
// blocks of loudkit's numbers.json.

#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

namespace engine::community_models::loudr::components {

struct LoudrLetterTable {
    // Letter (lowercase) -> spoken name.
    std::unordered_map<std::string, std::string> names;
    // All-caps words this language says as words, not letter by letter.
    std::vector<std::string> word_acronyms;
    // Acronyms said some other way than their letters (Polish "IT" -> "aj-ti").
    std::unordered_map<std::string, std::string> spoken_acronyms;
};

using LoudrLetterTables = std::unordered_map<std::string, LoudrLetterTable>;

LoudrLetterTables loudr_parse_letter_tables(const std::string & numbers_json);

bool loudr_spells_acronyms(const LoudrLetterTables & tables, const std::string & language);
std::optional<std::string> loudr_letter_name(const LoudrLetterTables & tables,
                                             const std::string & letter,
                                             const std::string & language);
// The word as spelled-out letters, or nothing when it should be left alone.
std::optional<std::string> loudr_spell_acronym(const LoudrLetterTables & tables,
                                               const std::string & word,
                                               const std::string & language);
// How many leading hyphen pieces are one acronym as spell_acronym said it.
int loudr_said_parts(const LoudrLetterTables & tables,
                     const std::vector<std::string> & parts,
                     const std::string & language);
std::string loudr_spell_acronyms(const std::string & text,
                                 const LoudrLetterTables & tables,
                                 const std::string & language);

}  // namespace engine::community_models::loudr::components