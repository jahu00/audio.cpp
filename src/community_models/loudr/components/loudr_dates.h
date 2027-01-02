#pragma once

// Port of loudkit's frontend/dates.py -- written dates and ordinals, said the
// way each language says them. Reads the `dates` and `ordinals` blocks of
// loudkit's numbers.json (the same file the number grammars come from).

#include <cstdint>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

#include "loudr_numbers.h"

namespace engine::community_models::loudr::components {

struct LoudrDateRules {
    std::string day_form = "cardinal";
    std::vector<std::pair<int64_t, std::string>> day_words;
    std::vector<std::pair<int64_t, std::string>> day_words_oblique;
    std::vector<std::string> oblique_triggers;
    std::string day_one_word;
    std::vector<std::string> months;
    std::string day_month_infix;
    std::string month_year_infix;
    std::string day_first_prefix;
    std::string day_first_infix;
    std::string year_rule = "cardinal";
    std::vector<std::pair<int64_t, std::string>> year_units;
    std::vector<std::pair<int64_t, std::string>> year_teens;
    std::vector<std::pair<int64_t, std::string>> year_tens;
    std::string year_two_thousand;
    bool dotted_is_ambiguous = false;
    bool no_dotted_dates = false;
    std::vector<std::string> ordinal_suffixes;
    std::vector<std::pair<int64_t, std::string>> ordinal_units;
    std::vector<std::pair<int64_t, std::string>> ordinal_teens;
    std::vector<std::pair<int64_t, std::string>> ordinal_tens;
    std::string ordinal_joiner = "-";
};

using LoudrDateTable = std::unordered_map<std::string, LoudrDateRules>;

// Parse the `dates`/`ordinals` blocks; languages without a dates block are
// skipped, as in the reference.
LoudrDateTable loudr_parse_date_rules(const std::string & numbers_json);

const LoudrDateRules * loudr_find_date_rules(const LoudrDateTable & table,
                                             const std::string & language);

std::string loudr_month_name(int month,
                             const std::string & language,
                             const LoudrDateTable & table);
std::string loudr_ordinal_day(int day,
                              const std::string & language,
                              const LoudrDateTable & date_table,
                              const LoudrGrammarTable & grammar_table,
                              bool oblique = false);
std::string loudr_say_year(int64_t year,
                           const std::string & language,
                           const LoudrDateTable & date_table,
                           const LoudrGrammarTable & grammar_table);
std::optional<std::string> loudr_ordinal(int64_t value,
                                         const std::string & language,
                                         const LoudrDateTable & date_table,
                                         const LoudrGrammarTable & grammar_table);

std::string loudr_expand_dates(const std::string & text,
                               const std::string & language,
                               const LoudrDateTable & date_table,
                               const LoudrGrammarTable & grammar_table);
std::string loudr_expand_ordinals(const std::string & text,
                                  const std::string & language,
                                  const LoudrDateTable & date_table,
                                  const LoudrGrammarTable & grammar_table);

}  // namespace engine::community_models::loudr::components