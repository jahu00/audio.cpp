// Standalone harness for the loudr number-grammar port: runs the same cases
// through the C++ implementation that tests/loudr drive through loudkit's
// Python, so the two outputs can be diffed case by case.
//
//   loudr_numbers --numbers numbers.json --cases cases.json --out results.json
//
// cases.json is an array of {kind, ...}; kinds:
//   cardinal {value, language, gender?}
//   expand   {text, language}
//   roman    {text, language}
//   times    {text, language}
//   abbrev   {text, language}
//   fold     {text, language}
//   sep      {language}
//   unit     {symbol, language}
//   scale    {suffix, count, language}

#include "engine/framework/io/json.h"
#include "components/loudr_chunking.h"
#include "components/loudr_dates.h"
#include "components/loudr_letters.h"
#include "components/loudr_numbers.h"
#include "components/loudr_speechtext.h"

#include <cstdio>
#include <fstream>
#include <sstream>

using engine::community_models::loudr::components::LoudrGrammarTable;

namespace {

std::string read_file(const std::string & path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        throw std::runtime_error("cannot open " + path);
    }
    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

std::string json_escape(const std::string & s) {
    std::string out;
    for (const char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (static_cast<unsigned char>(c) < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned char>(c));
                    out += buf;
                } else {
                    out.push_back(c);
                }
        }
    }
    return out;
}

}  // namespace

int main(int argc, char ** argv) {
    std::string numbers_path, cases_path, out_path;
    std::string numerals_path, respell_path, rules_path;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--numbers" && i + 1 < argc) {
            numbers_path = argv[++i];
        } else if (arg == "--numerals" && i + 1 < argc) {
            numerals_path = argv[++i];
        } else if (arg == "--respell" && i + 1 < argc) {
            respell_path = argv[++i];
        } else if (arg == "--rules" && i + 1 < argc) {
            rules_path = argv[++i];
        } else if (arg == "--cases" && i + 1 < argc) {
            cases_path = argv[++i];
        } else if (arg == "--out" && i + 1 < argc) {
            out_path = argv[++i];
        }
    }
    if (numbers_path.empty() || cases_path.empty() || out_path.empty()) {
        std::fprintf(stderr,
                     "usage: loudr_numbers --numbers F --cases F --out F "
                     "[--numerals F --respell F --rules F]\n");
        return 2;
    }
    try {
        const std::string numbers_json_text = read_file(numbers_path);
        const LoudrGrammarTable table =
            engine::community_models::loudr::components::loudr_parse_number_grammars(
                numbers_json_text);
        const auto date_table =
            engine::community_models::loudr::components::loudr_parse_date_rules(numbers_json_text);
        const auto letter_tables =
            engine::community_models::loudr::components::loudr_parse_letter_tables(
                numbers_json_text);
        // Full funnel data (numerals + Polish respelling) for the speech kinds.
        engine::community_models::loudr::components::LoudrFunnelData funnel;
        bool have_funnel = false;
        if (!numerals_path.empty() || !respell_path.empty() || !rules_path.empty()) {
            funnel = engine::community_models::loudr::components::loudr_load_funnel_data(
                numbers_json_text,
                numerals_path.empty() ? "" : read_file(numerals_path),
                respell_path.empty() ? "" : read_file(respell_path),
                rules_path.empty() ? "" : read_file(rules_path));
            have_funnel = true;
        }
        const auto cases = engine::io::json::parse(read_file(cases_path));
        using engine::io::json::Value;
        std::string out = "[\n";
        bool first = true;
        for (const auto & c : cases.as_array()) {
            const std::string kind = c.require("kind").as_string();
            const std::string language = c.find("language") != nullptr ? c.require("language").as_string() : "";
            std::string result;
            bool error = false;
            try {
                using namespace engine::community_models::loudr::components;
                if (kind == "cardinal") {
                    const int64_t value = c.require("value").as_i64();
                    const std::string * gender = nullptr;
                    std::string gender_value;
                    if (c.find("gender") != nullptr) {
                        gender_value = c.require("gender").as_string();
                        gender = &gender_value;
                    }
                    const auto * grammar = loudr_find_grammar(table, language);
                    if (grammar == nullptr) {
                        throw std::runtime_error("unknown language");
                    }
                    result = loudr_cardinal(value, *grammar, gender);
                } else if (kind == "expand") {
                    const auto * grammar = loudr_find_grammar(table, language);
                    if (grammar == nullptr) {
                        throw std::runtime_error("unknown language");
                    }
                    result = loudr_expand_numbers(c.require("text").as_string(), *grammar);
                } else if (kind == "roman") {
                    const auto * grammar = loudr_find_grammar(table, language);
                    if (grammar == nullptr) {
                        throw std::runtime_error("unknown language");
                    }
                    result = loudr_expand_roman_numerals(c.require("text").as_string(), *grammar);
                } else if (kind == "times") {
                    result = loudr_expand_times(c.require("text").as_string(), language, table);
                } else if (kind == "abbrev") {
                    result = loudr_expand_abbreviations(c.require("text").as_string(), language,
                                                        table);
                } else if (kind == "fold") {
                    result = loudr_fold_foreign_digits(c.require("text").as_string(), language,
                                                       table);
                } else if (kind == "sep") {
                    result = loudr_decimal_separator(language, table);
                } else if (kind == "unit") {
                    const auto word =
                        loudr_unit_word(c.require("symbol").as_string(), language, table);
                    result = word.has_value() ? *word : "<null>";
                } else if (kind == "scale") {
                    const auto word = loudr_scale_suffix_word(
                        c.require("suffix").as_string(), c.require("count").as_i64(), language,
                        table);
                    result = word.has_value() ? *word : "<null>";
                } else if (kind == "dates") {
                    result = loudr_expand_dates(c.require("text").as_string(), language,
                                                date_table, table);
                } else if (kind == "ordinals") {
                    result = loudr_expand_ordinals(c.require("text").as_string(), language,
                                                   date_table, table);
                } else if (kind == "ordinal") {
                    const auto said = loudr_ordinal(c.require("value").as_i64(), language,
                                                    date_table, table);
                    result = said.has_value() ? *said : "<null>";
                } else if (kind == "say_year") {
                    result = loudr_say_year(c.require("value").as_i64(), language, date_table,
                                            table);
                } else if (kind == "month") {
                    result = loudr_month_name(static_cast<int>(c.require("value").as_i64()),
                                              language, date_table);
                } else if (kind == "ordinal_day") {
                    const bool oblique = c.find("oblique") != nullptr &&
                                         c.require("oblique").as_bool();
                    result = loudr_ordinal_day(static_cast<int>(c.require("value").as_i64()),
                                               language, date_table, table, oblique);
                } else if (kind == "spell") {
                    result = loudr_spell_acronyms(c.require("text").as_string(), letter_tables,
                                                  language);
                } else if (kind == "spell_one") {
                    const auto said = loudr_spell_acronym(letter_tables,
                                                          c.require("text").as_string(),
                                                          language);
                    result = said.has_value() ? *said : "<null>";
                } else if (kind == "speech") {
                    if (!have_funnel) {
                        throw std::runtime_error("speech needs --numerals/--respell/--rules");
                    }
                    result = loudr_speech_text(c.require("text").as_string(), language, funnel);
                } else if (kind == "respell") {
                    if (!have_funnel) {
                        throw std::runtime_error("respell needs --respell/--rules");
                    }
                    result = loudr_lexical_respelling(c.require("text").as_string(), language,
                                                      funnel);
                } else {
                    throw std::runtime_error("unknown kind " + kind);
                }
            } catch (const std::exception & e) {
                result = e.what();
                error = true;
            }
            if (!first) {
                out += ",\n";
            }
            first = false;
            out += "  {\"kind\": \"" + json_escape(kind) + "\", \"language\": \"" +
                   json_escape(language) + "\", \"error\": " + (error ? "true" : "false") +
                   ", \"value\": \"" + json_escape(result) + "\"}";
        }
        out += "\n]\n";
        std::ofstream file(out_path, std::ios::binary);
        file << out;
        return 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "loudr_numbers: %s\n", e.what());
        return 1;
    }
}