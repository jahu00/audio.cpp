// Port of loudkit's frontend/dates.py. See loudr_dates.h for the contract.
// The numeric date patterns are emulated on codepoints with the reference's
// backtracking order (greedy field candidates first, optional groups tried
// present-then-absent).
#include "loudr_dates.h"

#include "engine/framework/io/json.h"
#include "utf8proc.h"

#include <algorithm>
#include <functional>
#include <stdexcept>

namespace engine::community_models::loudr::components {

namespace {

using io::json::Value;

constexpr int64_t kMaxYear = 2999;
constexpr int64_t kMinYear = 1000;
// February is 29 on purpose: a plausibility bound, not a calendar.
constexpr int kDaysInMonth[12] = {31, 29, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31};

std::vector<std::pair<int64_t, std::string>> int_map_filtered(const Value * vp) {
    std::vector<std::pair<int64_t, std::string>> out;
    if (vp == nullptr || !vp->is_object()) {
        return out;
    }
    for (const auto & [key, item] : vp->as_object()) {
        if (!item.is_string() || item.as_string().empty()) {
            continue;  // {k: v for ... if v}
        }
        try {
            out.emplace_back(std::stoll(key), item.as_string());
        } catch (...) {
            // int(k) on a non-integer key would raise; the data never does.
            continue;
        }
    }
    std::sort(out.begin(), out.end());
    return out;
}

std::vector<std::pair<int64_t, std::string>> int_map_all(const Value * vp) {
    std::vector<std::pair<int64_t, std::string>> out;
    if (vp == nullptr || !vp->is_object()) {
        return out;
    }
    for (const auto & [key, item] : vp->as_object()) {
        if (!item.is_string()) {
            continue;
        }
        try {
            out.emplace_back(std::stoll(key), item.as_string());
        } catch (...) {
            continue;
        }
    }
    std::sort(out.begin(), out.end());
    return out;
}

const std::string * map_get(const std::vector<std::pair<int64_t, std::string>> & table,
                            int64_t key) {
    for (const auto & [k, v] : table) {
        if (k == key) {
            return &v;
        }
    }
    return nullptr;
}

std::string lower_ascii(const std::string & s) {
    std::string out = s;
    for (auto & c : out) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    return out;
}

// Python str.lower() over codepoints (the \b / case-insensitive matches only
// ever meet ASCII here, but month names can be non-ASCII).
std::string lower_unicode(const std::string & s) {
    std::vector<uint32_t> cps = loudr_utf8_to_codepoints(s);
    for (auto & cp : cps) {
        // ASCII fast path; utf8proc for the rest.
        if (cp < 0x80) {
            if (cp >= 'A' && cp <= 'Z') {
                cp += 32;
            }
            continue;
        }
        // Simple lowercase via utf8proc's case map.
        utf8proc_int32_t mapped = utf8proc_tolower(static_cast<utf8proc_int32_t>(cp));
        if (mapped > 0) {
            cp = static_cast<uint32_t>(mapped);
        }
    }
    return loudr_codepoints_to_utf8(cps);
}

bool py_isspace_cp(uint32_t c) {
    if (c >= 0x1C && c <= 0x1F) {
        return true;  // str.isspace() includes these; re.\s does not -- rsplit uses str.
    }
    return loudr_py_space_char(c);
}

bool is_digit_cp(uint32_t c) { return c >= '0' && c <= '9'; }

bool valid_date(int day, int month, bool has_year, int year) {
    if (month < 1 || month > 12) {
        return false;
    }
    if (day < 1 || day > kDaysInMonth[month - 1]) {
        return false;
    }
    return !has_year || (year >= kMinYear && year <= kMaxYear);
}

}  // namespace

const LoudrDateRules * loudr_find_date_rules(const LoudrDateTable & table,
                                             const std::string & language) {
    const auto it = table.find(language);
    return it == table.end() ? nullptr : &it->second;
}

LoudrDateTable loudr_parse_date_rules(const std::string & numbers_json) {
    const Value doc = io::json::parse(numbers_json);
    const Value * languages = doc.find("languages");
    if (languages == nullptr || !languages->is_object()) {
        throw std::runtime_error("loudr numbers.json must carry a 'languages' object");
    }
    LoudrDateTable table;
    for (const auto & [language, raw_value] : languages->as_object()) {
        if (!raw_value.is_object()) {
            continue;
        }
        const Value * block = raw_value.find("dates");
        if (block == nullptr || !block->is_object()) {
            continue;  // Languages without a dates block speak no written date.
        }
        const Value & dates = *block;
        LoudrDateRules rules;
        rules.day_form = dates.find("day_form") != nullptr ? dates.require("day_form").as_string()
                                                           : "cardinal";
        rules.day_words = int_map_all(dates.find("day_words"));
        rules.day_words_oblique = int_map_all(dates.find("day_words_oblique"));
        if (const auto * triggers = dates.find("oblique_triggers");
            triggers != nullptr && triggers->is_array()) {
            for (const auto & t : triggers->as_array()) {
                if (t.is_string()) {
                    rules.oblique_triggers.push_back(t.as_string());
                }
            }
        }
        if (const auto * v = dates.find("day_one_word"); v != nullptr && v->is_string()) {
            rules.day_one_word = v->as_string();
        }
        if (const auto * months = dates.find("months"); months != nullptr && months->is_array()) {
            for (const auto & m : months->as_array()) {
                if (m.is_string()) {
                    rules.months.push_back(m.as_string());
                }
            }
        }
        if (const auto * v = dates.find("day_month_infix"); v != nullptr && v->is_string()) {
            rules.day_month_infix = v->as_string();
        }
        if (const auto * v = dates.find("month_year_infix"); v != nullptr && v->is_string()) {
            rules.month_year_infix = v->as_string();
        }
        if (const auto * v = dates.find("day_first_prefix"); v != nullptr && v->is_string()) {
            rules.day_first_prefix = v->as_string();
        }
        if (const auto * v = dates.find("day_first_infix"); v != nullptr && v->is_string()) {
            rules.day_first_infix = v->as_string();
        }
        rules.year_rule = dates.find("year_rule") != nullptr ? dates.require("year_rule").as_string()
                                                             : "cardinal";
        rules.year_units = int_map_all(dates.find("year_units"));
        rules.year_teens = int_map_all(dates.find("year_teens"));
        rules.year_tens = int_map_all(dates.find("year_tens"));
        if (const auto * v = dates.find("year_two_thousand"); v != nullptr && v->is_string()) {
            rules.year_two_thousand = v->as_string();
        }
        rules.dotted_is_ambiguous =
            dates.find("dotted_is_ambiguous") != nullptr && dates.require("dotted_is_ambiguous").as_bool();
        rules.no_dotted_dates =
            dates.find("no_dotted_dates") != nullptr && dates.require("no_dotted_dates").as_bool();
        // The ordinals block: empty tables for a language that writes no suffix.
        const Value * ordinals = raw_value.find("ordinals");
        if (ordinals != nullptr && ordinals->is_object()) {
            if (const auto * suffixes = ordinals->find("suffixes");
                suffixes != nullptr && suffixes->is_array()) {
                for (const auto & s : suffixes->as_array()) {
                    if (s.is_string()) {
                        rules.ordinal_suffixes.push_back(s.as_string());
                    }
                }
            }
            rules.ordinal_units = int_map_filtered(ordinals->find("units"));
            rules.ordinal_teens = int_map_filtered(ordinals->find("teens"));
            rules.ordinal_tens = int_map_filtered(ordinals->find("tens"));
            if (const auto * joiner = ordinals->find("tens_joiner");
                joiner != nullptr && joiner->is_string()) {
                rules.ordinal_joiner = joiner->as_string();
            }
        }
        table.emplace(language, std::move(rules));
    }
    return table;
}

std::string loudr_month_name(int month,
                             const std::string & language,
                             const LoudrDateTable & table) {
    const auto * rules = loudr_find_date_rules(table, language);
    if (month < 1 || month > 12) {
        throw std::runtime_error("loudr dates: no month " + std::to_string(month));
    }
    if (rules == nullptr) {
        throw std::runtime_error("loudr dates: no date grammar for '" + language + "'");
    }
    return rules->months.at(static_cast<size_t>(month - 1));
}

std::string loudr_ordinal_day(int day,
                              const std::string & language,
                              const LoudrDateTable & table,
                              const LoudrGrammarTable & grammar_table,
                              bool oblique) {
    const auto * rules = loudr_find_date_rules(table, language);
    if (rules == nullptr) {
        throw std::runtime_error("loudr dates: no date grammar for '" + language + "'");
    }
    if (day < 1 || day > 31) {
        throw std::runtime_error("loudr dates: not a day of a month");
    }
    if (oblique && !rules->day_words_oblique.empty()) {
        const auto * at = map_get(rules->day_words_oblique, day);
        if (at != nullptr) {
            return *at;
        }
    }
    if (!rules->day_words.empty()) {
        const auto * at = map_get(rules->day_words, day);
        if (at != nullptr) {
            return *at;
        }
    }
    // Cardinal languages: the day is just a number, except the first of the
    // month where it is lexicalised.
    if (day == 1 && !rules->day_one_word.empty()) {
        return rules->day_one_word;
    }
    const auto * grammar = loudr_find_grammar(grammar_table, language);
    if (grammar == nullptr) {
        throw std::runtime_error("loudr dates: no number grammar for '" + language + "'");
    }
    return loudr_cardinal(day, *grammar);
}

namespace {

std::string year_pl(int64_t year, const LoudrDateRules & rules,
                    const LoudrGrammarTable & grammar_table) {
    const auto * grammar = loudr_find_grammar(grammar_table, "pl");
    if (year == 2000 && !rules.year_two_thousand.empty()) {
        return rules.year_two_thousand;
    }
    const int64_t head = year / 100;
    const int64_t rest = year % 100;
    std::string lead = head ? loudr_cardinal(head * 100, *grammar) : std::string();
    if (rest == 0) {
        return lead;
    }
    std::string tail;
    if (const auto * at = map_get(rules.year_teens, rest); at != nullptr) {
        tail = *at;
    } else {
        const int64_t tens = rest / 10;
        const int64_t units = rest % 10;
        std::vector<std::string> words;
        if (const auto * at = map_get(rules.year_tens, tens * 10); at != nullptr && !at->empty()) {
            words.push_back(*at);
        }
        if (const auto * at = map_get(rules.year_units, units); at != nullptr && !at->empty()) {
            words.push_back(*at);
        }
        for (const auto & w : words) {
            if (!tail.empty()) {
                tail += " ";
            }
            tail += w;
        }
    }
    if (lead.empty()) {
        return tail;
    }
    return lead + " " + tail;
}

std::string year_en(int64_t year, const LoudrGrammarTable & grammar_table) {
    const auto * grammar = loudr_find_grammar(grammar_table, "en");
    if ((year == 1000 || year == 2000) || (year >= 2001 && year <= 2009)) {
        return loudr_cardinal(year, *grammar);
    }
    if ((year > 1000 && year < 2000) || year >= 2100) {
        const int64_t century = year / 100;
        const int64_t rest = year % 100;
        if (rest == 0) {
            return loudr_cardinal(century, *grammar) + " hundred";
        }
        if (rest < 10) {
            return loudr_cardinal(century, *grammar) + " oh " + loudr_cardinal(rest, *grammar);
        }
        return loudr_cardinal(century, *grammar) + " " + loudr_cardinal(rest, *grammar);
    }
    if (year >= 2010 && year <= 2099) {
        return "twenty " + loudr_cardinal(year % 100, *grammar);
    }
    return loudr_cardinal(year, *grammar);
}

std::string year_hundreds(int64_t year, const std::string & language,
                          const std::string & join_word, const std::string & century_word,
                          int64_t max_year, const LoudrGrammarTable & grammar_table) {
    const auto * grammar = loudr_find_grammar(grammar_table, language);
    if (year >= 1100 && year <= max_year) {
        const int64_t century = year / 100;
        const int64_t rest = year % 100;
        std::string head = loudr_cardinal(century, *grammar) + century_word;
        if (rest == 0) {
            return head;
        }
        if (join_word == " og ") {
            return head + " og " + loudr_cardinal(rest, *grammar);
        }
        return head + loudr_cardinal(rest, *grammar);
    }
    return loudr_cardinal(year, *grammar);
}

std::string year_no(int64_t year, const LoudrGrammarTable & grammar_table) {
    const auto * grammar = loudr_find_grammar(grammar_table, "no");
    if (year >= 1100 && year <= 1999) {
        const int64_t century = year / 100;
        const int64_t rest = year % 100;
        if (rest == 0) {
            return loudr_cardinal(century, *grammar) + "hundre";
        }
        return loudr_cardinal(century, *grammar) + loudr_cardinal(rest, *grammar);
    }
    return loudr_cardinal(year, *grammar);
}

}  // namespace

std::string loudr_say_year(int64_t year,
                           const std::string & language,
                           const LoudrDateTable & date_table,
                           const LoudrGrammarTable & grammar_table) {
    const auto * rules = loudr_find_date_rules(date_table, language);
    if (rules == nullptr) {
        throw std::runtime_error("loudr dates: no date grammar for '" + language + "'");
    }
    if (rules->year_rule == "pl_ordinal_genitive") {
        return year_pl(year, *rules, grammar_table);
    }
    const auto * grammar = loudr_find_grammar(grammar_table, language);
    if (grammar == nullptr) {
        throw std::runtime_error("loudr dates: no number grammar for '" + language + "'");
    }
    if (rules->year_rule == "en_split") {
        return year_en(year, grammar_table);
    }
    if (rules->year_rule == "de_hundreds") {
        return year_hundreds(year, "de", "", "hundert", 1999, grammar_table);
    }
    if (rules->year_rule == "nl_hundreds") {
        return year_hundreds(year, "nl", "", "honderd", 1999, grammar_table);
    }
    if (rules->year_rule == "sv_hundreds") {
        return year_hundreds(year, "sv", "", "hundra", 2099, grammar_table);
    }
    if (rules->year_rule == "no_split") {
        return year_no(year, grammar_table);
    }
    if (rules->year_rule == "da_long") {
        return year_hundreds(year, "da", " og ", " hundrede", 1999, grammar_table);
    }
    return loudr_cardinal(year, *grammar);
}

namespace {

std::optional<std::string> two_digit_ordinal(int64_t value, const LoudrDateRules & rules,
                                             const LoudrGrammarTable & grammar_table) {
    if (const auto * at = map_get(rules.ordinal_teens, value); at != nullptr) {
        return *at;
    }
    const int64_t tens = value / 10;
    const int64_t units = value % 10;
    if (units == 0) {
        const auto * at = map_get(rules.ordinal_tens, tens * 10);
        return at != nullptr ? std::optional<std::string>(*at) : std::nullopt;
    }
    if (tens == 0) {
        const auto * at = map_get(rules.ordinal_units, units);
        return at != nullptr ? std::optional<std::string>(*at) : std::nullopt;
    }
    // The reference reads the tens in English here and takes the unit word from
    // the language table; ported as written.
    const auto * en = loudr_find_grammar(grammar_table, "en");
    const auto * at = map_get(rules.ordinal_units, units);
    if (en == nullptr || at == nullptr) {
        return std::nullopt;
    }
    return loudr_cardinal(tens * 10, *en) + rules.ordinal_joiner + *at;
}

}  // namespace

std::optional<std::string> loudr_ordinal(int64_t value,
                                         const std::string & language,
                                         const LoudrDateTable & date_table,
                                         const LoudrGrammarTable & grammar_table) {
    const auto * rules = loudr_find_date_rules(date_table, language);
    if (rules == nullptr || rules->ordinal_units.empty()) {
        return std::nullopt;
    }
    if (value < 0) {
        return std::nullopt;
    }
    const int64_t head = value / 100;
    const int64_t rest = value % 100;
    const auto tail = two_digit_ordinal(rest, *rules, grammar_table);
    if (!tail) {
        return std::nullopt;
    }
    if (head == 0) {
        return *tail;
    }
    const auto * grammar = loudr_find_grammar(grammar_table, language);
    if (grammar == nullptr) {
        return std::nullopt;
    }
    const std::string lead = loudr_cardinal(head * 100, *grammar);
    return rest ? lead + " " + *tail : lead;
}

// --- expand_dates / expand_ordinals -------------------------------------------

namespace {

struct DateMatch {
    size_t start = 0;
    size_t end = 0;
    int day = 0;
    int month = 0;
    int year = 0;
    bool has_year = false;
    bool has_t = false;  // ISO: a clock time follows the T separator
};

std::optional<size_t> consume_ws_plus(const std::vector<uint32_t> & text, size_t pos) {
    size_t scan = pos;
    while (scan < text.size() && py_isspace_cp(text[scan])) {
        ++scan;
    }
    return scan > pos ? std::optional<size_t>(scan) : std::nullopt;
}

// Case-insensitive literal match (ASCII fold; month names are ASCII in every
// shipped grammar, folded through utf8proc for safety is overkill here).
bool match_lit_ci(const std::vector<uint32_t> & text, size_t pos, const std::string & literal,
                  size_t & end_out) {
    const std::vector<uint32_t> key = loudr_utf8_to_codepoints(literal);
    if (pos + key.size() > text.size()) {
        return false;
    }
    for (size_t j = 0; j < key.size(); ++j) {
        uint32_t a = key[j];
        uint32_t b = text[pos + j];
        if (a >= 'A' && a <= 'Z') a += 32;
        if (b >= 'A' && b <= 'Z') b += 32;
        if (a != b) {
            return false;
        }
    }
    end_out = pos + key.size();
    return true;
}

bool boundary_ok(const std::vector<uint32_t> & text, size_t pos) {
    // (?<![\w.,:/-])
    if (pos == 0) {
        return true;
    }
    const uint32_t prev = text[pos - 1];
    if (loudr_py_word_char(prev) || prev == '.' || prev == ',' || prev == ':' ||
        prev == '/' || prev == '-') {
        return false;
    }
    return true;
}

// ([0-3]?[0-9]) -- greedy two-digit candidate first, then one digit.
bool read_day(const std::vector<uint32_t> & text, size_t pos, int & day, size_t & len) {
    if (pos + 1 < text.size() && text[pos] >= '0' && text[pos] <= '3' &&
        is_digit_cp(text[pos + 1])) {
        day = static_cast<int>((text[pos] - '0') * 10 + (text[pos + 1] - '0'));
        len = 2;
        return true;
    }
    if (pos < text.size() && is_digit_cp(text[pos])) {
        day = static_cast<int>(text[pos] - '0');
        len = 1;
        return true;
    }
    return false;
}

bool read_month_field(const std::vector<uint32_t> & text, size_t pos, int & month,
                      size_t & len) {
    if (pos + 1 < text.size() && (text[pos] == '0' || text[pos] == '1') &&
        is_digit_cp(text[pos + 1])) {
        month = static_cast<int>((text[pos] - '0') * 10 + (text[pos + 1] - '0'));
        len = 2;
        return true;
    }
    if (pos < text.size() && is_digit_cp(text[pos])) {
        month = static_cast<int>(text[pos] - '0');
        len = 1;
        return true;
    }
    return false;
}

bool read_year(const std::vector<uint32_t> & text, size_t pos, int & year) {
    // [12][0-9]{3}
    if (pos + 4 > text.size()) {
        return false;
    }
    if ((text[pos] != '1' && text[pos] != '2') || !is_digit_cp(text[pos + 1]) ||
        !is_digit_cp(text[pos + 2]) || !is_digit_cp(text[pos + 3])) {
        return false;
    }
    year = static_cast<int>((text[pos] - '0') * 1000 + (text[pos + 1] - '0') * 100 +
                            (text[pos + 2] - '0') * 10 + (text[pos + 3] - '0'));
    return true;
}

// _DOTTED / _SLASHED share the field shape; `sep` is '.' or '/'.
std::optional<DateMatch> scan_dotted_or_slashed(const std::vector<uint32_t> & text, size_t i,
                                                uint32_t sep) {
    if (!boundary_ok(text, i)) {
        return std::nullopt;
    }
    for (int day_len = 2; day_len >= 1; --day_len) {
        int day = 0;
        size_t dl = 0;
        if (!read_day(text, i, day, dl) || static_cast<int>(dl) != day_len) {
            continue;
        }
        const size_t after_day = i + dl;
        if (after_day >= text.size() || text[after_day] != sep) {
            continue;
        }
        for (int month_len = 2; month_len >= 1; --month_len) {
            int month = 0;
            size_t ml = 0;
            if (!read_month_field(text, after_day + 1, month, ml) ||
                static_cast<int>(ml) != month_len) {
                continue;
            }
            const size_t after_month = after_day + 1 + ml;
            if (after_month >= text.size() || text[after_month] != sep) {
                continue;
            }
            int year = 0;
            if (!read_year(text, after_month + 1, year)) {
                continue;
            }
            const size_t end = after_month + 5;
            // \b (dotted) or (?![\w/]) (slashed) after the year.
            bool ok;
            if (sep == '.') {
                ok = end >= text.size() || !loudr_py_word_char(text[end]);
            } else {
                ok = end >= text.size() || !(loudr_py_word_char(text[end]) || text[end] == '/');
            }
            if (!ok) {
                continue;
            }
            DateMatch m;
            m.start = i;
            m.end = end;
            m.day = day;
            m.month = month;
            m.year = year;
            m.has_year = true;
            return m;
        }
    }
    return std::nullopt;
}

std::optional<DateMatch> scan_iso(const std::vector<uint32_t> & text, size_t i) {
    if (!boundary_ok(text, i)) {
        return std::nullopt;
    }
    int year = 0;
    if (!read_year(text, i, year)) {
        return std::nullopt;
    }
    const size_t p = i + 4;
    if (p >= text.size() || text[p] != '-') {
        return std::nullopt;
    }
    if (p + 2 >= text.size() || (text[p + 1] != '0' && text[p + 1] != '1') ||
        !is_digit_cp(text[p + 2])) {
        return std::nullopt;
    }
    const int month = static_cast<int>((text[p + 1] - '0') * 10 + (text[p + 2] - '0'));
    if (p + 3 >= text.size() || text[p + 3] != '-') {
        return std::nullopt;
    }
    if (p + 5 >= text.size() || text[p + 4] < '0' || text[p + 4] > '3' ||
        !is_digit_cp(text[p + 5])) {
        return std::nullopt;
    }
    const int day = static_cast<int>((text[p + 4] - '0') * 10 + (text[p + 5] - '0'));
    const size_t end = p + 6;
    DateMatch m;
    m.start = i;
    m.day = day;
    m.month = month;
    m.year = year;
    m.has_year = true;
    // (T (?=[0-2][0-9]:[0-5][0-9])) | (?![\w-])
    if (end < text.size() && text[end] == 'T' && end + 5 < text.size() &&
        text[end + 1] >= '0' && text[end + 1] <= '2' && is_digit_cp(text[end + 2]) &&
        text[end + 3] == ':' && text[end + 4] >= '0' && text[end + 4] <= '5' &&
        is_digit_cp(text[end + 5])) {
        m.end = end + 1;  // The T is consumed.
        m.has_t = true;
        return m;
    }
    if (end < text.size() && (loudr_py_word_char(text[end]) || text[end] == '-')) {
        return std::nullopt;
    }
    m.end = end;
    return m;
}

std::string spoken_date(int day, int month, const DateMatch & year_info, bool oblique,
                        const std::string & language, const LoudrDateTable & date_table,
                        const LoudrGrammarTable & grammar_table) {
    const auto * rules = loudr_find_date_rules(date_table, language);
    std::vector<std::string> parts;
    parts.push_back(loudr_ordinal_day(day, language, date_table, grammar_table, oblique));
    if (!rules->day_month_infix.empty()) {
        parts.push_back(rules->day_month_infix);
    }
    parts.push_back(loudr_month_name(month, language, date_table));
    if (year_info.has_year) {
        if (!rules->month_year_infix.empty()) {
            parts.push_back(rules->month_year_infix);
        }
        parts.push_back(loudr_say_year(year_info.year, language, date_table, grammar_table));
    }
    std::string out;
    for (const auto & part : parts) {
        if (!out.empty()) {
            out += " ";
        }
        out += part;
    }
    return out;
}

std::string last_word_before(const std::vector<uint32_t> & text, size_t start) {
    // text[:start].rstrip(), then the last whitespace-separated token.
    size_t end = start;
    while (end > 0 && py_isspace_cp(text[end - 1])) {
        --end;
    }
    size_t begin = end;
    while (begin > 0 && !py_isspace_cp(text[begin - 1])) {
        --begin;
    }
    return loudr_codepoints_to_utf8(std::vector<uint32_t>(text.begin() + begin,
                                                          text.begin() + end));
}

std::string strip_punct(const std::string & word) {
    size_t begin = 0;
    size_t end = word.size();
    while (begin < end && (word[begin] == ',' || word[begin] == ';' || word[begin] == ':')) {
        ++begin;
    }
    while (end > begin && (word[end - 1] == ',' || word[end - 1] == ';' || word[end - 1] == ':')) {
        --end;
    }
    return word.substr(begin, end - begin);
}

bool is_oblique(const std::vector<uint32_t> & text, size_t start,
                const std::vector<std::string> & oblique_words) {
    if (oblique_words.empty()) {
        return false;
    }
    const std::string before = last_word_before(text, start);
    if (before.empty()) {
        return false;
    }
    const std::string tail = strip_punct(lower_unicode(before));
    for (const auto & w : oblique_words) {
        if (w == tail) {
            return true;
        }
    }
    return false;
}

bool word_before(const std::vector<uint32_t> & text, size_t start, const std::string & word) {
    const std::string before = last_word_before(text, start);
    if (before.empty()) {
        return false;
    }
    return strip_punct(lower_unicode(before)) == lower_unicode(word);
}

int month_index(const std::string & name, const LoudrDateRules & rules) {
    const std::string lowered = lower_unicode(name);
    for (size_t i = 0; i < rules.months.size(); ++i) {
        if (lower_unicode(rules.months[i]) == lowered) {
            return static_cast<int>(i) + 1;
        }
    }
    return -1;
}

// Try each month name (tuple order, case-insensitive) at `pos`.
bool match_month_name(const std::vector<uint32_t> & text, size_t pos,
                      const LoudrDateRules & rules, int & month, size_t & end) {
    for (size_t idx = 0; idx < rules.months.size(); ++idx) {
        size_t e = 0;
        if (match_lit_ci(text, pos, rules.months[idx], e)) {
            month = static_cast<int>(idx) + 1;
            end = e;
            return true;
        }
    }
    return false;
}

}  // namespace

std::string loudr_expand_dates(const std::string & text_in, const std::string & language,
                               const LoudrDateTable & date_table,
                               const LoudrGrammarTable & grammar_table) {
    const auto * rules = loudr_find_date_rules(date_table, language);
    if (rules == nullptr) {
        return text_in;
    }
    std::vector<std::string> oblique_words;
    for (const auto & w : rules->oblique_triggers) {
        oblique_words.push_back(lower_unicode(w));
    }

    std::vector<uint32_t> text = loudr_utf8_to_codepoints(text_in);
    std::string out;

    auto emit_span = [&](size_t from, size_t to) {
        out.append(loudr_codepoints_to_utf8(
            std::vector<uint32_t>(text.begin() + static_cast<ptrdiff_t>(from),
                                  text.begin() + static_cast<ptrdiff_t>(to))));
    };

    auto run_numeric = [&](int kind) {
        size_t i = 0;
        while (i < text.size()) {
            std::optional<DateMatch> match;
            if (kind == 0) {
                match = scan_iso(text, i);
            } else if (kind == 1) {
                match = scan_dotted_or_slashed(text, i, '.');
            } else {
                match = scan_dotted_or_slashed(text, i, '/');
            }
            if (!match) {
                emit_span(i, i + 1);
                ++i;
                continue;
            }
            const DateMatch & m = *match;
            bool keep = false;
            std::string spoken;
            if (kind == 0) {
                if (!valid_date(m.day, m.month, m.has_year, m.year)) {
                    keep = true;
                } else {
                    spoken = spoken_date(m.day, m.month, m,
                                         is_oblique(text, m.start, oblique_words), language,
                                         date_table, grammar_table);
                    if (m.has_t) {
                        spoken += " ";
                    }
                }
            } else if (kind == 1) {
                if (rules->no_dotted_dates || rules->dotted_is_ambiguous ||
                    !valid_date(m.day, m.month, m.has_year, m.year)) {
                    keep = true;
                } else {
                    spoken = spoken_date(m.day, m.month, m,
                                         is_oblique(text, m.start, oblique_words), language,
                                         date_table, grammar_table);
                }
            } else {
                if ((language == "en" && m.day <= 12) ||
                    !valid_date(m.day, m.month, m.has_year, m.year)) {
                    keep = true;
                } else {
                    spoken = spoken_date(m.day, m.month, m,
                                         is_oblique(text, m.start, oblique_words), language,
                                         date_table, grammar_table);
                }
            }
            if (keep) {
                emit_span(m.start, m.end);
            } else {
                out += spoken;
            }
            i = m.end;
        }
    };

    run_numeric(0);  // ISO
    text = loudr_utf8_to_codepoints(out);
    out.clear();
    run_numeric(1);  // dotted
    text = loudr_utf8_to_codepoints(out);
    out.clear();
    run_numeric(2);  // slashed
    text = loudr_utf8_to_codepoints(out);
    out.clear();

    // --- _textual day-first ----------------------------------------------------
    // (?<![\w])([0-3]?[0-9])\.?(?:\s+infix)?\s+(names)(?:\s+yinfix\s+(YEAR))?(?!\w)
    {
        size_t i = 0;
        while (i < text.size()) {
            bool matched = false;
            size_t match_end = 0;
            DateMatch m;
            m.start = i;
            if (i == 0 || !loudr_py_word_char(text[i - 1])) {
                for (int day_len = 2; day_len >= 1 && !matched; --day_len) {
                    int day = 0;
                    size_t dl = 0;
                    if (!read_day(text, i, day, dl) || static_cast<int>(dl) != day_len) {
                        continue;
                    }
                    size_t pos = i + dl;
                    for (int dot = 1; dot >= 0 && !matched; --dot) {
                        if (dot) {
                            if (pos >= text.size() || text[pos] != '.') {
                                continue;
                            }
                            ++pos;
                        }
                        for (int infix_present = 1; infix_present >= 0 && !matched;
                             --infix_present) {
                            size_t pos2 = pos;
                            if (infix_present && !rules->day_month_infix.empty()) {
                                const auto ws = consume_ws_plus(text, pos2);
                                if (!ws) {
                                    continue;
                                }
                                size_t e = 0;
                                if (!match_lit_ci(text, *ws, rules->day_month_infix, e)) {
                                    continue;
                                }
                                pos2 = e;
                            }
                            const auto ws = consume_ws_plus(text, pos2);
                            if (!ws) {
                                continue;
                            }
                            int month = 0;
                            size_t name_end = 0;
                            if (!match_month_name(text, *ws, *rules, month, name_end)) {
                                continue;
                            }
                            for (int year_present = 1; year_present >= 0 && !matched;
                                 --year_present) {
                                size_t end = name_end;
                                int year = 0;
                                bool has_year = false;
                                if (year_present) {
                                    size_t pos3 = name_end;
                                    if (!rules->month_year_infix.empty()) {
                                        const auto ws2 = consume_ws_plus(text, pos3);
                                        if (ws2) {
                                            size_t e2 = 0;
                                            if (match_lit_ci(text, *ws2,
                                                             rules->month_year_infix, e2)) {
                                                pos3 = e2;
                                            }
                                        }
                                    }
                                    const auto ws3 = consume_ws_plus(text, pos3);
                                    if (!ws3) {
                                        continue;
                                    }
                                    if (!read_year(text, *ws3, year)) {
                                        continue;
                                    }
                                    end = *ws3 + 4;
                                    has_year = true;
                                }
                                if (end < text.size() && loudr_py_word_char(text[end])) {
                                    continue;
                                }
                                // Match: say it.
                                m.day = day;
                                m.month = month;
                                m.year = year;
                                m.has_year = has_year;
                                m.end = end;
                                matched = true;
                                match_end = end;
                                if (!valid_date(m.day, m.month, m.has_year, m.year)) {
                                    out.append(loudr_codepoints_to_utf8(std::vector<uint32_t>(
                                        text.begin() + static_cast<ptrdiff_t>(m.start),
                                        text.begin() + static_cast<ptrdiff_t>(m.end))));
                                } else {
                                    const bool oblique = is_oblique(text, m.start, oblique_words);
                                    if (!rules->day_first_prefix.empty() ||
                                        !rules->day_first_infix.empty()) {
                                        const std::string head =
                                            loudr_ordinal_day(m.day, language, date_table,
                                                              grammar_table, false);
                                        std::vector<std::string> rest;
                                        rest.push_back(loudr_month_name(m.month, language,
                                                                        date_table));
                                        if (m.has_year) {
                                            rest.push_back(loudr_say_year(m.year, language,
                                                                          date_table,
                                                                          grammar_table));
                                        }
                                        std::string joined;
                                        for (const auto & r : rest) {
                                            if (!joined.empty()) {
                                                joined += " ";
                                            }
                                            joined += r;
                                        }
                                        std::string prefix;
                                        if (!rules->day_first_prefix.empty() &&
                                            !word_before(text, m.start, rules->day_first_prefix)) {
                                            prefix = rules->day_first_prefix + " ";
                                        }
                                        const std::string infix =
                                            !rules->day_first_infix.empty()
                                                ? " " + rules->day_first_infix + " "
                                                : " ";
                                        out.append(prefix + head + infix + joined);
                                    } else {
                                        out.append(spoken_date(m.day, m.month, m, oblique,
                                                               language, date_table,
                                                               grammar_table));
                                    }
                                }
                            }
                        }
                    }
                }
            }
            if (matched) {
                i = match_end;
            } else {
                out.append(loudr_codepoints_to_utf8(std::vector<uint32_t>(1, text[i])));
                ++i;
            }
        }
    }

    // --- _textual month-first (English shape only) ------------------------------
    if (!rules->day_first_infix.empty()) {
        // Month-first scans the day-first output, as in the reference.
        text = loudr_utf8_to_codepoints(out);
        out.clear();
        // (?<![\w])(names)\s+([0-3]?[0-9])(?:(?:st|nd|rd|th)\b)?,?(?:\s+(YEAR))?(?!\w)
        size_t i = 0;
        while (i < text.size()) {
            bool matched = false;
            size_t match_end = 0;
            DateMatch m;
            m.start = i;
            if (i == 0 || !loudr_py_word_char(text[i - 1])) {
                for (size_t idx = 0; idx < rules->months.size() && !matched; ++idx) {
                    size_t name_end = 0;
                    if (!match_lit_ci(text, i, rules->months[idx], name_end)) {
                        continue;
                    }
                    const auto ws = consume_ws_plus(text, name_end);
                    if (!ws) {
                        continue;
                    }
                    for (int day_len = 2; day_len >= 1 && !matched; --day_len) {
                        int day = 0;
                        size_t dl = 0;
                        if (!read_day(text, *ws, day, dl) || static_cast<int>(dl) != day_len) {
                            continue;
                        }
                        size_t pos = *ws + dl;
                        // Optional ordinal suffix with \b.
                        bool suffix_failed = false;
                        for (const auto & suffix : rules->ordinal_suffixes) {
                            size_t e = 0;
                            if (match_lit_ci(text, pos, suffix, e)) {
                                // \b after the suffix: next must not be \w.
                                if (e < text.size() && loudr_py_word_char(text[e])) {
                                    suffix_failed = true;
                                    break;
                                }
                                pos = e;
                                break;
                            }
                        }
                        if (suffix_failed) {
                            continue;
                        }
                        // Optional comma.
                        if (pos < text.size() && text[pos] == ',') {
                            ++pos;
                        }
                        for (int year_present = 1; year_present >= 0 && !matched;
                             --year_present) {
                            size_t end = pos;
                            int year = 0;
                            bool has_year = false;
                            if (year_present) {
                                const auto ws2 = consume_ws_plus(text, pos);
                                if (!ws2) {
                                    continue;
                                }
                                if (!read_year(text, *ws2, year)) {
                                    continue;
                                }
                                end = *ws2 + 4;
                                has_year = true;
                            }
                            if (end < text.size() && loudr_py_word_char(text[end])) {
                                continue;
                            }
                            m.day = day;
                            m.month = static_cast<int>(idx) + 1;
                            m.year = year;
                            m.has_year = has_year;
                            m.end = end;
                            matched = true;
                            match_end = end;
                            if (!valid_date(m.day, m.month, m.has_year, m.year)) {
                                out.append(loudr_codepoints_to_utf8(std::vector<uint32_t>(
                                    text.begin() + static_cast<ptrdiff_t>(m.start),
                                    text.begin() + static_cast<ptrdiff_t>(m.end))));
                            } else {
                                std::vector<std::string> parts;
                                parts.push_back(loudr_month_name(m.month, language, date_table));
                                parts.push_back(loudr_ordinal_day(m.day, language, date_table,
                                                                  grammar_table, false));
                                if (m.has_year) {
                                    parts.push_back(loudr_say_year(m.year, language, date_table,
                                                                   grammar_table));
                                }
                                std::string joined;
                                for (const auto & p : parts) {
                                    if (!joined.empty()) {
                                        joined += " ";
                                    }
                                    joined += p;
                                }
                                out.append(joined);
                            }
                        }
                    }
                }
            }
            if (matched) {
                i = match_end;
            } else {
                out.append(loudr_codepoints_to_utf8(std::vector<uint32_t>(1, text[i])));
                ++i;
            }
        }
    }

    return out;
}

std::string loudr_expand_ordinals(const std::string & text_in, const std::string & language,
                                  const LoudrDateTable & date_table,
                                  const LoudrGrammarTable & grammar_table) {
    const auto * rules = loudr_find_date_rules(date_table, language);
    if (rules == nullptr || rules->ordinal_suffixes.empty()) {
        return text_in;
    }
    std::vector<uint32_t> text = loudr_utf8_to_codepoints(text_in);
    std::string out;
    size_t i = 0;
    while (i < text.size()) {
        // \b([0-9]+)(suffixes)\b -- \b before digits: previous not \w.
        const bool boundary = i == 0 || !loudr_py_word_char(text[i - 1]);
        bool matched = false;
        if (boundary && is_digit_cp(text[i])) {
            size_t digits = 0;
            while (i + digits < text.size() && is_digit_cp(text[i + digits])) {
                ++digits;
            }
            for (size_t d = digits; d >= 1 && !matched; --d) {
                const size_t suffix_pos = i + d;
                for (const auto & suffix : rules->ordinal_suffixes) {
                    size_t e = 0;
                    if (!match_lit_ci(text, suffix_pos, suffix, e)) {
                        continue;
                    }
                    // \b after the suffix (a letter): next must not be \w.
                    if (e < text.size() && loudr_py_word_char(text[e])) {
                        continue;
                    }
                    const std::string number = loudr_codepoints_to_utf8(std::vector<uint32_t>(
                        text.begin() + static_cast<ptrdiff_t>(i),
                        text.begin() + static_cast<ptrdiff_t>(suffix_pos)));
                    const int64_t value = std::stoll(number);
                    const auto said = loudr_ordinal(value, language, date_table, grammar_table);
                    if (said) {
                        out.append(*said);
                    } else {
                        // group(0): the digits and the suffix both stay.
                        out.append(loudr_codepoints_to_utf8(std::vector<uint32_t>(
                            text.begin() + static_cast<ptrdiff_t>(i),
                            text.begin() + static_cast<ptrdiff_t>(e))));
                    }
                    i = e;
                    matched = true;
                    break;
                }
            }
        }
        if (!matched) {
            out.append(loudr_codepoints_to_utf8(std::vector<uint32_t>(1, text[i])));
            ++i;
        }
    }
    return out;
}
}  // namespace engine::community_models::loudr::components
