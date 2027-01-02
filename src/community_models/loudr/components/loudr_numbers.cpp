// Port of loudkit's frontend/numbers.py. See loudr_numbers.h for the module
// contract. The scanner emulates Python's re.sub semantics (left-to-right,
// non-overlapping, backtracking) on codepoints; the \w boundary classes use
// utf8proc so Unicode word characters behave like Python's.
#include "loudr_chunking.h"
#include "loudr_numbers.h"

#include "engine/framework/io/json.h"
#include "utf8proc.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <functional>
#include <stdexcept>
#include <string_view>

namespace engine::community_models::loudr::components {

namespace {

using io::json::Value;

bool is_ascii_digit(uint32_t c) { return c >= '0' && c <= '9'; }

int64_t to_i64(const std::string & s) {
    try {
        return std::stoll(s);
    } catch (...) {
        throw std::runtime_error("loudr number grammar: bad integer '" + s + "'");
    }
}

std::string require_str(const Value & v, const std::string & what) {
    if (!v.is_string()) {
        throw std::runtime_error("loudr number grammar field '" + what + "' must be a string");
    }
    return v.as_string();
}

bool require_bool_field(const Value & v, const std::string & what) {
    if (!v.is_bool()) {
        throw std::runtime_error("loudr number grammar field '" + what + "' must be a bool");
    }
    return v.as_bool();
}

std::vector<std::string> string_list(const Value & v, const std::string & what) {
    if (!v.is_array()) {
        throw std::runtime_error("loudr number grammar field '" + what + "' must be a list");
    }
    std::vector<std::string> out;
    out.reserve(v.as_array().size());
    for (const auto & item : v.as_array()) {
        out.push_back(require_str(item, what));
    }
    return out;
}

// dict[str, str] -> sorted-by-key pairs (Python sorts unit_words and
// hundreds_gendered; abbreviations sorts by -len at use time).
std::vector<std::pair<std::string, std::string>> string_map(const Value * vp,
                                                            const std::string & what) {
    std::vector<std::pair<std::string, std::string>> out;
    if (vp == nullptr || vp->is_null()) {
        return out;
    }
    const Value & v = *vp;
    if (!v.is_object()) {
        throw std::runtime_error("loudr number grammar field '" + what + "' must be an object");
    }
    for (const auto & [key, item] : v.as_object()) {
        out.emplace_back(key, require_str(item, what));
    }
    std::sort(out.begin(), out.end());
    return out;
}

// dict[str(int), str] -> int-sorted pairs.
std::vector<std::pair<int64_t, std::string>> int_keyed_map(const Value * vp,
                                                           const std::string & what) {
    std::vector<std::pair<int64_t, std::string>> out;
    if (vp == nullptr || vp->is_null()) {
        return out;
    }
    const Value & v = *vp;
    if (!v.is_object()) {
        throw std::runtime_error("loudr number grammar field '" + what + "' must be an object");
    }
    for (const auto & [key, item] : v.as_object()) {
        out.emplace_back(to_i64(key), require_str(item, what));
    }
    std::sort(out.begin(), out.end());
    return out;
}

std::string str_or(const Value & object, const std::string & key, const std::string & fallback) {
    const auto * v = object.find(key);
    return v != nullptr && v->is_string() ? v->as_string() : fallback;
}

bool bool_or(const Value & object, const std::string & key, bool fallback) {
    const auto * v = object.find(key);
    return v != nullptr && v->is_bool() ? v->as_bool() : fallback;
}

int64_t int_or(const Value & object, const std::string & key, int64_t fallback) {
    const auto * v = object.find(key);
    return v != nullptr && v->is_number() ? v->as_i64() : fallback;
}

// --- composition (cardinal/_compose/_scale_group/...) -----------------------

std::string scale_word(int64_t count, const std::vector<std::string> & forms) {
    if (forms.size() == 1 || count == 1) {
        return forms.at(0);
    }
    if (forms.size() == 2) {
        return forms.at(1);
    }
    const int64_t last_two = count % 100;
    const int64_t last = count % 10;
    if (last >= 2 && last <= 4 && !(last_two >= 12 && last_two <= 14)) {
        return forms.at(1);
    }
    return forms.at(2);
}

struct CompositionContext {
    const LoudrNumberGrammar * grammar = nullptr;
    const std::string * gender = nullptr;
};

std::string compose(int64_t value, const CompositionContext & ctx, bool as_multiplier = false);

const std::pair<int64_t, std::string> * find_form(
    const std::vector<std::pair<int64_t, std::string>> & table,
    int64_t value) {
    for (const auto & entry : table) {
        if (entry.first == value) {
            return &entry;
        }
    }
    return nullptr;
}

// gendered(): the form `value` takes in `gender`, or nothing when the language
// does not inflect it.
std::optional<std::string> gendered_form(
    const LoudrNumberGrammar & g,
    int64_t value,
    const std::string * gender,
    const std::string & position) {
    if (gender == nullptr) {
        return std::nullopt;
    }
    std::string scope = "always";
    if (const auto * at = find_form(g.gender_scopes, value)) {
        scope = at->second;
    }
    if (scope == "standalone" && position != "standalone") {
        return std::nullopt;
    }
    if (scope == "outside_tens" && position == "tens_pair") {
        return std::nullopt;
    }
    for (const auto & [name, forms] : g.genders) {
        if (name != *gender) {
            continue;
        }
        if (const auto * at = find_form(forms, value)) {
            return at->second;
        }
    }
    return std::nullopt;
}

std::string unit_word_form(
    int64_t value,
    const LoudrNumberGrammar & g,
    const std::string * gender,
    bool as_multiplier) {
    auto agreed = gendered_form(g, value, gender, as_multiplier ? "tens_pair" : "tail");
    if (agreed) {
        return *agreed;
    }
    if (as_multiplier) {
        if (const auto * combining = find_form(g.combining_ones, value)) {
            return combining->second;
        }
    }
    return g.ones.at(static_cast<size_t>(value));
}

std::string below_hundred(
    int64_t value,
    const LoudrNumberGrammar & g,
    const std::string * gender,
    bool as_multiplier = false) {
    auto fixed = gendered_form(g, value, gender, "tail");
    if (!fixed) {
        fixed = [&]() -> std::optional<std::string> {
            if (const auto * listed = find_form(g.exceptions, value)) {
                return listed->second;
            }
            return std::nullopt;
        }();
    }
    if (fixed) {
        return *fixed;
    }
    if (value < 10) {
        return unit_word_form(value, g, gender, as_multiplier);
    }
    if (value < 20) {
        return g.teens.at(static_cast<size_t>(value - 10));
    }
    const int64_t ten = value / 10;
    const int64_t unit = value % 10;
    std::string ten_word;
    if (auto agreed = gendered_form(g, ten * 10, gender, "tail")) {
        ten_word = *agreed;
    } else {
        ten_word = g.tens.at(static_cast<size_t>(ten - 2));
    }
    if (unit == 0) {
        return ten_word;
    }
    const std::string unit_text = unit_word_form(unit, g, gender, true);
    std::string joiner = g.unit_tens_joiner;
    if (const auto * override = find_form(g.tens_joiner_exceptions, value)) {
        joiner = override->second;
    }
    if (g.units_before_tens) {
        return unit_text + joiner + ten_word;
    }
    return ten_word + joiner + unit_text;
}

std::string hundreds_group(
    int64_t value,
    const LoudrNumberGrammar & g,
    const std::string * gender) {
    const int64_t count = value / 100;
    const int64_t rest = value % 100;
    std::vector<std::string> parts;
    const std::vector<std::string> * hundreds = &g.hundreds;
    if (gender != nullptr) {
        for (const auto & [name, forms] : g.hundreds_gendered) {
            if (name == *gender) {
                hundreds = &forms;
                break;
            }
        }
    }
    if (!hundreds->empty()) {
        parts.push_back(hundreds->at(static_cast<size_t>(count - 1)));
    } else if (count == 1 && !g.one_before_hundred) {
        parts.push_back(g.hundred);
    } else {
        parts.push_back(compose(count, CompositionContext{&g, nullptr}, true));
        if (count > 1 && rest == 0 && !g.hundred_plural_final.empty()) {
            parts.push_back(g.hundred_plural_final);
        } else {
            parts.push_back(g.hundred);
        }
    }
    if (rest != 0) {
        if (!g.hundred_joiner.empty()) {
            parts.push_back(g.hundred_joiner);
        }
        parts.push_back(below_hundred(rest, g, gender));
    }
    std::string out;
    for (const auto & part : parts) {
        if (part.empty()) {
            continue;
        }
        if (!out.empty()) {
            out += g.word_join;
        }
        out += part;
    }
    return out;
}

std::string scale_group(
    int64_t value,
    const LoudrScale & scale,
    const LoudrNumberGrammar & g,
    const std::string * gender) {
    const int64_t count = value / scale.value;
    const int64_t rest = value % scale.value;
    const std::string join = scale.separate ? " " : g.word_join;
    std::string link_default = !scale.link.empty()
                                   ? scale.link
                                   : (scale.separate ? " " : g.word_join);
    std::string head;
    if (count == 1 && scale.one_word != "~") {
        head = scale.one_word.empty()
                   ? scale_word(1, scale.forms)
                   : scale.one_word + join + scale_word(1, scale.forms);
    } else {
        const std::string * multiplier_gender = nullptr;
        if (!scale.multiplier_gender.empty()) {
            multiplier_gender = &scale.multiplier_gender;
        } else if (scale.multiplier_agrees && gender != nullptr) {
            multiplier_gender = gender;
        }
        const std::string multiplier = compose(count, CompositionContext{&g, multiplier_gender}, true);
        head = multiplier + join + scale_word(count, scale.forms);
    }
    if (rest == 0) {
        return head;
    }
    const bool round_hundreds =
        g.scale_joiner_on_round_hundreds && rest >= 100 && rest % 100 == 0;
    std::string link;
    if (!scale.small_joiner.empty() && (rest < 100 || round_hundreds)) {
        link = " " + scale.small_joiner + " ";
    } else if (rest >= 100 && count >= 100 && !g.scale_large_joiner.empty()) {
        link = g.scale_large_joiner;
    } else {
        link = link_default;
    }
    return head + link + compose(rest, CompositionContext{&g, gender});
}

std::string compose(int64_t value, const CompositionContext & ctx, bool as_multiplier) {
    const LoudrNumberGrammar & g = *ctx.grammar;
    if (const auto * listed = find_form(g.exceptions, value)) {
        return listed->second;
    }
    if (value < 100) {
        return below_hundred(value, g, ctx.gender, as_multiplier);
    }
    for (const auto & scale : g.scales) {
        if (value >= scale.value) {
            return scale_group(value, scale, g, ctx.gender);
        }
    }
    return hundreds_group(value, g, ctx.gender);
}

// --- digit-run scanner (expand) ----------------------------------------------

// _is_number: whether a digit run is a quantity rather than dotted digits.
bool is_number_literal(const std::string & literal, const LoudrNumberGrammar & g) {
    const std::string grouping = g.decimal_separator == "." ? "," : ".";
    const auto split_at = literal.find(g.decimal_separator);
    std::string whole = literal;
    std::string fraction;
    bool has_fraction = false;
    if (split_at != std::string::npos) {
        whole = literal.substr(0, split_at);
        fraction = literal.substr(split_at + g.decimal_separator.size());
        has_fraction = true;
    }
    if (fraction.find(grouping) != std::string::npos ||
        fraction.find(g.decimal_separator) != std::string::npos) {
        return false;
    }
    std::vector<std::string> segments;
    size_t from = 0;
    while (true) {
        const size_t at = whole.find(grouping, from);
        if (at == std::string::npos) {
            segments.push_back(whole.substr(from));
            break;
        }
        segments.push_back(whole.substr(from, at - from));
        from = at + grouping.size();
    }
    if (segments.size() == 1) {
        return true;
    }
    bool all_three = true;
    for (size_t i = 1; i < segments.size(); ++i) {
        if (segments[i].size() != 3) {
            all_three = false;
            break;
        }
    }
    if (all_three && segments[0].size() >= 1 && segments[0].size() <= 3) {
        return true;
    }
    return segments.size() == 2 && !has_fraction;
}

std::vector<std::string> digit_by_digit(
    const std::string & digits,
    const LoudrNumberGrammar & g,
    const std::string * gender) {
    std::vector<std::string> out;
    for (const char c : digits) {
        out.push_back(loudr_cardinal(static_cast<int64_t>(c - '0'), g, gender));
    }
    return out;
}

std::string say_integer(
    const std::string & digits,
    const LoudrNumberGrammar & g,
    const std::string * gender) {
    if (digits.size() > 1 && digits.front() == '0') {
        std::string out;
        for (const auto & word : digit_by_digit(digits, g, gender)) {
            if (!out.empty()) {
                out += " ";
            }
            out += word;
        }
        return out;
    }
    // Past the largest scale: refuse -> digit by digit (the caller's fallback).
    const int64_t ceiling =
        g.scales.empty() ? 1000 : g.scales.front().value * 1000;
    bool too_big = false;
    for (const char c : digits) {
        if (!is_ascii_digit(static_cast<uint32_t>(c))) {
            too_big = true;
            break;
        }
    }
    int64_t value = 0;
    if (!too_big) {
        // Overflow guard: int() in Python is unbounded; cardinal() refuses past
        // the ceiling, and any value above ~1e18 would overflow here too.
        std::string stripped = digits;
        size_t start = 0;
        while (start + 1 < stripped.size() && stripped[start] == '0') {
            ++start;
        }
        stripped = stripped.substr(start);
        if (stripped.size() > 19) {
            too_big = true;
        } else {
            try {
                value = std::stoll(stripped);
            } catch (...) {
                too_big = true;
            }
        }
    }
    if (too_big || std::abs(value) >= ceiling) {
        std::string out;
        for (const auto & word : digit_by_digit(digits, g, gender)) {
            if (!out.empty()) {
                out += " ";
            }
            out += word;
        }
        return out;
    }
    return loudr_cardinal(value, g, gender);
}

std::string say_number(
    const std::string & literal,
    const LoudrNumberGrammar & g,
    const std::string * gender) {
    const std::string grouping = g.decimal_separator == "." ? "," : ".";
    const auto split_at = literal.find(g.decimal_separator);
    std::string whole = literal;
    std::string fraction;
    bool has_fraction = false;
    if (split_at != std::string::npos) {
        whole = literal.substr(0, split_at);
        fraction = literal.substr(split_at + g.decimal_separator.size());
        has_fraction = true;
    }
    (void)has_fraction;
    std::vector<std::string> segments;
    {
        size_t from = 0;
        while (true) {
            const size_t at = whole.find(grouping, from);
            if (at == std::string::npos) {
                segments.push_back(whole.substr(from));
                break;
            }
            segments.push_back(whole.substr(from, at - from));
            from = at + grouping.size();
        }
    }
    if (segments.size() > 1) {
        bool all_three = true;
        for (size_t i = 1; i < segments.size(); ++i) {
            if (segments[i].size() != 3) {
                all_three = false;
                break;
            }
        }
        std::string joined;
        for (const auto & segment : segments) {
            joined += segment;
        }
        if (all_three) {
            whole = joined;
        } else if (fraction.empty() && segments.size() == 2) {
            whole = segments[0];
            fraction = segments[1];
        } else {
            whole = joined;
        }
    }
    // fraction.replace(grouping, "")
    std::string cleaned;
    for (size_t i = 0; i < fraction.size();) {
        if (fraction.compare(i, grouping.size(), grouping) == 0) {
            i += grouping.size();
            continue;
        }
        cleaned.push_back(fraction[i]);
        ++i;
    }
    fraction = cleaned;

    std::vector<std::string> parts;
    parts.push_back(say_integer(whole, g, gender));
    if (!fraction.empty()) {
        parts.push_back(g.decimal_word);
        for (const auto & word : digit_by_digit(fraction, g, gender)) {
            parts.push_back(word);
        }
    }
    std::string out;
    for (const auto & part : parts) {
        if (part.empty()) {
            continue;
        }
        if (!out.empty()) {
            out += " ";
        }
        out += part;
    }
    return out;
}

// _glued_to_a_word / _glued_forward / _truncated_by_a_fraction / group walks.

bool starts_a_group(const std::vector<uint32_t> & text, size_t i) {
    return i + 3 <= text.size() && is_ascii_digit(text[i]) && is_ascii_digit(text[i + 1]) &&
           is_ascii_digit(text[i + 2]);
}

bool continues_a_group(const std::vector<uint32_t> & text, size_t i) {
    if (!starts_a_group(text, i)) {
        return false;
    }
    const size_t after = i + 3;
    return after >= text.size() || !is_ascii_digit(text[after]);
}

bool glued_to_a_word(const std::vector<uint32_t> & text, size_t start) {
    size_t i = start;
    while (i > 0) {
        const uint32_t previous = text[i - 1];
        if (loudr_py_alnum_char(previous) || previous == '_' || previous == '.' ||
            previous == ',' || previous == '-' || previous == '+') {
            --i;
        } else if (previous == ' ' && i >= 2 && is_ascii_digit(text[i - 2]) &&
                   continues_a_group(text, i)) {
            --i;
        } else {
            return false;
        }
        if (loudr_py_alpha_char(text[i])) {
            return true;
        }
    }
    return false;
}

bool glued_forward(const std::vector<uint32_t> & text, size_t end) {
    size_t i = end;
    while (i < text.size()) {
        const uint32_t c = text[i];
        if (loudr_py_alnum_char(c) || c == '_' || c == '.' || c == ',' || c == '-' || c == '+') {
            if (loudr_py_alpha_char(c)) {
                return true;
            }
            ++i;
        } else if (c == ' ' && i >= 1 && is_ascii_digit(text[i - 1]) && starts_a_group(text, i + 1)) {
            ++i;
        } else {
            return false;
        }
    }
    return false;
}

bool truncated_by_a_fraction(const std::vector<uint32_t> & text, size_t end) {
    return end + 1 < text.size() && (text[end] == '.' || text[end] == ',') &&
           is_ascii_digit(text[end + 1]);
}

// One _DIGIT_RUN match, with Python's backtracking order:
//   sign? ( group-form | plain-run ) fraction* (?![\w])
// The group form is tried first (hundreds digits, then as many " ddd" groups
// as fit with the internal (?! ?[0-9]) lookahead), then the plain run; the
// fraction is greedy and drops whole groups from the right when the trailing
// \w lookahead fails; the whole shrinks only when the fraction is empty.
struct DigitRunMatch {
    size_t start = 0;
    size_t end = 0;  // exclusive
    size_t sign_end = 0;
    size_t whole_end = 0;
    size_t fraction_end = 0;
    bool has_sign = false;
};

bool trailing_word_ok(const std::vector<uint32_t> & text, size_t end) {
    return end >= text.size() || !loudr_py_word_char(text[end]);
}

// Try the group form at `pos`; on success append the span to candidates in
// backtracking order (longest first). Returns the number of candidates added.
void group_form_candidates(
    const std::vector<uint32_t> & text,
    size_t pos,
    std::vector<std::pair<size_t, size_t>> & out) {
    // [0-9]{1,3}: hundreds digits at pos, longest first.
    size_t digits = 0;
    while (digits < 3 && pos + digits < text.size() && is_ascii_digit(text[pos + digits])) {
        ++digits;
    }
    for (size_t h = digits; h >= 1; --h) {
        const size_t after_head = pos + h;
        // (?: [0-9]{3})+ : as many groups as fit.
        std::vector<size_t> group_ends;
        size_t scan = after_head;
        while (scan + 4 <= text.size() && text[scan] == ' ' && is_ascii_digit(text[scan + 1]) &&
               is_ascii_digit(text[scan + 2]) && is_ascii_digit(text[scan + 3])) {
            scan += 4;
            group_ends.push_back(scan);
        }
        // The internal lookahead (?! ?[0-9]) is checked after each group count,
        // largest first; every count that passes becomes a candidate in engine
        // order (the engine tries them as the fraction/trailing backtrack).
        for (size_t k = group_ends.size(); k >= 1; --k) {
            const size_t end = group_ends[k - 1];
            // (?! ?[0-9]): not followed by an optional space then a digit.
            bool blocked = false;
            if (end < text.size()) {
                if (is_ascii_digit(text[end])) {
                    blocked = true;
                } else if (text[end] == ' ' && end + 1 < text.size() &&
                           is_ascii_digit(text[end + 1])) {
                    blocked = true;
                }
            }
            if (!blocked) {
                out.emplace_back(after_head, end);
            }
        }
    }
}

std::optional<DigitRunMatch> match_digit_run(
    const std::vector<uint32_t> & text,
    size_t i) {
    // (?<![\w])
    if (i > 0 && loudr_py_word_char(text[i - 1])) {
        return std::nullopt;
    }
    // (- (?=[0-9]))?
    size_t pos = i;
    bool has_sign = false;
    size_t sign_end = i;
    if (i < text.size() && text[i] == '-' && i + 1 < text.size() &&
        is_ascii_digit(text[i + 1])) {
        has_sign = true;
        // The sign group is the '-' alone; the digit lookahead is zero-width.
        sign_end = i + 1;
        pos = i + 1;
    }
    if (pos >= text.size() || !is_ascii_digit(text[pos])) {
        return std::nullopt;
    }

    // Whole candidates in backtracking order: group form first, then plain.
    std::vector<std::pair<size_t, size_t>> whole_candidates;  // (whole_start, whole_end)
    {
        std::vector<std::pair<size_t, size_t>> grouped;
        group_form_candidates(text, pos, grouped);
        for (const auto & candidate : grouped) {
            whole_candidates.emplace_back(pos, candidate.second);
        }
    }
    // Plain [0-9]+, longest first.
    size_t plain_digits = 0;
    while (pos + plain_digits < text.size() && is_ascii_digit(text[pos + plain_digits])) {
        ++plain_digits;
    }
    for (size_t d = plain_digits; d >= 1; --d) {
        whole_candidates.emplace_back(pos, pos + d);
    }

    for (const auto & [whole_start, whole_end] : whole_candidates) {
        // Greedy fraction: ([.,][0-9]+)*
        std::vector<size_t> fraction_ends;
        size_t scan = whole_end;
        while (scan < text.size() && (text[scan] == '.' || text[scan] == ',') &&
               scan + 1 < text.size() && is_ascii_digit(text[scan + 1])) {
            ++scan;
            while (scan < text.size() && is_ascii_digit(text[scan])) {
                ++scan;
            }
            fraction_ends.push_back(scan);
        }
        // All groups, then one dropped at a time, then the empty fraction.
        for (size_t k = fraction_ends.size();; --k) {
            const size_t fraction_end = k == 0 ? whole_end : fraction_ends[k - 1];
            if (trailing_word_ok(text, fraction_end)) {
                DigitRunMatch match;
                match.start = i;
                match.end = fraction_end;
                match.has_sign = has_sign;
                match.sign_end = sign_end;
                match.whole_end = whole_end;
                match.fraction_end = fraction_end;
                return match;
            }
            if (k == 0) {
                break;
            }
        }
    }
    return std::nullopt;
}

}  // namespace

// --- public surface -----------------------------------------------------------

bool loudr_py_word_char(uint32_t codepoint) {
    if (codepoint == '_') {
        return true;
    }
    return loudr_py_alnum_char(codepoint);
}

bool loudr_py_alpha_char(uint32_t codepoint) {
    const int category = utf8proc_category(static_cast<utf8proc_int32_t>(codepoint));
    return category == UTF8PROC_CATEGORY_LU || category == UTF8PROC_CATEGORY_LL ||
           category == UTF8PROC_CATEGORY_LT || category == UTF8PROC_CATEGORY_LM ||
           category == UTF8PROC_CATEGORY_LO;
}

bool loudr_py_upper_char(uint32_t codepoint) {
    return utf8proc_category(static_cast<utf8proc_int32_t>(codepoint)) == UTF8PROC_CATEGORY_LU;
}

bool loudr_py_space_char(uint32_t codepoint) {
    return codepoint == ' ' || codepoint == '\t' || codepoint == '\n' || codepoint == '\r' ||
           codepoint == 0x0B || codepoint == 0x0C || codepoint == 0x85 ||
           (codepoint >= 0x2000 && codepoint <= 0x200A) || codepoint == 0x1680 ||
           codepoint == 0x2028 || codepoint == 0x2029 || codepoint == 0x202F ||
           codepoint == 0x205F || codepoint == 0x3000 || codepoint == 0x00A0;
}

bool loudr_py_alnum_char(uint32_t codepoint) {
    if (loudr_py_alpha_char(codepoint)) {
        return true;
    }
    const int category = utf8proc_category(static_cast<utf8proc_int32_t>(codepoint));
    return category == UTF8PROC_CATEGORY_ND || category == UTF8PROC_CATEGORY_NL ||
           category == UTF8PROC_CATEGORY_NO;
}

const LoudrNumberGrammar * loudr_find_grammar(const LoudrGrammarTable & table,
                                              const std::string & language) {
    const auto it = table.find(language);
    return it == table.end() ? nullptr : &it->second;
}

std::string loudr_cardinal(int64_t value, const LoudrNumberGrammar & grammar) {
    return loudr_cardinal(value, grammar, nullptr);
}

std::string loudr_cardinal(int64_t value,
                           const LoudrNumberGrammar & grammar,
                           const std::string * gender) {
    const int64_t ceiling = grammar.scales.empty() ? 1000 : grammar.scales.front().value * 1000;
    if (std::llabs(value) >= ceiling) {
        throw std::runtime_error(
            "loudr: value past the largest scale the grammar has a word for");
    }
    if (value < 0) {
        return grammar.minus_word + " " + loudr_cardinal(-value, grammar, gender);
    }
    auto standalone = gendered_form(grammar, value, gender, "standalone");
    if (standalone) {
        return *standalone;
    }
    return compose(value, CompositionContext{&grammar, gender});
}

std::string loudr_expand_numbers(const std::string & text_in,
                                 const LoudrNumberGrammar & grammar) {
    std::vector<uint32_t> text = loudr_utf8_to_codepoints(text_in);

    // _UNICODE_MINUS: U+2212 and U+2010 before a digit fold to ASCII '-'.
    for (size_t i = 0; i < text.size(); ++i) {
        if ((text[i] == 0x2212 || text[i] == 0x2010) && i + 1 < text.size() &&
            is_ascii_digit(text[i + 1])) {
            text[i] = '-';
        }
    }

    auto emit_char = [](std::string & out, uint32_t cp) {
        out.append(loudr_codepoints_to_utf8(std::vector<uint32_t>(1, cp)));
    };

    // _PHONE_RUN first: \+[0-9][0-9 ]*[0-9], glued guards, >= 8 digits.
    {
        std::string out;
        size_t i = 0;
        while (i < text.size()) {
            if (text[i] == '+' && i + 1 < text.size() && is_ascii_digit(text[i + 1])) {
                size_t scan = i + 1;
                while (scan < text.size() &&
                       (is_ascii_digit(text[scan]) || text[scan] == ' ')) {
                    ++scan;
                }
                // The pattern must end on a digit: trim trailing spaces.
                while (scan > i + 1 && !is_ascii_digit(text[scan - 1])) {
                    --scan;
                }
                if (scan > i + 1 && is_ascii_digit(text[scan - 1]) && scan - 1 >= i + 1 &&
                    !glued_to_a_word(text, i) && !glued_forward(text, scan)) {
                    std::string digits;
                    for (size_t j = i; j < scan; ++j) {
                        if (is_ascii_digit(text[j])) {
                            digits.push_back(static_cast<char>(text[j]));
                        }
                    }
                    if (digits.size() >= 8) {
                        std::string spoken;
                        for (const auto & word : digit_by_digit(digits, grammar, nullptr)) {
                            if (!spoken.empty()) {
                                spoken += " ";
                            }
                            spoken += word;
                        }
                        out.append(spoken);
                        i = scan;
                        continue;
                    }
                }
            }
            emit_char(out, text[i]);
            ++i;
        }
        text = loudr_utf8_to_codepoints(out);
    }

    // _DIGIT_RUN with say().
    {
        std::string out;
        size_t i = 0;
        while (i < text.size()) {
            const auto match = match_digit_run(text, i);
            if (!match) {
                emit_char(out, text[i]);
                ++i;
                continue;
            }
            if (glued_to_a_word(text, match->start) || glued_forward(text, match->end) ||
                truncated_by_a_fraction(text, match->end)) {
                emit_char(out, text[i]);
                ++i;
                continue;
            }
            // Groups: sign, whole (spaces removed), fraction.
            std::string whole;
            for (size_t j = (match->has_sign ? match->sign_end : match->start); j < match->whole_end;
                 ++j) {
                if (text[j] == ' ') {
                    continue;
                }
                whole.push_back(static_cast<char>(text[j]));
            }
            std::string fraction;
            for (size_t j = match->whole_end; j < match->fraction_end; ++j) {
                // Separators stay: _is_number/_say_number resolve them.
                fraction.push_back(static_cast<char>(text[j]));
            }
            const std::string literal = whole + fraction;
            std::string replacement;
            if (!is_number_literal(literal, grammar)) {
                replacement.assign(loudr_codepoints_to_utf8(
                    std::vector<uint32_t>(text.begin() + static_cast<ptrdiff_t>(match->start),
                                          text.begin() + static_cast<ptrdiff_t>(match->end))));
            } else {
                replacement = say_number(literal, grammar, nullptr);
                if (match->has_sign) {
                    replacement = grammar.minus_word + " " + replacement;
                }
            }
            out.append(replacement);
            i = match->end;
        }
        text = loudr_utf8_to_codepoints(out);
    }

    return loudr_codepoints_to_utf8(text);
}

// --- expand_roman_numerals ----------------------------------------------------

namespace {

// _ROMAN_CANONICAL: (X{0,3})(IX|IV|V?I{0,3}) fullmatch. Returns the X-run and
// tail groups, or nothing when the numeral is not canonical (so only numerals
// up to XXXIX expand; L/C/D/M forms are left alone).
bool roman_split(const std::string & s, size_t & tens, std::string & tail) {
    size_t i = 0;
    while (i < s.size() && s[i] == 'X') {
        ++i;
    }
    if (i > 3) {
        return false;
    }
    tens = i;
    tail = s.substr(i);
    if (tail == "IX" || tail == "IV") {
        return true;
    }
    size_t j = 0;
    if (j < tail.size() && tail[j] == 'V') {
        ++j;
    }
    size_t is = 0;
    while (j + is < tail.size() && tail[j + is] == 'I') {
        ++is;
    }
    return j + is == tail.size() && is <= 3;
}

int64_t roman_units(const std::string & tail) {
    if (tail == "IX") {
        return 9;
    }
    if (tail == "IV") {
        return 4;
    }
    return (tail.size() >= 1 && tail[0] == 'V' ? 5 : 0) +
           static_cast<int64_t>(std::count(tail.begin(), tail.end(), 'I'));
}

}  // namespace

std::string loudr_expand_roman_numerals(const std::string & text_in,
                                        const LoudrNumberGrammar & grammar) {
    std::vector<uint32_t> text = loudr_utf8_to_codepoints(text_in);
    std::string out;
    size_t i = 0;
    while (i < text.size()) {
        const uint32_t c = text[i];
        // (?<![0-9A-Za-z])([IVX]{2,}) -- ASCII-only classes, uppercase run.
        const bool is_roman = c >= 'I' && c <= 'X';
        const bool prev_word =
            i > 0 && ((text[i - 1] >= '0' && text[i - 1] <= '9') ||
                      (text[i - 1] >= 'A' && text[i - 1] <= 'Z') ||
                      (text[i - 1] >= 'a' && text[i - 1] <= 'z'));
        if (is_roman && !prev_word) {
            size_t run = 0;
            while (i + run < text.size() && text[i + run] >= 'I' && text[i + run] <= 'X') {
                ++run;
            }
            bool matched = false;
            for (size_t n = run; n >= 2 && !matched; --n) {
                const size_t end = i + n;
                if (end < text.size()) {
                    const uint32_t after = text[end];
                    const bool word_after =
                        (after >= '0' && after <= '9') || (after >= 'A' && after <= 'Z') ||
                        (after >= 'a' && after <= 'z');
                    if (word_after) {
                        continue;
                    }
                }
                std::string token;
                for (size_t j = i; j < end; ++j) {
                    token.push_back(static_cast<char>(text[j]));
                }
                size_t tens = 0;
                std::string tail;
                if (!roman_split(token, tens, tail)) {
                    // Not canonical: the token stays as written.
                    out.append(token);
                } else {
                    const int64_t value = static_cast<int64_t>(tens) * 10 + roman_units(tail);
                    out += loudr_cardinal(value, grammar, nullptr);
                }
                i = end;
                matched = true;
            }
            if (matched) {
                continue;
            }
        }
        out.append(loudr_codepoints_to_utf8(std::vector<uint32_t>(1, c)));
        ++i;
    }
    return out;
}

LoudrGrammarTable loudr_parse_number_grammars(const std::string & numbers_json) {
    const Value doc = io::json::parse(numbers_json);
    if (!doc.is_object()) {
        throw std::runtime_error("loudr numbers.json must be an object");
    }
    const Value * languages = doc.find("languages");
    if (languages == nullptr || !languages->is_object()) {
        throw std::runtime_error("loudr numbers.json must carry a 'languages' object");
    }
    LoudrGrammarTable table;
    for (const auto & [language, raw_value] : languages->as_object()) {
        if (!raw_value.is_object()) {
            throw std::runtime_error("loudr number grammar '" + language + "' must be an object");
        }
        const Value & raw = raw_value;
        LoudrNumberGrammar g;
        // Strict field checks, like Grammar.from_dict.
        g.ones = string_list(raw.require("ones"), "ones");
        g.teens = string_list(raw.require("teens"), "teens");
        g.tens = string_list(raw.require("tens"), "tens");
        if (g.ones.size() != 10 || g.teens.size() != 10 || g.tens.size() != 8) {
            throw std::runtime_error("loudr number grammar '" + language +
                                     "' has malformed digit tables");
        }
        g.hundred = require_str(raw.require("hundred"), "hundred");
        const auto * hundreds = raw.find("hundreds");
        if (hundreds != nullptr && !hundreds->is_null()) {
            g.hundreds = string_list(*hundreds, "hundreds");
            if (g.hundreds.size() != 0 && g.hundreds.size() != 9) {
                throw std::runtime_error("loudr number grammar '" + language +
                                         "' hundreds must have 0 or 9 entries");
            }
        }
        const auto & scales_value = raw.require("scales");
        if (!scales_value.is_array()) {
            throw std::runtime_error("loudr number grammar '" + language + "' scales must be a list");
        }
        for (const auto & entry : scales_value.as_array()) {
            if (!entry.is_object() || entry.find("value") == nullptr ||
                entry.find("forms") == nullptr) {
                throw std::runtime_error("loudr number grammar '" + language +
                                         "' has a scale missing value/forms");
            }
            LoudrScale scale;
            scale.value = entry.require("value").as_i64();
            scale.forms = string_list(entry.require("forms"), "scale forms");
            scale.multiplier_agrees = bool_or(entry, "multiplier_agrees", false);
            scale.one_word = str_or(entry, "one", "~");
            scale.separate = bool_or(entry, "separate", false);
            scale.link = str_or(entry, "link", "");
            scale.multiplier_gender = str_or(entry, "multiplier_gender", "");
            scale.small_joiner = str_or(entry, "small_joiner", "");
            g.scales.push_back(scale);
        }
        g.units_before_tens = require_bool_field(raw.require("units_before_tens"), "units_before_tens");
        g.unit_tens_joiner = str_or(raw, "unit_tens_joiner", "");
        g.tens_joiner_exceptions = int_keyed_map(raw.find("tens_joiner_exceptions"),
                                  "tens_joiner_exceptions");
        g.hundred_joiner = str_or(raw, "hundred_joiner", "");
        g.scale_joiner = str_or(raw, "scale_joiner", "");
        g.scale_joiner_below = int_or(raw, "scale_joiner_below", 0);
        g.combining_ones = int_keyed_map(raw.find("combining_ones"), "combining_ones");
        g.scale_joiner_on_round_hundreds =
            bool_or(raw, "scale_joiner_on_round_hundreds", false);
        g.one_before_hundred = require_bool_field(raw.require("one_before_hundred"), "one_before_hundred");
        g.one_before_scale = require_bool_field(raw.require("one_before_scale"), "one_before_scale");
        g.word_join = require_str(raw.require("word_join"), "word_join");
        g.exceptions = int_keyed_map(raw.find("exceptions"), "exceptions");
        g.minus_word = require_str(raw.require("minus_word"), "minus_word");
        g.gender_scopes = int_keyed_map(raw.find("gender_scopes"), "gender_scopes");
        if (const auto * hg = raw.find("hundreds_gendered"); hg != nullptr && hg->is_object()) {
            for (const auto & [name, forms] : hg->as_object()) {
                g.hundreds_gendered.emplace_back(name, string_list(forms, "hundreds_gendered"));
            }
            std::sort(g.hundreds_gendered.begin(), g.hundreds_gendered.end());
        }
        g.hundred_plural_final = str_or(raw, "hundred_plural_final", "");
        g.scale_large_joiner = str_or(raw, "scale_large_joiner", "");
        g.decimal_separator = require_str(raw.require("decimal_separator"), "decimal_separator");
        g.decimal_word = require_str(raw.require("decimal_word"), "decimal_word");
        g.time_infix = str_or(raw, "time_infix", "");
        g.abbreviations = string_map(raw.find("abbreviations"), "abbreviations");
        // Longest first (stable, like Python's sorted by -len).
        std::stable_sort(g.abbreviations.begin(),
                         g.abbreviations.end(),
                         [](const auto & a, const auto & b) {
                             return a.first.size() > b.first.size();
                         });
        g.title_abbreviations = string_map(raw.find("title_abbreviations"), "title_abbreviations");
        g.unit_words = string_map(raw.find("unit_words"), "unit_words");
        if (const auto * genders = raw.find("genders"); genders != nullptr && genders->is_object()) {
            for (const auto & [name, forms] : genders->as_object()) {
                std::vector<std::pair<int64_t, std::string>> parsed;
                if (forms.is_object()) {
                    for (const auto & [key, word] : forms.as_object()) {
                        parsed.emplace_back(to_i64(key), require_str(word, "genders"));
                    }
                }
                std::sort(parsed.begin(), parsed.end());
                g.genders.emplace_back(name, std::move(parsed));
            }
            std::sort(g.genders.begin(), g.genders.end());
        }
        table.emplace(language, std::move(g));
    }
    return table;
}

std::string loudr_decimal_separator(const std::string & language,
                                    const LoudrGrammarTable & table) {
    const auto * grammar = loudr_find_grammar(table, language);
    return grammar != nullptr ? grammar->decimal_separator : std::string(".");
}

std::string loudr_fold_foreign_digits(const std::string & text,
                                      const std::string & language,
                                      const LoudrGrammarTable & table) {
    const auto * grammar = loudr_find_grammar(table, language);
    const std::string decimal = grammar != nullptr ? grammar->decimal_separator : ".";
    const std::string grouping = decimal == "." ? "," : ".";
    std::string out;
    out.reserve(text.size());
    // _FOREIGN_DIGITS: Arabic-Indic (U+0660..) and Eastern Arabic-Indic
    // (U+06F0..), plus the Arabic percent sign; U+066B/U+066C are the foreign
    // decimal/thousands marks and take this language's separators.
    for (const char c : text) {
        out.push_back(c);
    }
    std::vector<uint32_t> codepoints = loudr_utf8_to_codepoints(text);
    out.clear();
    for (uint32_t cp : codepoints) {
        if (cp >= 0x0660 && cp <= 0x0669) {
            out.push_back(static_cast<char>('0' + (cp - 0x0660)));
        } else if (cp >= 0x06F0 && cp <= 0x06F9) {
            out.push_back(static_cast<char>('0' + (cp - 0x06F0)));
        } else if (cp == 0x066A) {
            out += '%';
        } else if (cp == 0x066B) {
            out += decimal;
        } else if (cp == 0x066C) {
            out += grouping;
        } else {
            out += loudr_codepoints_to_utf8(std::vector<uint32_t>(1, cp));
        }
    }
    return out;
}

std::optional<std::string> loudr_unit_word(const std::string & symbol,
                                           const std::string & language,
                                           const LoudrGrammarTable & table) {
    const auto * grammar = loudr_find_grammar(table, language);
    if (grammar == nullptr) {
        return std::nullopt;
    }
    for (const auto & [at, word] : grammar->unit_words) {
        if (at == symbol) {
            return word;
        }
    }
    return std::nullopt;
}

std::optional<std::string> loudr_scale_suffix_word(const std::string & suffix,
                                                   int64_t count,
                                                   const std::string & language,
                                                   const LoudrGrammarTable & table) {
    const auto * grammar = loudr_find_grammar(table, language);
    if (grammar == nullptr) {
        return std::nullopt;
    }
    static const std::pair<const char *, int64_t> kScaleSuffixes[] = {
        {"bn", 1000000000LL},
        {"tn", 1000000000000LL},
        {"k", 1000},
        {"m", 1000000},
        {"b", 1000000000LL},
        {"t", 1000000000000LL},
    };
    std::string lower;
    for (const char c : suffix) {
        lower.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
    }
    for (const auto & [spelling, value] : kScaleSuffixes) {
        if (lower != spelling) {
            continue;
        }
        for (const auto & scale : grammar->scales) {
            if (scale.value == value) {
                return scale_word(count, scale.forms);
            }
        }
    }
    return std::nullopt;
}

std::vector<std::string> loudr_scale_nouns(const std::string & language,
                                           const LoudrGrammarTable & table) {
    const auto * grammar = loudr_find_grammar(table, language);
    if (grammar == nullptr) {
        return {};
    }
    std::vector<std::string> forms;
    for (const auto & scale : grammar->scales) {
        for (const auto & form : scale.forms) {
            if (!form.empty()) {
                forms.push_back(form);
            }
        }
    }
    std::sort(forms.begin(), forms.end(), [](const std::string & a, const std::string & b) {
        if (a.size() != b.size()) {
            return a.size() > b.size();
        }
        return a < b;
    });
    forms.erase(std::unique(forms.begin(), forms.end()), forms.end());
    return forms;
}
namespace {

constexpr int64_t kEndOfDayHour = 24;

bool ascii_letter_at(const std::vector<uint32_t> & text, size_t at) {
    if (at >= text.size()) {
        return false;
    }
    const uint32_t c = text[at];
    return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z');
}

bool is_ws_or_tab(uint32_t c) { return c == ' ' || c == '\t'; }

struct TimeMatch {
    size_t end = 0;  // exclusive, includes a consumed infix
    int64_t hour = 0;
    int64_t minute = 0;
    int64_t seconds = 0;
    bool has_seconds = false;
};

// (?<![0-9.,:])([01]?[0-9]|2[0-4]):([0-5][0-9])(?::([0-5][0-9]))?(?![.,:]?[0-9])
// plus the optional written infix. The dotted variant swaps ':' for '.' and
// carries no seconds. Backtracking order as in the engine: hour alternatives,
// seconds present-then-absent, trailing lookahead, infix last.
std::optional<TimeMatch> match_time_run(
    const std::vector<uint32_t> & text,
    size_t i,
    bool dotted,
    const std::string & infix) {
    // (?<![0-9.,:])
    if (i > 0) {
        const uint32_t prev = text[i - 1];
        if ((prev >= '0' && prev <= '9') || prev == '.' || prev == ',' || prev == ':') {
            return std::nullopt;
        }
    }
    const uint32_t sep = dotted ? '.' : ':';
    std::vector<std::pair<size_t, int64_t>> hours;  // (end, value)
    auto digit_val = [](uint32_t c) -> int64_t { return static_cast<int64_t>(c - '0'); };
    if (i < text.size() && text[i] >= '0' && text[i] <= '9') {
        if ((text[i] == '0' || text[i] == '1') && i + 1 < text.size() &&
            text[i + 1] >= '0' && text[i + 1] <= '9') {
            hours.emplace_back(i + 2, digit_val(text[i]) * 10 + digit_val(text[i + 1]));
        }
        hours.emplace_back(i + 1, digit_val(text[i]));
        if (text[i] == '2' && i + 1 < text.size() && text[i + 1] >= '0' && text[i + 1] <= '4') {
            hours.emplace_back(i + 2, 20 + digit_val(text[i + 1]));
        }
    }
    for (const auto & [hour_end, hour] : hours) {
        if (hour_end >= text.size() || text[hour_end] != sep) {
            continue;
        }
        const size_t m = hour_end + 1;
        if (m + 1 >= text.size() || text[m] < '0' || text[m] > '5' ||
            text[m + 1] < '0' || text[m + 1] > '9') {
            continue;
        }
        const int64_t minute = digit_val(text[m]) * 10 + digit_val(text[m + 1]);
        const size_t minute_end = m + 2;
        std::vector<std::pair<size_t, std::optional<int64_t>>> second_options;
        if (!dotted && minute_end < text.size() && text[minute_end] == ':' &&
            minute_end + 2 < text.size() && text[minute_end + 1] >= '0' &&
            text[minute_end + 1] <= '5' && text[minute_end + 2] >= '0' &&
            text[minute_end + 2] <= '9') {
            second_options.emplace_back(minute_end + 3,
                                        digit_val(text[minute_end + 1]) * 10 +
                                            digit_val(text[minute_end + 2]));
        }
        second_options.emplace_back(minute_end, std::nullopt);
        for (const auto & [sec_end, seconds] : second_options) {
            // (?![.,:]?[0-9])
            bool blocked = false;
            if (sec_end < text.size()) {
                if (text[sec_end] >= '0' && text[sec_end] <= '9') {
                    blocked = true;
                } else if ((text[sec_end] == '.' || text[sec_end] == ',' ||
                            text[sec_end] == ':') &&
                           sec_end + 1 < text.size() && text[sec_end + 1] >= '0' &&
                           text[sec_end + 1] <= '9') {
                    blocked = true;
                }
            }
            if (blocked) {
                continue;
            }
            TimeMatch match;
            match.end = sec_end;
            match.hour = hour;
            match.minute = minute;
            match.has_seconds = seconds.has_value();
            match.seconds = seconds.value_or(0);
            // Optional written infix: [ \t]* infix (?![0-9A-Za-z])
            if (!infix.empty()) {
                size_t scan = sec_end;
                while (scan < text.size() && is_ws_or_tab(text[scan])) {
                    ++scan;
                }
                const std::vector<uint32_t> infix_cps = loudr_utf8_to_codepoints(infix);
                if (scan + infix_cps.size() <= text.size() &&
                    std::equal(infix_cps.begin(), infix_cps.end(), text.begin() + scan) &&
                    !ascii_letter_at(text, scan + infix_cps.size())) {
                    match.end = scan + infix_cps.size();
                }
            }
            return match;
        }
    }
    return std::nullopt;
}

}  // namespace

std::string loudr_expand_times(const std::string & text_in,
                               const std::string & language,
                               const LoudrGrammarTable & table) {
    const auto * grammar = loudr_find_grammar(table, language);
    if (grammar == nullptr) {
        return text_in;
    }
    const bool english = language == "en";
    std::vector<uint32_t> text = loudr_utf8_to_codepoints(text_in);
    std::string out;
    auto run_pass = [&](bool dotted) {
        size_t scan = 0;
        while (scan < text.size()) {
            const auto match = match_time_run(text, scan, dotted, grammar->time_infix);
            if (!match) {
                out.append(loudr_codepoints_to_utf8(std::vector<uint32_t>(1, text[scan])));
                ++scan;
                continue;
            }
            if (match->hour == kEndOfDayHour && (match->minute || match->seconds)) {
                // 24:00 only; any other 24-hour time stays as written.
                out.append(loudr_codepoints_to_utf8(
                    std::vector<uint32_t>(text.begin() + static_cast<ptrdiff_t>(scan),
                                          text.begin() + static_cast<ptrdiff_t>(match->end))));
                scan = match->end;
                continue;
            }
            std::vector<std::string> parts;
            parts.push_back(loudr_cardinal(match->hour, *grammar));
            if (!grammar->time_infix.empty()) {
                parts.push_back(grammar->time_infix);
            }
            if (english && match->minute > 0 && match->minute < 10) {
                parts.push_back("oh");
            }
            if (match->minute || match->seconds) {
                parts.push_back(loudr_cardinal(match->minute, *grammar));
            }
            if (match->seconds) {
                parts.push_back(loudr_cardinal(match->seconds, *grammar));
            }
            std::string spoken;
            for (const auto & part : parts) {
                if (!spoken.empty()) {
                    spoken += " ";
                }
                spoken += part;
            }
            if (ascii_letter_at(text, match->end)) {
                spoken += " ";
            }
            out.append(spoken);
            scan = match->end;
        }
    };
    run_pass(false);
    if (grammar->decimal_separator != ".") {
        // The dotted pass runs over the colon pass's output, as in the
        // reference (out = dotted_time_run.sub(say, out)).
        text = loudr_utf8_to_codepoints(out);
        out.clear();
        run_pass(true);
    }
    return out;
}

// --- expand_abbreviations ------------------------------------------------------

namespace {

const std::vector<std::string> & sentence_starters() {
    static const std::vector<std::string> kStarters = {
        "I",    "He",        "She",  "We",    "They", "It",    "The",
        "This", "That",      "Then", "Later", "Afterwards", "Afterward",
    };
    return kStarters;
}

const std::vector<std::string> & compass_directions() {
    static const std::vector<std::string> kCompass = {
        "North",   "South",     "East",       "West",
        "Northeast", "Northwest", "Southeast", "Southwest",
        "NE", "NW", "SE", "SW",
    };
    return kCompass;
}

bool in_list(const std::vector<std::string> & list, std::string_view word) {
    return std::find(list.begin(), list.end(), word) != list.end();
}

// _STREET_ADDRESS: (?<![A-Za-z0-9])[0-9]{1,7}(?:[ \t]{1,4}[A-Z][A-Za-z'-]{0,24}){1,4}[ \t]{1,4}\Z
// searched in the 160 codepoints before a title abbreviation. A bounded
// backtracking search; the slice is short, so depth is not a concern.
bool street_address_before(const std::vector<uint32_t> & text, size_t lo, size_t hi) {
    auto is_digit = [](uint32_t c) { return c >= '0' && c <= '9'; };
    auto is_upper = [](uint32_t c) { return c >= 'A' && c <= 'Z'; };
    auto is_name_char = [](uint32_t c) {
        return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || c == '\'' || c == '-';
    };
    auto is_space = [](uint32_t c) { return c == ' ' || c == '\t'; };

    // (?<![A-Za-z0-9])[0-9]{1,7}(?:[ \t]{1,4}[A-Z][A-Za-z'-]{0,24}){1,4}[ \t]{1,4}\Z
    // matched within [lo, hi). `words_matched` counts the street-name words so
    // far; the run stops (trailing spaces to hi) after 1..4 of them.
    std::function<bool(size_t, int)> words_left = [&](size_t pos, int words_matched) -> bool {
        // Stop here: [ \t]{1,4}\Z (only after at least one word).
        if (words_matched >= 1) {
            size_t scan = pos;
            size_t spaces = 0;
            while (scan < hi && is_space(text[scan]) && spaces < 4) {
                ++scan;
                ++spaces;
            }
            if (spaces >= 1 && scan == hi) {
                return true;
            }
        }
        // Another word: [ \t]{1,4}[A-Z][A-Za-z'-]{0,24} (up to four total).
        if (words_matched >= 4) {
            return false;
        }
        for (size_t spaces = 4; spaces >= 1; --spaces) {
            if (pos + spaces >= hi) {
                continue;
            }
            bool ok = true;
            for (size_t j = 0; j < spaces; ++j) {
                if (!is_space(text[pos + j])) {
                    ok = false;
                    break;
                }
            }
            if (!ok || !is_upper(text[pos + spaces])) {
                continue;
            }
            const size_t name_start = pos + spaces + 1;
            if (name_start >= hi) {
                continue;
            }
            const size_t max_n = std::min<size_t>(24, hi - name_start);
            for (size_t n = max_n;; --n) {
                bool name_ok = true;
                for (size_t j = 0; j < n; ++j) {
                    if (!is_name_char(text[name_start + j])) {
                        name_ok = false;
                        break;
                    }
                }
                if (name_ok && words_left(name_start + n, words_matched + 1)) {
                    return true;
                }
                if (n == 0) {
                    break;
                }
            }
        }
        return false;
    };

    for (size_t start = lo; start < hi; ++start) {
        // (?<![A-Za-z0-9]): Python's lookbehind sees text[lo-1] when lo > 0.
        if (start == lo && lo > 0) {
            const uint32_t prev = text[lo - 1];
            if ((prev >= 'A' && prev <= 'Z') || (prev >= 'a' && prev <= 'z') ||
                (prev >= '0' && prev <= '9')) {
                continue;
            }
        }
        size_t digits = 0;
        while (digits < 7 && start + digits < hi && is_digit(text[start + digits])) {
            ++digits;
        }
        for (size_t d = digits; d >= 1; --d) {
            if (words_left(start + d, 0)) {
                return true;
            }
        }
    }
    return false;
}

// _AFTER_ETC at `pos`: [”’"')\]]*(?:[^\S\x1c-\x1f]*\Z|[^\S\x1c-\x1f]+[""'(\[]?(.))
// Returns has_match and, when group 1 captured, the captured codepoint.
bool after_etc(const std::vector<uint32_t> & text, size_t pos, bool & captured_upper,
               bool & has_capture) {
    auto is_closing = [](uint32_t c) {
        return c == 0x201D || c == 0x2019 || c == '"' || c == '\'' || c == ')' || c == ']';
    };
    auto is_py_space = [](uint32_t c) {
        if (c >= 0x1C && c <= 0x1F) {
            return false;  // [^\S\x1c-\x1f] excludes these
        }
        return loudr_py_space_char(c);
    };
    size_t scan = pos;
    while (scan < text.size() && is_closing(text[scan])) {
        ++scan;
    }
    // Alternative 1: whitespace* then end.
    {
        size_t s = scan;
        while (s < text.size() && is_py_space(text[s])) {
            ++s;
        }
        if (s == text.size()) {
            has_capture = false;
            return true;  // group 1 is None -> "spoken + '.'"
        }
    }
    // Alternative 2: whitespace+ then optional opening quote then one char.
    {
        size_t s = scan;
        size_t spaces = 0;
        while (s < text.size() && is_py_space(text[s])) {
            ++s;
            ++spaces;
        }
        if (spaces == 0) {
            return false;
        }
        if (s < text.size() && (text[s] == 0x201C || text[s] == 0x2018 || text[s] == '"' ||
                                text[s] == '\'' || text[s] == '(' || text[s] == '[')) {
            ++s;
        }
        if (s >= text.size()) {
            return false;
        }
        const uint32_t captured = text[s];
        has_capture = true;
        captured_upper = loudr_py_upper_char(captured);
        return true;
    }
}

}  // namespace

std::string loudr_expand_abbreviations(const std::string & text_in,
                                       const std::string & language,
                                       const LoudrGrammarTable & table) {
    const auto * grammar = loudr_find_grammar(table, language);
    if (grammar == nullptr) {
        return text_in;
    }
    std::vector<uint32_t> text = loudr_utf8_to_codepoints(text_in);

    // Title abbreviations first (Dr./Mr./Mrs./Ms./Prof.).
    for (const auto & [written, spoken] : grammar->title_abbreviations) {
        const std::vector<uint32_t> key = loudr_utf8_to_codepoints(written);
        std::vector<uint32_t> next;
        next.reserve(text.size());
        size_t i = 0;
        while (i < text.size()) {
            // (?<![\w.])
            const bool lookbehind_ok =
                i == 0 || !(loudr_py_word_char(text[i - 1]) || text[i - 1] == '.');
            if (lookbehind_ok && i + key.size() <= text.size() &&
                std::equal(key.begin(), key.end(), text.begin() + i)) {
                // _TITLE_NAME: (?=[ \t\u00a0\u202f]+(.))
                size_t scan = i + key.size();
                while (scan < text.size() &&
                       (text[scan] == ' ' || text[scan] == '\t' || text[scan] == 0xA0 ||
                        text[scan] == 0x202F)) {
                    ++scan;
                }
                // _TITLE_NAME is part of the pattern: no following name word
                // means the whole match fails and the scan advances one char.
                const bool lookahead_ok = scan < text.size() && scan > i + key.size();
                if (lookahead_ok) {
                    const size_t first = scan;
                    bool replaced = false;
                    if (loudr_py_alpha_char(text[first]) && loudr_py_upper_char(text[first])) {
                        size_t end = first + 1;
                        while (end < text.size() && loudr_py_alpha_char(text[end])) {
                            ++end;
                        }
                        const std::string name =
                            loudr_codepoints_to_utf8(std::vector<uint32_t>(text.begin() + first,
                                                                           text.begin() + end));
                        if (written == "Dr." &&
                            (in_list(compass_directions(), name) ||
                             street_address_before(text, i >= 160 ? i - 160 : 0, i))) {
                            // Keep the title as written.
                        } else if (!in_list(sentence_starters(), name)) {
                            const std::vector<uint32_t> spoken_cps =
                                loudr_utf8_to_codepoints(spoken);
                            next.insert(next.end(), spoken_cps.begin(), spoken_cps.end());
                            replaced = true;
                        }
                    }
                    if (!replaced) {
                        next.insert(next.end(), key.begin(), key.end());
                    }
                    i += key.size();
                    continue;
                }
            }
            next.push_back(text[i]);
            ++i;
        }
        text = std::move(next);
    }

    // Plain abbreviations (z.B., etc., ...), longest first.
    for (const auto & [written, spoken] : grammar->abbreviations) {
        const std::vector<uint32_t> key = loudr_utf8_to_codepoints(written);
        std::vector<uint32_t> next;
        next.reserve(text.size());
        size_t i = 0;
        while (i < text.size()) {
            const bool lookbehind_ok =
                i == 0 || !(loudr_py_word_char(text[i - 1]) || text[i - 1] == '.');
            if (lookbehind_ok && i + key.size() <= text.size() &&
                std::equal(key.begin(), key.end(), text.begin() + i)) {
                const size_t end = i + key.size();
                // (?![\w.])
                const bool lookahead_ok =
                    end >= text.size() ||
                    !(loudr_py_word_char(text[end]) || text[end] == '.');
                if (lookahead_ok) {
                    const bool can_end_sentence = language == "en" && written == "etc.";
                    if (can_end_sentence) {
                        bool captured_upper = false;
                        bool has_capture = false;
                        if (after_etc(text, end, captured_upper, has_capture) &&
                            (!has_capture || captured_upper)) {
                            const std::vector<uint32_t> spoken_cps =
                                loudr_utf8_to_codepoints(spoken);
                            next.insert(next.end(), spoken_cps.begin(), spoken_cps.end());
                            next.push_back('.');
                            i = end;
                            continue;
                        }
                    }
                    const std::vector<uint32_t> spoken_cps =
                        loudr_utf8_to_codepoints(spoken);
                    next.insert(next.end(), spoken_cps.begin(), spoken_cps.end());
                    i = end;
                    continue;
                }
            }
            next.push_back(text[i]);
            ++i;
        }
        text = std::move(next);
    }

    return loudr_codepoints_to_utf8(text);
}

}  // namespace engine::community_models::loudr::components
