// Port of loudkit's frontend/speechtext.py. See loudr_speechtext.h for the
// contract. Every pass operates on codepoints; the regex emulations follow
// Python's re.sub semantics (left-to-right, greedy-first with backtracking).
#include "loudr_speechtext.h"

#include "engine/framework/io/json.h"
#include "engine/framework/text/preparation.h"
#include "loudr_chunking.h"
#include "utf8proc.h"

#include <algorithm>
#include <cstring>
#include <functional>
#include <stdexcept>

namespace engine::community_models::loudr::components {

namespace {

using io::json::Value;

// --- character predicates ------------------------------------------------------

int cat_of(uint32_t cp) {
    return utf8proc_category(static_cast<utf8proc_int32_t>(cp));
}

bool is_ascii_digit_cp(uint32_t cp) { return cp >= '0' && cp <= '9'; }

// str.isdecimal(): Nd.
bool py_isdecimal_cp(uint32_t cp) { return cat_of(cp) == UTF8PROC_CATEGORY_ND; }

// str.isalpha(): L*.
bool py_isalpha_cp(uint32_t cp) {
    const int c = cat_of(cp);
    return c == UTF8PROC_CATEGORY_LU || c == UTF8PROC_CATEGORY_LL ||
           c == UTF8PROC_CATEGORY_LT || c == UTF8PROC_CATEGORY_LM ||
           c == UTF8PROC_CATEGORY_LO;
}

// _is_word_char: \p{L} or \p{Nd} (not isalnum -- Nl/No are not word chars).
bool is_word_char_cp(uint32_t cp) {
    return py_isalpha_cp(cp) || cat_of(cp) == UTF8PROC_CATEGORY_ND;
}

// str.isspace() minus the four port separators == the funnel's WHITE_SPACE.
bool py_isspace_cp(uint32_t cp) { return loudr_py_space_char(cp); }

bool py_isupper_cp(uint32_t cp) {
    const int c = cat_of(cp);
    return c == UTF8PROC_CATEGORY_LU || c == UTF8PROC_CATEGORY_LT;
}

std::string lower_word(const std::string & s) {
    std::vector<uint32_t> cps = loudr_utf8_to_codepoints(s);
    for (auto & cp : cps) {
        if (cp < 0x80) {
            if (cp >= 'A' && cp <= 'Z') {
                cp += 32;
            }
            continue;
        }
        const utf8proc_int32_t mapped = utf8proc_tolower(static_cast<utf8proc_int32_t>(cp));
        if (mapped > 0) {
            cp = static_cast<uint32_t>(mapped);
        }
    }
    return loudr_codepoints_to_utf8(cps);
}

std::string upper_first(const std::string & s) {
    std::vector<uint32_t> cps = loudr_utf8_to_codepoints(s);
    if (!cps.empty()) {
        const utf8proc_int32_t mapped =
            utf8proc_toupper(static_cast<utf8proc_int32_t>(cps.front()));
        if (mapped > 0) {
            cps.front() = static_cast<uint32_t>(mapped);
        }
    }
    return loudr_codepoints_to_utf8(cps);
}

bool str_upper_first(const std::string & s) {
    const std::vector<uint32_t> cps = loudr_utf8_to_codepoints(s);
    return !cps.empty() && py_isupper_cp(cps.front());
}

std::string cp_to_utf8(uint32_t cp) {
    return loudr_codepoints_to_utf8(std::vector<uint32_t>(1, cp));
}

std::string range_to_utf8(const std::vector<uint32_t> & cps, size_t from, size_t to) {
    return loudr_codepoints_to_utf8(
        std::vector<uint32_t>(cps.begin() + static_cast<ptrdiff_t>(from),
                              cps.begin() + static_cast<ptrdiff_t>(to)));
}

// Case-insensitive literal match (ASCII fast path, utf8proc fold otherwise).
bool match_ci(const std::vector<uint32_t> & text, size_t pos, const std::string & literal,
              size_t & end_out) {
    const std::vector<uint32_t> key = loudr_utf8_to_codepoints(literal);
    if (pos + key.size() > text.size()) {
        return false;
    }
    for (size_t j = 0; j < key.size(); ++j) {
        uint32_t a = key[j];
        uint32_t b = text[pos + j];
        if (a < 0x80 && b < 0x80) {
            if (a >= 'A' && a <= 'Z') a += 32;
            if (b >= 'A' && b <= 'Z') b += 32;
        } else {
            a = static_cast<uint32_t>(utf8proc_tolower(static_cast<utf8proc_int32_t>(a)));
            b = static_cast<uint32_t>(utf8proc_tolower(static_cast<utf8proc_int32_t>(b)));
        }
        if (a != b) {
            return false;
        }
    }
    end_out = pos + key.size();
    return true;
}

// Case-sensitive literal match.
bool match_lit(const std::vector<uint32_t> & text, size_t pos, const std::string & literal,
               size_t & end_out) {
    const std::vector<uint32_t> key = loudr_utf8_to_codepoints(literal);
    if (pos + key.size() > text.size()) {
        return false;
    }
    for (size_t j = 0; j < key.size(); ++j) {
        if (key[j] != text[pos + j]) {
            return false;
        }
    }
    end_out = pos + key.size();
    return true;
}

// --- data parsing ---------------------------------------------------------------

std::string require_text(const Value & v, const std::string & what) {
    if (!v.is_string()) {
        throw std::runtime_error("loudr funnel data: '" + what + "' must be a string");
    }
    return v.as_string();
}

LoudrNumerals parse_numerals(const std::string & json_text) {
    LoudrNumerals out;
    if (json_text.empty()) {
        return out;
    }
    const Value doc = io::json::parse(json_text);
    const Value * zeros = doc.find("decimal_zeros");
    if (zeros == nullptr || !zeros->is_array()) {
        throw std::runtime_error("numerals.json must carry 'decimal_zeros'");
    }
    for (const auto & z : zeros->as_array()) {
        out.decimal_zeros.push_back(z.as_i64());
    }
    std::sort(out.decimal_zeros.begin(), out.decimal_zeros.end());
    const Value * spelled = doc.find("spelled");
    if (spelled == nullptr || !spelled->is_object()) {
        throw std::runtime_error("numerals.json must carry 'spelled'");
    }
    for (const auto & [key, value] : spelled->as_object()) {
        out.spelled.emplace(std::stoll(key), require_text(value, "spelled"));
    }
    return out;
}

LoudrPolishRespell parse_respell(const std::string & json_text) {
    LoudrPolishRespell out;
    if (json_text.empty()) {
        return out;
    }
    const Value doc = io::json::parse(json_text);
    const Value * respell = doc.find("respell");
    if (respell == nullptr || !respell->is_object()) {
        throw std::runtime_error("pl_en_respell.json: 'respell' must be an object");
    }
    const Value * respell_all = doc.find("respellAll");
    if (respell_all == nullptr || !respell_all->is_object()) {
        throw std::runtime_error("pl_en_respell.json: 'respellAll' must be an object");
    }
    for (const auto & [word, form] : respell->as_object()) {
        out.respell.emplace(word, require_text(form, "respell"));
    }
    for (const auto & [word, form] : respell_all->as_object()) {
        out.respell_all.emplace(word, require_text(form, "respellAll"));
    }
    const Value * words = doc.find("words");
    if (words == nullptr || !words->is_array()) {
        throw std::runtime_error("pl_en_respell.json must carry 'words'");
    }
    for (const auto & w : words->as_array()) {
        out.words.insert(require_text(w, "words"));
    }
    const Value * polish = doc.find("polish");
    if (polish == nullptr || !polish->is_array()) {
        throw std::runtime_error("pl_en_respell.json must carry 'polish'");
    }
    for (const auto & w : polish->as_array()) {
        out.polish.insert(require_text(w, "polish"));
    }
    return out;
}

LoudrPolishRules parse_rules(const std::string & json_text) {
    LoudrPolishRules out;
    if (json_text.empty()) {
        return out;
    }
    const Value doc = io::json::parse(json_text);
    const Value * lexicon = doc.find("lexicon");
    if (lexicon == nullptr || !lexicon->is_object()) {
        throw std::runtime_error("pl_respell_rules.json: 'lexicon' must be an object");
    }
    for (const auto & [word, form] : lexicon->as_object()) {
        out.lexicon.emplace(word, require_text(form, "lexicon"));
    }
    const Value * phrases = doc.find("phrases");
    if (phrases == nullptr || !phrases->is_array()) {
        throw std::runtime_error("pl_respell_rules.json: 'phrases' must be an array");
    }
    for (const auto & pair : phrases->as_array()) {
        if (!pair.is_array() || pair.as_array().size() != 2) {
            throw std::runtime_error(
                "pl_respell_rules.json: each phrase must be [written, spoken]");
        }
        out.phrases.emplace_back(require_text(pair.as_array()[0], "phrase"),
                                 require_text(pair.as_array()[1], "phrase"));
    }
    for (const char * key : {"keep_polish", "function_words", "endings"}) {
        const Value * list = doc.find(key);
        if (list == nullptr || !list->is_array()) {
            throw std::runtime_error(std::string("pl_respell_rules.json: '") + key +
                                     "' must be an array");
        }
        auto & target = (std::strcmp(key, "keep_polish") == 0)     ? out.keep_polish
                        : (std::strcmp(key, "function_words") == 0) ? out.function_words
                                                                    : out.endings;
        for (const auto & w : list->as_array()) {
            target.insert(require_text(w, key));
        }
    }
    return out;
}

// --- simple passes ---------------------------------------------------------------

std::string strip_invisibles(const std::string & text) {
    static const std::vector<uint32_t> kInvisibles = {0x200B, 0x200C, 0x200D, 0x2060,
                                                      0xFEFF, 0x00AD, 0x180E, 0x200E,
                                                      0x200F};
    const std::vector<uint32_t> cps = loudr_utf8_to_codepoints(text);
    std::vector<uint32_t> out;
    out.reserve(cps.size());
    for (uint32_t cp : cps) {
        if (std::find(kInvisibles.begin(), kInvisibles.end(), cp) == kInvisibles.end()) {
            out.push_back(cp);
        }
    }
    return loudr_codepoints_to_utf8(out);
}

// --- markup tags ------------------------------------------------------------------

bool html_space_cp(uint32_t cp) {
    return cp == ' ' || cp == '\t' || cp == '\r' || cp == '\n' || cp == '\f';
}

bool match_tag_name(const std::vector<uint32_t> & text, size_t pos, size_t & end) {
    auto is_name_char = [](uint32_t c) {
        return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') ||
               c == '-';
    };
    if (pos >= text.size()) {
        return false;
    }
    const uint32_t first = text[pos];
    if (!((first >= 'A' && first <= 'Z') || (first >= 'a' && first <= 'z'))) {
        return false;
    }
    size_t scan = pos + 1;
    while (scan < text.size() && is_name_char(text[scan])) {
        ++scan;
    }
    // Optional :namespace suffix.
    if (scan < text.size() && text[scan] == ':' && scan + 1 < text.size()) {
        const uint32_t next = text[scan + 1];
        if ((next >= 'A' && next <= 'Z') || (next >= 'a' && next <= 'z')) {
            size_t scan2 = scan + 2;
            while (scan2 < text.size() && is_name_char(text[scan2])) {
                ++scan2;
            }
            scan = scan2;
        }
    }
    end = scan;
    return true;
}

const std::vector<std::string> kHtmlBooleans = {
    "allowfullscreen", "async", "autofocus", "autoplay", "checked", "controls",
    "default", "defer", "disabled", "download", "exact", "formnovalidate", "hidden",
    "inert", "ismap", "itemscope", "loop", "multiple", "muted", "nomodule",
    "novalidate", "nowrap", "open", "playsinline", "popover", "readonly",
    "required", "reversed", "selected", "v-cloak",
};

bool match_html_quoted(const std::vector<uint32_t> & text, size_t at, size_t & out) {
    if (at < text.size() && (text[at] == '"' || text[at] == '\'')) {
        const uint32_t quote = text[at];
        size_t s = at + 1;
        while (s < text.size() && text[s] != quote) {
            ++s;
        }
        if (s < text.size()) {
            out = s + 1;
            return true;
        }
    }
    return false;
}

bool match_html_unquoted(const std::vector<uint32_t> & text, size_t at, size_t & out) {
    size_t s = at;
    while (s < text.size() && !html_space_cp(text[s]) && text[s] != '"' && text[s] != '\'' &&
           text[s] != '<' && text[s] != '>' && text[s] != '`') {
        ++s;
    }
    if (s > at) {
        out = s;
        return true;
    }
    return false;
}

// BOOLEAN | ASSIGNMENT (QUOTED ASSIGNMENT)* (QUOTED | UNQUOTED)
bool match_html_attribute(const std::vector<uint32_t> & text, size_t pos, size_t & end) {
    for (const auto & boolean : kHtmlBooleans) {
        size_t e = 0;
        if (match_ci(text, pos, boolean, e)) {
            end = e;
            return true;
        }
    }
    auto assign_char = [](uint32_t c) {
        return !html_space_cp(c) && c != '"' && c != '\'' && c != '<' && c != '>' &&
               c != '/' && c != '=';
    };
    size_t scan = pos;
    while (scan < text.size() && assign_char(text[scan])) {
        ++scan;
    }
    if (scan == pos) {
        return false;
    }
    while (scan < text.size() && html_space_cp(text[scan])) {
        ++scan;
    }
    if (scan >= text.size() || text[scan] != '=') {
        return false;
    }
    ++scan;
    while (scan < text.size() && html_space_cp(text[scan])) {
        ++scan;
    }
    // Greedy (QUOTED ASSIGNMENT)* pairs, then a final QUOTED or UNQUOTED.
    while (true) {
        size_t qe = 0;
        if (!match_html_quoted(text, scan, qe)) {
            break;
        }
        size_t a = qe;
        while (a < text.size() && assign_char(text[a])) {
            ++a;
        }
        if (a == qe) {
            break;
        }
        while (a < text.size() && html_space_cp(text[a])) {
            ++a;
        }
        if (a >= text.size() || text[a] != '=') {
            break;
        }
        ++a;
        while (a < text.size() && html_space_cp(text[a])) {
            ++a;
        }
        scan = a;
    }
    size_t value_end = 0;
    if (match_html_quoted(text, scan, value_end)) {
        end = value_end;
        return true;
    }
    if (match_html_unquoted(text, scan, value_end)) {
        end = value_end;
        return true;
    }
    return false;
}

// </?(?:![^<>]*|TAG_NAME(?:SPACE+ATTRIBUTE)*SPACE*/?)> -- returns the end.
std::optional<size_t> match_markup_tag(const std::vector<uint32_t> & text, size_t pos) {
    if (pos >= text.size() || text[pos] != '<') {
        return std::nullopt;
    }
    size_t scan = pos + 1;
    if (scan < text.size() && text[scan] == '/') {
        ++scan;
    }
    if (scan < text.size() && text[scan] == '!') {
        ++scan;
        while (scan < text.size() && text[scan] != '<' && text[scan] != '>') {
            ++scan;
        }
        if (scan < text.size() && text[scan] == '>') {
            return scan + 1;
        }
        return std::nullopt;
    }
    size_t name_end = 0;
    if (!match_tag_name(text, scan, name_end)) {
        return std::nullopt;
    }
    scan = name_end;
    std::vector<size_t> attr_ends;
    {
        size_t s = scan;
        while (true) {
            size_t ws = s;
            while (ws < text.size() && html_space_cp(text[ws])) {
                ++ws;
            }
            if (ws == s) {
                break;
            }
            size_t ae = 0;
            if (!match_html_attribute(text, ws, ae) || ae == ws) {
                break;
            }
            attr_ends.push_back(ae);
            s = ae;
        }
    }
    // Attribute counts from greedy down: optional SPACE, optional '/', '>'.
    for (size_t k = attr_ends.size();; ) {
        const size_t after_attrs = k == 0 ? scan : attr_ends[k - 1];
        size_t s = after_attrs;
        while (s < text.size() && html_space_cp(text[s])) {
            ++s;
        }
        if (s < text.size() && text[s] == '/') {
            ++s;
        }
        if (s < text.size() && text[s] == '>') {
            return s + 1;
        }
        if (k == 0) {
            break;
        }
        --k;
    }
    return std::nullopt;
}

std::string drop_markup_tags(const std::string & text) {
    if (text.find('<') == std::string::npos) {
        return text;
    }
    const std::vector<uint32_t> cps = loudr_utf8_to_codepoints(text);
    std::string out;
    size_t i = 0;
    while (i < cps.size()) {
        if (cps[i] == '<') {
            const auto end = match_markup_tag(cps, i);
            if (end) {
                out.push_back(' ');
                i = *end;
                continue;
            }
        }
        out.append(cp_to_utf8(cps[i]));
        ++i;
    }
    return out;
}

// Entities and numeric character references, only when an '&' is present.
std::string entities_pass(const std::string & text) {
    if (text.find('&') == std::string::npos) {
        return text;
    }
    static const std::vector<std::pair<std::string, std::string>> kEntities = {
        {"&apos;", "'"},   {"&quot;", "\""}, {"&lt;", "<"},
        {"&gt;", ">"},     {"&nbsp;", " "},  {"&amp;", "&"},
    };
    const std::vector<uint32_t> cps = loudr_utf8_to_codepoints(text);
    std::string out;
    size_t i = 0;
    while (i < cps.size()) {
        if (cps[i] == '&') {
            // &#(?:0*39|[xX]0*27);
            if (i + 2 < cps.size() && cps[i + 1] == '#') {
                size_t scan = i + 2;
                while (scan < cps.size() && cps[scan] == '0') {
                    ++scan;
                }
                bool matched = false;
                if (scan + 1 < cps.size() && cps[scan] == '3' && cps[scan + 1] == '9') {
                    scan += 2;
                    matched = true;
                } else if (scan < cps.size() && (cps[scan] == 'x' || cps[scan] == 'X')) {
                    size_t s2 = scan + 1;
                    while (s2 < cps.size() && cps[s2] == '0') {
                        ++s2;
                    }
                    if (s2 + 1 < cps.size() && cps[s2] == '2' && cps[s2 + 1] == '7') {
                        scan = s2 + 2;
                        matched = true;
                    }
                }
                if (matched && scan < cps.size() && cps[scan] == ';') {
                    out.push_back('\'');
                    i = scan + 1;
                    continue;
                }
            }
            bool matched = false;
            for (const auto & [entity, replacement] : kEntities) {
                size_t e = 0;
                if (match_lit(cps, i, entity, e)) {
                    out += replacement;
                    i = e;
                    matched = true;
                    break;
                }
            }
            if (matched) {
                continue;
            }
        }
        out.append(cp_to_utf8(cps[i]));
        ++i;
    }
    return out;
}

// --- leading-zero passes ---------------------------------------------------------

// (^|[^\w.,])(\.)([0-9]) -> \1 0\2\3  (prefix + "0" + "." + digit).
std::string leading_zero_dots(const std::vector<uint32_t> & cps) {
    std::string out;
    size_t i = 0;
    while (i < cps.size()) {
        bool matched = false;
        // At 0 the ^ alternative (empty prefix) is tried first, then [^\w.,].
        // At i > 0 only [^\w.,] can serve as the prefix.
        const std::vector<size_t> prefix_lens =
            i == 0 ? std::vector<size_t>{0, 1} : std::vector<size_t>{1};
        for (size_t prefix_len : prefix_lens) {
            if (prefix_len == 1) {
                const uint32_t c = cps[i];
                if (loudr_py_word_char(c) || c == '.' || c == ',') {
                    continue;
                }
            }
            const size_t dot = i + prefix_len;
            if (dot >= cps.size() || cps[dot] != '.' || dot + 1 >= cps.size() ||
                !is_ascii_digit_cp(cps[dot + 1])) {
                continue;
            }
            out.append(range_to_utf8(cps, i, dot));
            out.push_back('0');
            out.push_back('.');
            out.append(cp_to_utf8(cps[dot + 1]));
            i = dot + 2;
            matched = true;
            break;
        }
        if (!matched) {
            out.append(cp_to_utf8(cps[i]));
            ++i;
        }
    }
    return out;
}

// (^|[WS([{{«‹„“‘≈=+−$£€¥₹*/:<>-])(,)([0-9]) -> \1 0\2\3
std::string leading_zero_commas(const std::vector<uint32_t> & cps) {
    static const std::vector<uint32_t> kClass = {
        '(', '[', '{', 0x00AB, 0x2039, 0x201E, 0x201C, 0x2018, 0x2248,
        '=', '+', 0x2212, '$', 0xA3, 0x20AC, 0xA5, 0x20B9, '*', '/', ':',
        '<', '>', '-',
    };
    std::string out;
    size_t i = 0;
    while (i < cps.size()) {
        bool matched = false;
        const std::vector<size_t> prefix_lens =
            i == 0 ? std::vector<size_t>{0, 1} : std::vector<size_t>{1};
        for (size_t prefix_len : prefix_lens) {
            if (prefix_len == 1 &&
                std::find(kClass.begin(), kClass.end(), cps[i]) == kClass.end() &&
                !py_isspace_cp(cps[i])) {
                continue;
            }
            const size_t comma = i + prefix_len;
            if (comma >= cps.size() || cps[comma] != ',' || comma + 1 >= cps.size() ||
                !is_ascii_digit_cp(cps[comma + 1])) {
                continue;
            }
            out.append(range_to_utf8(cps, i, comma));
            out.push_back('0');
            out.push_back(',');
            out.append(cp_to_utf8(cps[comma + 1]));
            i = comma + 2;
            matched = true;
            break;
        }
        if (!matched) {
            out.append(cp_to_utf8(cps[i]));
            ++i;
        }
    }
    return out;
}

// --- paired comparison -----------------------------------------------------------

// (^|[^\w])(\w+)([ \t]*)(?:<|&lt;)[ \t]*(\w+[ \t]+(?:conj)[ \t]+)(\w+)[ \t]*
// (?:>|&gt;)(=?)([ \t]*)([-+]?\w)
struct PairedComparison {
    std::string prefix;
    std::string left;
    std::string before;
    std::string condition;  // includes the trailing spaces after the conjunction
    std::string repeated;
    std::string equal;
    std::string after;
    std::string right;
    size_t end = 0;
};

// [Oo][Rr] | [Aa][Nn][Dd] | lub | albo | i | oder | und | ou | et | o | y | e |
// of | en | eller | og | och | tai | ja   (alternation order matters)
bool conj_match(const std::vector<uint32_t> & text, size_t pos, size_t & end) {
    static const std::vector<std::string> kLiterals = {
        "lub", "albo", "i", "oder", "und", "ou", "et", "o", "y", "e", "of", "en",
        "eller", "og", "och", "tai", "ja",
    };
    if (pos + 1 < text.size()) {
        const uint32_t a = text[pos];
        const uint32_t b = text[pos + 1];
        auto letter = [](uint32_t c) {
            return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z');
        };
        if (letter(a) && letter(b)) {
            if ((a == 'O' || a == 'o') && (b == 'R' || b == 'r')) {
                end = pos + 2;
                return true;
            }
            if ((a == 'A' || a == 'a') && (b == 'N' || b == 'n') && pos + 2 < text.size() &&
                letter(text[pos + 2]) && (text[pos + 2] == 'D' || text[pos + 2] == 'd')) {
                end = pos + 3;
                return true;
            }
        }
    }
    for (const auto & literal : kLiterals) {
        size_t e = 0;
        if (match_lit(text, pos, literal, e)) {
            end = e;
            return true;
        }
    }
    return false;
}

std::optional<PairedComparison> match_paired_comparison(const std::vector<uint32_t> & text,
                                                        size_t i) {
    std::vector<std::pair<size_t, std::string>> prefixes;
    if (i == 0) {
        prefixes.emplace_back(0, "");
    }
    if (i < text.size() && !loudr_py_word_char(text[i])) {
        prefixes.emplace_back(1, cp_to_utf8(text[i]));
    }
    for (const auto & [prefix_len, prefix_text] : prefixes) {
        const size_t after_prefix = i + prefix_len;
        size_t word_end = after_prefix;
        while (word_end < text.size() && loudr_py_word_char(text[word_end])) {
            ++word_end;
        }
        for (size_t left_len = word_end > after_prefix ? word_end - after_prefix : 0;
             left_len >= 1; --left_len) {
            const size_t left_end = after_prefix + left_len;
            size_t scan = left_end;
            while (scan < text.size() && (text[scan] == ' ' || text[scan] == '\t')) {
                ++scan;
            }
            std::string before = range_to_utf8(text, left_end, scan);
            size_t lt_end = 0;
            if (scan < text.size() && text[scan] == '<') {
                lt_end = scan + 1;
            } else if (match_lit(text, scan, "&lt;", lt_end)) {
                // ok
            } else {
                continue;
            }
            scan = lt_end;
            while (scan < text.size() && (text[scan] == ' ' || text[scan] == '\t')) {
                ++scan;
            }
            size_t cond_word_end = scan;
            while (cond_word_end < text.size() && loudr_py_word_char(text[cond_word_end])) {
                ++cond_word_end;
            }
            for (size_t cw = cond_word_end; cw > scan; --cw) {
                size_t s2 = cw;
                size_t spaces = 0;
                while (s2 < text.size() && (text[s2] == ' ' || text[s2] == '\t')) {
                    ++s2;
                    ++spaces;
                }
                if (spaces == 0) {
                    continue;
                }
                size_t conj_end = 0;
                if (!conj_match(text, s2, conj_end)) {
                    continue;
                }
                s2 = conj_end;
                size_t trailing = 0;
                while (s2 < text.size() && (text[s2] == ' ' || text[s2] == '\t')) {
                    ++s2;
                    ++trailing;
                }
                if (trailing == 0) {
                    continue;
                }
                std::string condition = range_to_utf8(text, scan, s2);
                size_t rep_end = s2;
                while (rep_end < text.size() && loudr_py_word_char(text[rep_end])) {
                    ++rep_end;
                }
                for (size_t rep_len = rep_end > s2 ? rep_end - s2 : 0; rep_len >= 1; --rep_len) {
                    const size_t repeated_end = s2 + rep_len;
                    std::string repeated = range_to_utf8(text, s2, repeated_end);
                    size_t s3 = repeated_end;
                    while (s3 < text.size() && (text[s3] == ' ' || text[s3] == '\t')) {
                        ++s3;
                    }
                    size_t gt_end = 0;
                    if (s3 < text.size() && text[s3] == '>') {
                        gt_end = s3 + 1;
                    } else if (match_lit(text, s3, "&gt;", gt_end)) {
                        // ok
                    } else {
                        continue;
                    }
                    size_t s4 = gt_end;
                    std::string equal;
                    if (s4 < text.size() && text[s4] == '=') {
                        equal = "=";
                        ++s4;
                    }
                    const size_t after_start = s4;
                    size_t s5 = s4;
                    while (s5 < text.size() && (text[s5] == ' ' || text[s5] == '\t')) {
                        ++s5;
                    }
                    std::string after = range_to_utf8(text, after_start, s5);
                    const size_t right_start = s5;
                    size_t right_end = s5;
                    if (right_end < text.size() &&
                        (text[right_end] == '-' || text[right_end] == '+')) {
                        ++right_end;
                    }
                    if (right_end >= text.size() || !loudr_py_word_char(text[right_end])) {
                        continue;
                    }
                    ++right_end;
                    PairedComparison m;
                    m.prefix = prefix_text;
                    m.left = range_to_utf8(text, after_prefix, left_end);
                    m.before = before;
                    m.condition = condition;
                    m.repeated = repeated;
                    m.equal = equal;
                    m.after = after;
                    m.right = range_to_utf8(text, right_start, right_end);
                    m.end = right_end;
                    return m;
                }
            }
        }
    }
    return std::nullopt;
}

std::string drop_paired_comparison(const std::string & text) {
    const std::vector<uint32_t> cps = loudr_utf8_to_codepoints(text);
    std::string out;
    size_t i = 0;
    while (i < cps.size()) {
        const auto match = match_paired_comparison(cps, i);
        if (!match) {
            out.append(cp_to_utf8(cps[i]));
            ++i;
            continue;
        }
        const PairedComparison & m = *match;
        if ((!m.before.empty() || !m.after.empty()) && m.left != m.repeated) {
            out.append(range_to_utf8(cps, i, m.end));
        } else {
            out.append(m.prefix + m.left + " < " + m.condition + m.repeated + " >" + m.equal +
                       " " + m.right);
        }
        i = m.end;
    }
    return out;
}

// --- compact grouped numbers -------------------------------------------------------

bool is_thousands_space_cp(uint32_t cp) {
    return cp == ' ' || cp == 0xA0 || cp == 0x2009 || cp == 0x202F;
}

std::optional<std::pair<size_t, size_t>> match_spaced_digits(const std::vector<uint32_t> & text,
                                                             size_t i) {
    if (i > 0 && is_ascii_digit_cp(text[i - 1])) {
        return std::nullopt;
    }
    if (i >= text.size() || !is_ascii_digit_cp(text[i])) {
        return std::nullopt;
    }
    size_t scan = i;
    while (scan < text.size() && is_ascii_digit_cp(text[scan])) {
        ++scan;
    }
    size_t groups = 0;
    while (scan + 1 < text.size() && is_thousands_space_cp(text[scan]) &&
           is_ascii_digit_cp(text[scan + 1])) {
        ++scan;
        while (scan < text.size() && is_ascii_digit_cp(text[scan])) {
            ++scan;
        }
        ++groups;
    }
    if (groups == 0) {
        return std::nullopt;
    }
    return std::make_pair(i, scan);
}

std::string compact_grouped_numbers(const std::string & text, const std::string & language,
                                    const LoudrGrammarTable & grammar_table) {
    const auto * grammar = loudr_find_grammar(grammar_table, language);
    if (grammar == nullptr) {
        return text;  // tagged not in supported_languages()
    }
    const std::vector<uint32_t> cps = loudr_utf8_to_codepoints(text);
    std::string out;
    size_t i = 0;
    while (i < cps.size()) {
        const auto span = match_spaced_digits(cps, i);
        if (!span) {
            out.append(cp_to_utf8(cps[i]));
            ++i;
            continue;
        }
        const size_t before = span->first;
        const size_t end = span->second;
        const std::string raw = range_to_utf8(cps, before, end);
        const bool has_previous = before > 0;
        const uint32_t previous = has_previous ? cps[before - 1] : 0;
        const bool has_following = end < cps.size();
        const uint32_t following = has_following ? cps[end] : 0;
        bool keep = false;
        if (previous == '_' || (has_previous && is_word_char_cp(previous))) {
            keep = true;
        } else if (following == '_' || (has_following && is_word_char_cp(following))) {
            keep = true;
        } else if (before >= 2 && (previous == '.' || previous == ',') &&
                   is_ascii_digit_cp(cps[before - 2])) {
            keep = true;
        }
        std::vector<std::string> groups;
        {
            size_t scan = before;
            while (scan < end) {
                while (scan < end && py_isspace_cp(cps[scan])) {
                    ++scan;
                }
                const size_t start = scan;
                while (scan < end && !py_isspace_cp(cps[scan])) {
                    ++scan;
                }
                if (scan > start) {
                    groups.push_back(range_to_utf8(cps, start, scan));
                }
            }
        }
        if (!keep && groups.size() > 1) {
            if (loudr_utf8_to_codepoints(groups[0]).size() > 3) {
                keep = true;
            } else {
                for (size_t g = 1; g < groups.size(); ++g) {
                    if (loudr_utf8_to_codepoints(groups[g]).size() != 3) {
                        keep = true;
                        break;
                    }
                }
            }
        }
        if (!keep) {
            bool all_ascii = true;
            for (size_t scan = before; scan < end; ++scan) {
                if (cps[scan] >= 0x80) {
                    all_ascii = false;
                    break;
                }
            }
            if (all_ascii) {
                const size_t symbol =
                    before - ((has_previous && py_isspace_cp(previous)) ? 2 : 1);
                static const std::vector<uint32_t> kCurrency = {'$', 0xA3, 0x20AC, 0xA5, 0x20B9};
                bool count_after_price = false;
                if (language == "en" && groups.size() == 2 && !groups[1].empty() &&
                    groups[1][0] != '0') {
                    static const std::vector<std::string> kUnits = {
                        "times", "days", "weeks", "months", "years", "hours",
                        "minutes", "seconds", "items", "units",
                    };
                    size_t scan = end;
                    size_t spaces = 0;
                    while (scan < cps.size() && (cps[scan] == ' ' || cps[scan] == '\t')) {
                        ++scan;
                        ++spaces;
                    }
                    if (spaces >= 1) {
                        for (const auto & unit : kUnits) {
                            size_t e = 0;
                            if (match_ci(cps, scan, unit, e)) {
                                if (e >= cps.size() || !is_word_char_cp(cps[e])) {
                                    count_after_price = true;
                                    break;
                                }
                            }
                        }
                    }
                }
                if (count_after_price || symbol >= cps.size() ||
                    std::find(kCurrency.begin(), kCurrency.end(), cps[symbol]) ==
                        kCurrency.end() ||
                    (symbol > 0 && py_isalpha_cp(cps[symbol - 1]))) {
                    keep = true;
                }
            }
        }
        if (keep) {
            out.append(raw);
        } else {
            for (const auto & group : groups) {
                out.append(group);
            }
        }
        i = end;
    }
    return out;
}

// --- footnote markers ---------------------------------------------------------------

std::string drop_footnote_markers(const std::string & text) {
    if (text.find('[') == std::string::npos) {
        return text;
    }
    const std::vector<uint32_t> cps = loudr_utf8_to_codepoints(text);
    auto class_char = [](uint32_t c) {
        return is_ascii_digit_cp(c) || py_isspace_cp(c) || c == ',' || c == ';' || c == '-' ||
               c == 0x2013 || c == 0x2014;
    };
    std::string out;
    size_t i = 0;
    while (i < cps.size()) {
        if (cps[i] == '[') {
            size_t scan = i + 1;
            size_t count = 0;
            while (scan < cps.size() && count < 20 && class_char(cps[scan])) {
                ++scan;
                ++count;
            }
            // The greedy run must be immediately followed by ']'.
            if (count >= 1 && scan < cps.size() && cps[scan] == ']') {
                i = scan + 1;
                continue;
            }
        }
        out.append(cp_to_utf8(cps[i]));
        ++i;
    }
    return out;
}

// --- punctuation for speech -----------------------------------------------------------

std::string punctuation_for_speech(const std::string & text) {
    static const std::vector<uint32_t> kProsodic = {
        '.', ',', '!', '?', ';', ':', 0x2014, 0x2013, 0x2026, '"', 0x201C, 0x201D,
        0x201E, 0x00AB, 0x00BB, '(', ')', '\'', 0x2019, 0x00BF, 0x00A1,
    };
    const std::vector<uint32_t> cps = loudr_utf8_to_codepoints(text);
    std::string out;
    out.reserve(cps.size());
    for (size_t i = 0; i < cps.size(); ++i) {
        const uint32_t sc = cps[i];
        if (py_isalpha_cp(sc) || py_isdecimal_cp(sc) || py_isspace_cp(sc) ||
            std::find(kProsodic.begin(), kProsodic.end(), sc) != kProsodic.end()) {
            out.append(cp_to_utf8(sc));
            continue;
        }
        const bool has_prev = i > 0;
        const bool has_next = i + 1 < cps.size();
        const uint32_t prev = has_prev ? cps[i - 1] : 0;
        const uint32_t nxt = has_next ? cps[i + 1] : 0;
        const bool between_digits =
            has_prev && has_next && py_isdecimal_cp(prev) && py_isdecimal_cp(nxt);
        if (between_digits && (sc == '-' || sc == '/' || sc == ':' || sc == '.')) {
            out.append(cp_to_utf8(sc));
            continue;
        }
        if ((sc == '-' || sc == '+') && has_prev && has_next && is_word_char_cp(prev) &&
            is_word_char_cp(nxt)) {
            out.append(cp_to_utf8(sc));
            continue;
        }
        out.push_back(' ');
    }
    return out;
}
// --- speak_symbols ------------------------------------------------------------------

// _speak_operators: (?<=SPACE)(<=|>=|!=|==|<|>)(?=SPACE) -> the symbol's word.
std::string speak_operators(const std::string & text, const std::string & language,
                            const LoudrGrammarTable & grammar_table) {
    static const std::vector<std::pair<std::string, std::string>> kOperators = {
        {"<=", "\u2264"}, {">=", "\u2265"}, {"!=", "\u2260"},
        {"==", "="},      {"<", "<"},      {">", ">"},
    };
    const std::vector<uint32_t> cps = loudr_utf8_to_codepoints(text);
    std::string out;
    size_t i = 0;
    while (i < cps.size()) {
        bool replaced = false;
        const bool space_before = i > 0 && py_isspace_cp(cps[i - 1]);
        if (space_before) {
            for (const auto & [spelling, symbol] : kOperators) {
                size_t e = 0;
                if (!match_lit(cps, i, spelling, e)) {
                    continue;
                }
                if (e >= cps.size() || !py_isspace_cp(cps[e])) {
                    continue;
                }
                const auto word = loudr_unit_word(symbol, language, grammar_table);
                out.append(word.value_or(spelling));
                i = e;
                replaced = true;
                break;
            }
        }
        if (!replaced) {
            out.append(cp_to_utf8(cps[i]));
            ++i;
        }
    }
    return out;
}

// The scale suffix letters, as character classes: [bB][nN]|[tT][nN]|[kK]|[mM]|[bB]|[tT]
bool match_scale_suffix(const std::vector<uint32_t> & text, size_t pos, std::string & suffix) {
    static const std::vector<std::string> kSuffixes = {"bn", "tn", "k", "m", "b", "t"};
    for (const auto & spelling : kSuffixes) {
        size_t scan = pos;
        bool ok = true;
        for (const char c : spelling) {
            if (scan >= text.size()) {
                ok = false;
                break;
            }
            const uint32_t lower = static_cast<uint32_t>(c);
            const uint32_t upper = static_cast<uint32_t>(std::toupper(static_cast<int>(c)));
            if (text[scan] != lower && text[scan] != upper) {
                ok = false;
                break;
            }
            ++scan;
        }
        if (ok) {
            suffix = spelling;
            // (?![A-Za-z])
            if (scan < text.size() &&
                ((text[scan] >= 'A' && text[scan] <= 'Z') ||
                 (text[scan] >= 'a' && text[scan] <= 'z'))) {
                return false;
            }
            return true;
        }
    }
    return false;
}

std::string scale_after(const std::string & amount, const std::string & suffix,
                        const std::string & spelled, const std::string & language,
                        const LoudrGrammarTable & grammar_table) {
    if (!spelled.empty()) {
        return spelled;
    }
    if (suffix.empty()) {
        return "";
    }
    // Digits of the amount before "." or ",".
    std::string whole;
    for (const char c : amount) {
        if (c == '.' || c == ',') {
            break;
        }
        if (c >= '0' && c <= '9') {
            whole.push_back(c);
        }
    }
    const int64_t count = whole.empty() ? 0 : std::stoll(whole);
    const auto word = loudr_scale_suffix_word(suffix, count, language, grammar_table);
    return word.value_or("");
}

std::string priced(const std::string & amount, const std::string & language,
                   const LoudrGrammarTable & grammar_table) {
    const std::string separator = loudr_decimal_separator(language, grammar_table);
    if (separator == ".") {
        return amount;
    }
    // fullmatch [0-9]+\.[0-9]+ : exactly one dot, digits on both sides.
    size_t dot = std::string::npos;
    size_t dot_count = 0;
    bool all_digits = !amount.empty();
    for (size_t i = 0; i < amount.size(); ++i) {
        if (amount[i] == '.') {
            if (dot == std::string::npos) {
                dot = i;
            }
            ++dot_count;
        } else if (amount[i] < '0' || amount[i] > '9') {
            all_digits = false;
        }
    }
    if (all_digits && dot_count == 1 && dot != std::string::npos && dot > 0 &&
        dot + 1 < amount.size()) {
        std::string out = amount.substr(0, dot);
        out += separator;
        out += amount.substr(dot + 1);
        return out;
    }
    return amount;
}

std::string unscaled_price(const std::string & amount, const std::string & word,
                           const std::string & language) {
    if (language == "en" && (amount == "1" || amount == "1.0" || amount == "1.00") &&
        (word == "dollars" || word == "euros" || word == "pounds")) {
        return "1 " + word.substr(0, word.size() - 1);
    }
    return amount + " " + word;
}

// _letter_before: the character before `at` is a letter (category L).
bool letter_before(const std::vector<uint32_t> & text, size_t at) {
    return at > 0 && py_isalpha_cp(text[at - 1]);
}

// Does `text` start with `key` at position `i`?
bool starts_with_cp(const std::vector<uint32_t> & text, size_t i,
                    const std::vector<uint32_t> & key) {
    if (i + key.size() > text.size()) {
        return false;
    }
    for (size_t j = 0; j < key.size(); ++j) {
        if (text[i + j] != key[j]) {
            return false;
        }
    }
    return true;
}

std::string speak_symbols(const std::string & text, const std::string & language_raw,
                          const LoudrGrammarTable & grammar_table) {
    // language = lang if lang in supported_languages() else "en"
    std::string language =
        loudr_find_grammar(grammar_table, language_raw) != nullptr ? language_raw : "en";
    std::string out = speak_operators(text, language, grammar_table);

    // Prefix currencies first, while the digits still follow the symbol.
    static const std::vector<std::pair<std::string, std::string>> kPrefixCurrencies = {
        {"$", "$"}, {"\u00A3", "\u00A3"}, {"\u20AC", "\u20AC"},
        {"\u00A5", "\u00A5"}, {"\u20B9", "\u20B9"},
    };
    // The written scale-noun alternation for this language.
    const std::vector<std::string> nouns = loudr_scale_nouns(language, grammar_table);
    std::vector<std::string> written_forms;
    for (const auto & noun : nouns) {
        if (noun.empty()) {
            continue;
        }
        // First codepoint uppercased.
        std::string capitalized;
        {
            std::vector<uint32_t> cps = loudr_utf8_to_codepoints(noun);
            const utf8proc_int32_t mapped =
                utf8proc_toupper(static_cast<utf8proc_int32_t>(cps.front()));
            if (mapped > 0) {
                cps.front() = static_cast<uint32_t>(mapped);
            }
            capitalized = loudr_codepoints_to_utf8(cps);
        }
        for (const auto & form : {noun, capitalized}) {
            if (std::find(written_forms.begin(), written_forms.end(), form) ==
                written_forms.end()) {
                written_forms.push_back(form);
            }
        }
    }

    for (const auto & [symbol, _unused] : kPrefixCurrencies) {
        (void)_unused;
        const auto word = loudr_unit_word(symbol, language, grammar_table);
        if (!word) {
            continue;
        }
        std::vector<uint32_t> cps = loudr_utf8_to_codepoints(out);
        std::string next;
        const std::vector<uint32_t> symbol_cps = loudr_utf8_to_codepoints(symbol);
        size_t i = 0;
        while (i < cps.size()) {
            bool matched = false;
            if (starts_with_cp(cps, i, symbol_cps)) {
                size_t scan = i + symbol_cps.size();
                // SPACE?
                if (scan < cps.size() && py_isspace_cp(cps[scan])) {
                    ++scan;
                }
                // ([0-9]+(?:[.,][0-9]+)*)
                size_t amount_start = scan;
                if (scan < cps.size() && is_ascii_digit_cp(cps[scan])) {
                    while (scan < cps.size() && is_ascii_digit_cp(cps[scan])) {
                        ++scan;
                    }
                    while (scan + 1 < cps.size() && (cps[scan] == '.' || cps[scan] == ',') &&
                           is_ascii_digit_cp(cps[scan + 1])) {
                        ++scan;
                        while (scan < cps.size() && is_ascii_digit_cp(cps[scan])) {
                            ++scan;
                        }
                    }
                }
                if (scan > amount_start) {
                    std::string amount = range_to_utf8(cps, amount_start, scan);
                    // (?:scale)?
                    std::string suffix;
                    std::string spelled;
                    bool has_scale = false;
                    size_t after_scale = scan;
                    std::string letter_suffix;
                    if (match_scale_suffix(cps, scan, letter_suffix)) {
                        suffix = letter_suffix;
                        after_scale = scan;
                        // Re-derive the scan end: the suffix classes are 1-2 chars.
                        after_scale = scan + letter_suffix.size();
                        has_scale = true;
                    } else if (!written_forms.empty()) {
                        // SPACE(written): one whitespace then a written noun.
                        if (scan < cps.size() && py_isspace_cp(cps[scan])) {
                            size_t noun_scan = scan + 1;
                            for (const auto & form : written_forms) {
                                size_t e = 0;
                                if (match_ci(cps, noun_scan, form, e)) {
                                    if (e >= cps.size() ||
                                        !((cps[e] >= 'A' && cps[e] <= 'Z') ||
                                          (cps[e] >= 'a' && cps[e] <= 'z'))) {
                                        spelled = form;
                                        after_scale = e;
                                        has_scale = true;
                                        break;
                                    }
                                }
                            }
                        }
                    }
                    (void)after_scale;
                    (void)has_scale;
                    if (!letter_before(cps, i)) {
                        std::string said_amount = priced(amount, language, grammar_table);
                        const std::string said =
                            scale_after(amount, suffix, spelled, language, grammar_table);
                        std::string replacement;
                        if (!suffix.empty() && said.empty()) {
                            replacement = said_amount + " " + *word + suffix;
                        } else if (!said.empty()) {
                            replacement = said_amount + " " + said + " " + *word;
                        } else {
                            replacement = unscaled_price(said_amount, *word, language);
                        }
                        next.append(replacement);
                        i = scan;
                        if (has_scale) {
                            i = after_scale;
                        }
                        matched = true;
                    }
                }
            }
            if (!matched) {
                next.append(cp_to_utf8(cps[i]));
                ++i;
            }
        }
        out = next;
    }

    // Suffix currencies: the same amount with the symbol behind it.
    static const std::vector<std::string> kSuffixCurrencies = {
        "$", "\u00A3", "\u20AC", "\u00A5", "\u20B9", "\u00A2"};
    for (const auto & symbol : kSuffixCurrencies) {
        const auto word = loudr_unit_word(symbol, language, grammar_table);
        if (!word || out.find(symbol) == std::string::npos) {
            continue;
        }
        std::vector<uint32_t> cps = loudr_utf8_to_codepoints(out);
        std::string next;
        const std::vector<uint32_t> symbol_cps = loudr_utf8_to_codepoints(symbol);
        size_t i = 0;
        while (i < cps.size()) {
            // ([0-9]+(?:[.,][0-9]+)*)SPACE? symbol
            size_t scan = i;
            if (scan < cps.size() && is_ascii_digit_cp(cps[scan])) {
                size_t amount_start = scan;
                while (scan < cps.size() && is_ascii_digit_cp(cps[scan])) {
                    ++scan;
                }
                while (scan + 1 < cps.size() && (cps[scan] == '.' || cps[scan] == ',') &&
                       is_ascii_digit_cp(cps[scan + 1])) {
                    ++scan;
                    while (scan < cps.size() && is_ascii_digit_cp(cps[scan])) {
                        ++scan;
                    }
                }
                size_t amount_end = scan;
                if (scan < cps.size() && py_isspace_cp(cps[scan])) {
                    ++scan;
                }
                if (starts_with_cp(cps, scan, symbol_cps)) {
                    std::string amount = range_to_utf8(cps, amount_start, amount_end);
                    next.append(unscaled_price(priced(amount, language, grammar_table), *word,
                                               language));
                    i = scan + symbol_cps.size();
                    continue;
                }
            }
            next.append(cp_to_utf8(cps[i]));
            ++i;
        }
        out = next;
    }

    // The spoken symbol table, then the mark rules.
    static const std::vector<std::string> kSpokenSymbols = {
        "%", "\u00B0", "\u00A2", "\u20AC", "\u00A3", "\u00A5", "\u20B9",
        "\u00D7", "\u00F7", "\u2248", "\u2265", "\u2264", "\u2260", "\u00B1",
        "\u2192", "\u2190", "\u21D2", "\u2713", "\u2714", "\u2717", "\u2718",
        "\u2022", "\u00B7", "\u25AA", "\u25E6", "\u2026", "&", "@",
    };
    static const std::unordered_map<std::string, std::string> kSymbolMarks = {
        {"\u2192", ","}, {"\u2190", ","}, {"\u21D2", ","}, {"\u2022", ","},
        {"\u00B7", ","}, {"\u25AA", ","}, {"\u25E6", ","}, {"\u2026", "..."},
    };
    for (const auto & symbol : kSpokenSymbols) {
        if (out.find(symbol) == std::string::npos) {
            continue;
        }
        std::string replacement;
        const auto word = loudr_unit_word(symbol, language, grammar_table);
        if (word) {
            replacement = *word;
        } else {
            const auto mark = kSymbolMarks.find(symbol);
            if (mark == kSymbolMarks.end()) {
                continue;
            }
            replacement = mark->second;
        }
        std::string spaced;
        if (replacement.size() == 1 && (replacement == "," || replacement == ".")) {
            // One codepoint check: the replacement is ASCII punctuation here.
            spaced = replacement + " ";
        } else {
            spaced = " " + replacement + " ";
        }
        // str.replace: every occurrence.
        std::string result;
        size_t scan = 0;
        while (scan < out.size()) {
            if (out.compare(scan, symbol.size(), symbol) == 0) {
                result += spaced;
                scan += symbol.size();
            } else {
                result.push_back(out[scan]);
                ++scan;
            }
        }
        out = result;
    }
    return out;
}

// --- fold_numerals --------------------------------------------------------------------

bool folded_numeral(uint32_t cp, const LoudrNumerals & numerals, std::string & spelled,
                    bool & is_digit) {
    if (cp >= 0x30 && cp <= 0x39) {
        return false;  // ASCII digits stay.
    }
    const auto found = numerals.spelled.find(static_cast<int64_t>(cp));
    if (found != numerals.spelled.end()) {
        spelled = found->second;
        is_digit = false;
        return true;
    }
    auto it = std::upper_bound(numerals.decimal_zeros.begin(), numerals.decimal_zeros.end(),
                               static_cast<int64_t>(cp));
    if (it != numerals.decimal_zeros.begin()) {
        const int64_t offset = static_cast<int64_t>(cp) - *(it - 1);
        if (offset >= 0 && offset <= 9) {
            spelled = std::to_string(static_cast<int>(offset));
            is_digit = true;
            return true;
        }
    }
    return false;
}

std::string fold_numerals(const std::string & text, const LoudrNumerals & numerals) {
    const std::vector<uint32_t> cps = loudr_utf8_to_codepoints(text);
    bool any = false;
    for (uint32_t cp : cps) {
        std::string spelled;
        bool is_digit = false;
        if (folded_numeral(cp, numerals, spelled, is_digit)) {
            any = true;
            break;
        }
    }
    if (!any) {
        return text;
    }
    std::vector<uint32_t> out;
    for (size_t i = 0; i < cps.size(); ++i) {
        std::string spelled;
        bool is_digit = false;
        if (!folded_numeral(cps[i], numerals, spelled, is_digit)) {
            out.push_back(cps[i]);
            continue;
        }
        std::vector<uint32_t> spelled_cps = loudr_utf8_to_codepoints(spelled);
        for (auto & c : spelled_cps) {
            if (c == '/') {
                c = 0xF7;  // A slash inside a spelled numeral is a fraction bar.
            }
        }
        if (is_digit) {
            out.insert(out.end(), spelled_cps.begin(), spelled_cps.end());
            continue;
        }
        if (!out.empty() && is_word_char_cp(out.back())) {
            out.push_back(' ');
        }
        out.insert(out.end(), spelled_cps.begin(), spelled_cps.end());
        if (i + 1 < cps.size() && is_word_char_cp(cps[i + 1])) {
            out.push_back(' ');
        }
    }
    return loudr_codepoints_to_utf8(out);
}

// --- expand_polish_quantities ----------------------------------------------------------

const std::vector<std::string> & pl_kg_forms() {
    static const std::vector<std::string> kForms = {"kilogram", "kilogramy", "kilogramów",
                                                    "kilograma"};
    return kForms;
}
const std::vector<std::string> & pl_m2_forms() {
    static const std::vector<std::string> kForms = {"metr kwadratowy", "metry kwadratowe",
                                                    "metrów kwadratowych", "metra kwadratowego"};
    return kForms;
}

// The scale-word law shared by the grammar and the Polish unit tables.
std::string scale_word_forms(int64_t count, const std::vector<std::string> & forms) {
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

std::string polish_price(const std::string & digits, const std::string & fraction) {
    const int64_t count = digits.empty() ? 0 : std::stoll(digits);
    static const std::vector<std::string> kZloty = {"złoty", "złote", "złotych"};
    const std::string major = digits + " " + scale_word_forms(count, kZloty);
    std::string padded = fraction;
    while (padded.size() < 2) {
        padded.push_back('0');  // fraction.ljust(2, "0")
    }
    const int64_t cents = padded.empty() ? 0 : std::stoll(padded);
    if (!cents) {
        return major;
    }
    static const std::vector<std::string> kGrosz = {"grosz", "grosze", "groszy"};
    const std::string minor = std::to_string(cents) + " " + scale_word_forms(cents, kGrosz);
    return count ? (major + " i " + minor) : minor;
}

std::string pl_genitive(int64_t total) {
    static const std::vector<std::string> kGenitive = {
        "dwóch", "trzech", "czterech", "pięciu", "sześciu", "siedmiu", "ośmiu",
        "dziewięciu", "dziesięciu",
    };
    const size_t index = static_cast<size_t>(total - 2);
    return index < kGenitive.size() ? kGenitive[index] : std::to_string(total);
}

bool pl_is_feminine_choice(const std::string & noun) {
    static const std::vector<std::string> kFeminine = {"ofert", "opcji", "pozycji",
                                                       "propozycji", "wiadomości"};
    return std::find(kFeminine.begin(), kFeminine.end(), noun) != kFeminine.end();
}

size_t codepoint_count(const std::string & s) {
    return loudr_utf8_to_codepoints(s).size();
}

std::string strip_zeros(const std::string & s) {
    size_t begin = 0;
    size_t end = s.size();
    while (begin < end && s[begin] == '0') {
        ++begin;
    }
    while (end > begin && s[end - 1] == '0') {
        --end;
    }
    return s.substr(begin, end - begin);
}

// _PL_CHOICE: (?<!\w)(verb) +([1-9]) +z +(10|[2-9]) +(noun)(?!\w)
std::string pl_choice_pass(const std::string & text) {
    static const std::vector<std::string> kVerbs = {"wybierz", "zaznacz", "wskaż"};
    static const std::vector<std::string> kNouns = {
        "ofert", "opcji", "pozycji", "propozycji", "wiadomości", "produktów",
        "plików", "biletów", "elementów",
    };
    const std::vector<uint32_t> cps = loudr_utf8_to_codepoints(text);
    std::string out;
    size_t i = 0;
    while (i < cps.size()) {
        bool matched = false;
        const bool lookbehind_ok = i == 0 || !is_word_char_cp(cps[i - 1]);
        if (lookbehind_ok) {
            for (const auto & verb : kVerbs) {
                size_t verb_end = 0;
                if (!match_ci(cps, i, verb, verb_end)) {
                    continue;
                }
                size_t scan = verb_end;
                while (scan < cps.size() && cps[scan] == ' ') {
                    ++scan;
                }
                if (scan >= cps.size() || cps[scan] < '1' || cps[scan] > '9') {
                    continue;
                }
                const std::string count = cp_to_utf8(cps[scan]);
                ++scan;
                while (scan < cps.size() && cps[scan] == ' ') {
                    ++scan;
                }
                if (scan >= cps.size() || cps[scan] != 'z') {
                    continue;
                }
                ++scan;
                while (scan < cps.size() && cps[scan] == ' ') {
                    ++scan;
                }
                // (10|[2-9]): "10" first, then a single 2-9.
                std::string total;
                if (scan + 1 < cps.size() && cps[scan] == '1' && cps[scan + 1] == '0') {
                    total = "10";
                    scan += 2;
                } else if (scan < cps.size() && cps[scan] >= '2' && cps[scan] <= '9') {
                    total = cp_to_utf8(cps[scan]);
                    ++scan;
                } else {
                    continue;
                }
                while (scan < cps.size() && cps[scan] == ' ') {
                    ++scan;
                }
                // noun: case-sensitive lowercase alternation, first match.
                std::string noun;
                size_t noun_end = 0;
                bool noun_matched = false;
                for (const auto & candidate : kNouns) {
                    size_t e = 0;
                    if (match_lit(cps, scan, candidate, e)) {
                        noun = candidate;
                        noun_end = e;
                        noun_matched = true;
                        break;
                    }
                }
                if (!noun_matched) {
                    continue;
                }
                if (noun_end < cps.size() && is_word_char_cp(cps[noun_end])) {
                    continue;  // (?!\w)
                }
                const int64_t total_value = std::stoll(total);
                std::string selected = count;
                if (pl_is_feminine_choice(noun)) {
                    if (count == "1") {
                        selected = "jedną";
                    } else if (count == "2") {
                        selected = "dwie";
                    }
                }
                out.append(range_to_utf8(cps, i, verb_end));  // \1 as written
                out.append(" " + selected + " z " + pl_genitive(total_value) + " " + noun);
                i = noun_end;
                matched = true;
                break;
            }
        }
        if (!matched) {
            out.append(cp_to_utf8(cps[i]));
            ++i;
        }
    }
    return out;
}

// _PL_MESSAGES: (?<!\w)([Mm]asz) +2( +(?:nowe +)?wiadomości)(?!\w) -> \1 dwie\2
std::string pl_messages_pass(const std::string & text) {
    const std::vector<uint32_t> cps = loudr_utf8_to_codepoints(text);
    std::string out;
    size_t i = 0;
    while (i < cps.size()) {
        bool matched = false;
        const bool lookbehind_ok = i == 0 || !is_word_char_cp(cps[i - 1]);
        if (lookbehind_ok) {
            size_t verb_end = 0;
            if (match_ci(cps, i, "masz", verb_end)) {
                size_t scan = verb_end;
                while (scan < cps.size() && cps[scan] == ' ') {
                    ++scan;
                }
                if (scan < cps.size() && cps[scan] == '2') {
                    const size_t after_two = scan + 1;
                    // group2: +(?:nowe +)?wiadomości
                    size_t g2 = after_two;
                    while (g2 < cps.size() && cps[g2] == ' ') {
                        ++g2;
                    }
                    size_t nowe_end = 0;
                    if (match_ci(cps, g2, "nowe", nowe_end)) {
                        size_t s2 = nowe_end;
                        while (s2 < cps.size() && cps[s2] == ' ') {
                            ++s2;
                        }
                        g2 = s2;
                    }
                    size_t wiad_end = 0;
                    if (match_ci(cps, g2, "wiadomości", wiad_end) &&
                        (wiad_end >= cps.size() || !is_word_char_cp(cps[wiad_end]))) {
                        out.append(range_to_utf8(cps, i, verb_end));  // \1
                        out.append(" dwie");
                        out.append(range_to_utf8(cps, after_two, wiad_end));  // \2
                        i = wiad_end;
                        matched = true;
                    }
                }
            }
        }
        if (!matched) {
            out.append(cp_to_utf8(cps[i]));
            ++i;
        }
    }
    return out;
}

// _PL_QUANTITY: ([0-9]+(?:[ \u00a0\u202f][0-9]{3})*)(?:,([0-9]+))?(?:[ \t\u00a0\u202f]*(zł|kg|m²))?
std::string pl_quantity_pass(const std::string & text) {
    const std::vector<uint32_t> cps = loudr_utf8_to_codepoints(text);
    std::string out;
    size_t i = 0;
    auto is_group_space = [](uint32_t c) {
        return c == ' ' || c == 0xA0 || c == 0x202F;
    };
    while (i < cps.size()) {
        bool matched = false;
        if (is_ascii_digit_cp(cps[i])) {
            size_t scan = i;
            while (scan < cps.size() && is_ascii_digit_cp(cps[scan])) {
                ++scan;
            }
            while (scan + 3 < cps.size() && is_group_space(cps[scan]) &&
                   is_ascii_digit_cp(cps[scan + 1]) && is_ascii_digit_cp(cps[scan + 2]) &&
                   is_ascii_digit_cp(cps[scan + 3])) {
                scan += 4;
            }
            const size_t written_end = scan;
            // (?:,([0-9]+))?
            std::string fraction;
            if (scan < cps.size() && cps[scan] == ',') {
                size_t f = scan + 1;
                const size_t fstart = f;
                while (f < cps.size() && is_ascii_digit_cp(cps[f])) {
                    ++f;
                }
                if (f > fstart) {
                    fraction = range_to_utf8(cps, fstart, f);
                    scan = f;
                }
            }
            // (?:[ \t\u00a0\u202f]*(zł|kg|m²))?
            std::string unit;
            {
                size_t u = scan;
                while (u < cps.size() &&
                       (cps[u] == ' ' || cps[u] == '\t' || cps[u] == 0xA0 || cps[u] == 0x202F)) {
                    ++u;
                }
                size_t e = 0;
                if (match_lit(cps, u, "zł", e)) {
                    unit = "zł";
                    scan = e;
                } else if (match_lit(cps, u, "kg", e)) {
                    unit = "kg";
                    scan = e;
                } else if (match_lit(cps, u, "m²", e)) {
                    unit = "m²";
                    scan = e;
                }
            }
            if (!unit.empty()) {
                // Guards.
                const bool prev_guard =
                    i > 0 && (is_word_char_cp(cps[i - 1]) || cps[i - 1] == '_');
                const bool next_guard =
                    scan < cps.size() && (is_word_char_cp(cps[scan]) || cps[scan] == '_');
                const bool frac_guard = i >= 2 && (cps[i - 1] == '.' || cps[i - 1] == ',') &&
                                        is_ascii_digit_cp(cps[i - 2]);
                if (!prev_guard && !next_guard && !frac_guard) {
                    // Split the written run into groups; join the digits.
                    std::vector<std::string> groups;
                    std::string digits;
                    {
                        size_t gs = i;
                        while (gs < written_end) {
                            if (is_group_space(cps[gs])) {
                                ++gs;
                                continue;
                            }
                            const size_t start = gs;
                            while (gs < written_end && !is_group_space(cps[gs])) {
                                ++gs;
                            }
                            const std::string group =
                                range_to_utf8(cps, start, gs);
                            groups.push_back(group);
                            digits += group;
                        }
                    }
                    const size_t digit_count = codepoint_count(digits);
                    bool reject = digit_count > 9;
                    if (!reject && groups.size() > 1 && codepoint_count(groups[0]) > 3) {
                        reject = true;
                    }
                    if (!reject && digit_count > 1 && digits.front() == '0') {
                        reject = true;
                    }
                    if (!reject && codepoint_count(fraction) > (unit == "zł" ? 2 : 6)) {
                        reject = true;
                    }
                    if (!reject) {
                        std::string replacement;
                        if (unit == "zł") {
                            replacement = polish_price(digits, fraction);
                        } else {
                            const auto & forms = (unit == "kg") ? pl_kg_forms() : pl_m2_forms();
                            if (!strip_zeros(fraction).empty()) {
                                replacement = digits + "," + fraction + " " + forms[3];
                            } else {
                                replacement = digits + " " +
                                              scale_word_forms(std::stoll(digits),
                                                               {forms[0], forms[1], forms[2]});
                            }
                        }
                        out.append(replacement);
                        i = scan;
                        matched = true;
                    }
                }
            }
        }
        if (!matched) {
            out.append(cp_to_utf8(cps[i]));
            ++i;
        }
    }
    return out;
}

std::string expand_polish_quantities(const std::string & text,
                                     const LoudrGrammarTable & grammar_table) {
    (void)grammar_table;
    std::string out = pl_choice_pass(text);
    out = pl_messages_pass(out);
    out = pl_quantity_pass(out);
    return out;
}
// --- lexical respelling (Polish) ------------------------------------------------------

// _lookup: curated lexicon first, then the keep-Polish gate, then the tail.
std::optional<std::string> respell_lookup(const std::string & word, const LoudrFunnelData & data) {
    const auto curated = data.rules.lexicon.find(word);
    if (curated != data.rules.lexicon.end()) {
        return curated->second;
    }
    if (data.rules.keep_polish.count(word)) {
        return std::nullopt;
    }
    const auto tail = data.respell.respell.find(word);
    if (tail != data.respell.respell.end()) {
        return tail->second;
    }
    return std::nullopt;
}

std::string match_case(const std::string & original, const std::string & respelled) {
    if (original.empty() || !str_upper_first(original)) {
        return respelled;
    }
    return upper_first(respelled);
}

// Polish digit words for 0-9 (for reading a token character by character).
const std::unordered_map<std::string, std::string> & pl_digit_words(
    const LoudrGrammarTable & grammar_table) {
    static std::unordered_map<std::string, std::string> kWords;
    static bool loaded = false;
    if (!loaded) {
        const auto * grammar = loudr_find_grammar(grammar_table, "pl");
        for (int d = 0; d < 10; ++d) {
            kWords[std::to_string(d)] =
                grammar ? loudr_cardinal(d, *grammar) : std::to_string(d);
        }
        loaded = true;
    }
    return kWords;
}

// ASCII letter names for mixed letter-digit tokens (the Polish table, narrowed
// to ASCII so Ż1 stays written).
const std::unordered_map<std::string, std::string> & pl_code_letter_names(
    const LoudrLetterTables & tables) {
    static std::unordered_map<std::string, std::string> kNames;
    static bool loaded = false;
    if (!loaded) {
        for (char c = 'a'; c <= 'z'; ++c) {
            const std::string ch(1, c);
            const auto name = loudr_letter_name(tables, ch, "pl");
            if (name) {
                kNames.emplace(ch, *name);
            }
        }
        loaded = true;
    }
    return kNames;
}

// _spelled_acronym: the acronym reading, with the length cap.
std::optional<std::string> spelled_acronym_pl(const std::string & word,
                                              const LoudrLetterTables & tables) {
    if (codepoint_count(word) > 5) {
        return std::nullopt;
    }
    return loudr_spell_acronym(tables, word, "pl");
}

// _number_words: a digit run as Polish cardinals, or nothing to leave alone.
std::optional<std::string> number_words_pl(const std::string & token,
                                           const LoudrGrammarTable & grammar_table) {
    if (codepoint_count(token) > 6 || (token.size() > 1 && token[0] == '0')) {
        return std::nullopt;
    }
    const std::vector<uint32_t> cps = loudr_utf8_to_codepoints(token);
    for (uint32_t cp : cps) {
        if (cat_of(cp) != UTF8PROC_CATEGORY_ND) {
            return std::nullopt;  // isdecimal, not isdigit
        }
    }
    const auto * grammar = loudr_find_grammar(grammar_table, "pl");
    if (grammar == nullptr) {
        return std::nullopt;
    }
    return loudr_cardinal(std::stoll(token), *grammar);
}

// _spelled_code_token: R2 as "er dwa", or nothing.
std::optional<std::string> spelled_code_token(const std::string & word,
                                              const LoudrFunnelData & data) {
    bool has_letter = false;
    bool has_digit = false;
    const std::vector<uint32_t> cps = loudr_utf8_to_codepoints(word);
    for (uint32_t cp : cps) {
        if (py_isalpha_cp(cp)) {
            has_letter = true;
        }
        if (cat_of(cp) == UTF8PROC_CATEGORY_ND) {
            has_digit = true;
        }
    }
    if (!has_letter || !has_digit || codepoint_count(word) > 8) {
        return std::nullopt;
    }
    const auto & digits = pl_digit_words(data.numbers);
    const auto & letters = pl_code_letter_names(data.letters);
    std::vector<std::string> parts;
    for (uint32_t cp : cps) {
        const std::string ch = cp_to_utf8(cp);
        const auto digit = digits.find(ch);
        if (digit != digits.end()) {
            parts.push_back(digit->second);
            continue;
        }
        const auto name = letters.find(lower_word(ch));
        if (name == letters.end()) {
            return std::nullopt;  // A letter with no ASCII name refuses the token.
        }
        parts.push_back(name->second);
    }
    if (parts.empty()) {
        return std::nullopt;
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

// _respelled: the one-word decision chain.
std::string respelled_word(const std::string & word, const LoudrFunnelData & data) {
    const auto code = spelled_code_token(word, data);
    if (code) {
        return *code;
    }
    const std::string lower = lower_word(word);
    const auto hit = respell_lookup(lower, data);
    if (hit) {
        return match_case(word, *hit);
    }
    // Digits-only tokens (no letters): cardinals when sane, digit by digit.
    bool any_alpha = false;
    for (uint32_t cp : loudr_utf8_to_codepoints(word)) {
        if (py_isalpha_cp(cp)) {
            any_alpha = true;
            break;
        }
    }
    if (!any_alpha) {
        const auto said = number_words_pl(word, data.numbers);
        if (said) {
            return *said;
        }
        const auto & digits = pl_digit_words(data.numbers);
        std::string out;
        for (uint32_t cp : loudr_utf8_to_codepoints(word)) {
            const std::string ch = cp_to_utf8(cp);
            const auto digit = digits.find(ch);
            if (!out.empty()) {
                out += " ";
            }
            out += digit != digits.end() ? digit->second : ch;
        }
        return out;
    }
    if (codepoint_count(lower) <= 3) {
        return word;
    }
    if (data.respell.polish.count(lower)) {
        return word;
    }
    // Inflected: longest dictionary stem + a known Polish ending.
    const std::vector<uint32_t> lower_cps = loudr_utf8_to_codepoints(lower);
    for (size_t cut = lower_cps.size() - 1; cut > 1; --cut) {
        std::string stem = loudr_codepoints_to_utf8(
            std::vector<uint32_t>(lower_cps.begin(), lower_cps.begin() + cut));
        std::string suffix = loudr_codepoints_to_utf8(
            std::vector<uint32_t>(lower_cps.begin() + cut, lower_cps.end()));
        if (!suffix.empty() && (suffix[0] == '\'' ||
                                (static_cast<unsigned char>(suffix[0]) == 0xE2 &&
                                 suffix.size() >= 3))) {
            // Strip a leading apostrophe (U+0027 or U+2019).
            if (suffix[0] == '\'') {
                suffix = suffix.substr(1);
            } else if (suffix.compare(0, 3, "\xe2\x80\x99") == 0) {
                suffix = suffix.substr(3);
            }
        }
        auto stem_hit = respell_lookup(stem, data);
        if (!stem_hit) {
            stem_hit = respell_lookup(stem + "e", data);  // silent-e
        }
        if (!stem_hit || !data.rules.endings.count(suffix)) {
            continue;
        }
        std::string base = *stem_hit;
        std::vector<uint32_t> base_cps = loudr_utf8_to_codepoints(base);
        const std::vector<uint32_t> suffix_cps = loudr_utf8_to_codepoints(suffix);
        auto is_vowel = [](uint32_t c) {
            return c == 'a' || c == 'e' || c == 'i' || c == 'o' || c == 'u' || c == 'y';
        };
        if (!base_cps.empty() && !suffix_cps.empty() && is_vowel(base_cps.back()) &&
            is_vowel(suffix_cps.front())) {
            base_cps.pop_back();
        }
        base = loudr_codepoints_to_utf8(base_cps) + suffix;
        return match_case(word, base);
    }
    return word;
}

// _said_acronyms: which words are pieces of an already-spoken acronym.
std::vector<bool> said_acronyms(const std::vector<std::string> & words,
                                const std::vector<std::string> & seps,
                                const LoudrFunnelData & data) {
    std::vector<bool> said(words.size(), false);
    size_t i = 0;
    while (i < words.size()) {
        size_t end = i + 1;
        while (end < words.size() && seps[end] == "-") {
            ++end;
        }
        std::vector<std::string> slice(words.begin() + i, words.begin() + end);
        int count = loudr_said_parts(data.letters, slice, "pl");
        if (count > 0 && i + static_cast<size_t>(count) < end &&
            data.rules.endings.count(words[i + static_cast<size_t>(count)])) {
            ++count;
        }
        for (int k = 0; k < count; ++k) {
            said[i + static_cast<size_t>(k)] = true;
        }
        i += count > 0 ? static_cast<size_t>(count) : 1;
    }
    return said;
}

// _respell_words: the tokenizer and the run/digit/code-token chain.
std::string respell_words(const std::string & text, const LoudrFunnelData & data) {
    std::vector<std::string> words;
    std::vector<std::string> seps{""};
    bool in_word = false;
    for (uint32_t cp : loudr_utf8_to_codepoints(text)) {
        const bool word_char = py_isalpha_cp(cp) || cat_of(cp) == UTF8PROC_CATEGORY_ND ||
                               cp == '\'' || cp == 0x2019;
        if (word_char) {
            if (!in_word) {
                words.push_back("");
                in_word = true;
            }
            words.back() += cp_to_utf8(cp);
        } else {
            if (in_word) {
                seps.push_back("");
                in_word = false;
            }
            seps.back() += cp_to_utf8(cp);
        }
    }
    if (in_word) {
        seps.push_back("");
    }

    auto is_digits = [](const std::string & w) {
        if (w.empty()) {
            return false;
        }
        for (uint32_t cp : loudr_utf8_to_codepoints(w)) {
            if (cat_of(cp) != UTF8PROC_CATEGORY_ND) {
                return false;
            }
        }
        return true;
    };

    const auto said = said_acronyms(words, seps, data);
    std::vector<bool> is_english(words.size(), false);
    for (size_t k = 0; k < words.size(); ++k) {
        const std::string lower = lower_word(words[k]);
        is_english[k] = !said[k] && !spelled_acronym_pl(words[k], data.letters) &&
                        !data.rules.keep_polish.count(lower) &&
                        !data.rules.function_words.count(lower) &&
                        (respell_lookup(lower, data).has_value() ||
                         data.respell.words.count(lower) > 0);
    }

    std::string out = seps.empty() ? "" : seps[0];
    size_t i = 0;
    while (i < words.size()) {
        if (said[i]) {
            out += words[i] + seps[i + 1];
            ++i;
            continue;
        }
        // Code tokens chained across "." / ",".
        if (spelled_code_token(words[i], data)) {
            size_t end = i;
            while (end + 1 < words.size() && (seps[end + 1] == "." || seps[end + 1] == ",") &&
                   (is_digits(words[end + 1]) || spelled_code_token(words[end + 1], data))) {
                ++end;
            }
            if (end > i) {
                for (size_t k = i; k <= end; ++k) {
                    out += words[k] + seps[k + 1];
                }
                i = end + 1;
                continue;
            }
        }
        if (is_digits(words[i])) {
            size_t end = i;
            while (end + 1 < words.size() && is_digits(words[end + 1]) &&
                   (seps[end + 1] == "." || seps[end + 1] == ",")) {
                ++end;
            }
            const size_t groups = end - i + 1;
            if (groups >= 3) {
                for (size_t k = i; k <= end; ++k) {
                    out += words[k] + seps[k + 1];
                }
                i = end + 1;
                continue;
            }
            if (groups == 2) {
                const auto & digits = pl_digit_words(data.numbers);
                const auto whole = number_words_pl(words[i], data.numbers);
                std::string frac;
                for (uint32_t cp : loudr_utf8_to_codepoints(words[i + 1])) {
                    const std::string ch = cp_to_utf8(cp);
                    const auto digit = digits.find(ch);
                    if (digit != digits.end()) {
                        if (!frac.empty()) {
                            frac += " ";
                        }
                        frac += digit->second;
                    }
                }
                out += (whole.value_or(words[i])) + " przecinek " + frac + seps[i + 2];
                i += 2;
                continue;
            }
        }
        if (is_english[i]) {
            size_t j = i;
            while (j < words.size() && is_english[j]) {
                ++j;
            }
            if (j - i >= 4) {
                for (size_t k = i; k < j; ++k) {
                    const std::string lower = lower_word(words[k]);
                    std::string hit;
                    const auto curated = data.rules.lexicon.find(lower);
                    if (curated != data.rules.lexicon.end()) {
                        hit = curated->second;
                    } else {
                        const auto all = data.respell.respell_all.find(lower);
                        if (all != data.respell.respell_all.end()) {
                            hit = all->second;
                        }
                    }
                    out += match_case(words[k], hit.empty() ? words[k] : hit) + seps[k + 1];
                }
                i = j;
                continue;
            }
        }
        out += respelled_word(words[i], data) + seps[i + 1];
        ++i;
    }
    return out;
}

// _respell_symbols: the math/unit symbol rules (a no-op inside speech_text,
// where every rule is already spent; reachable only via a direct call).
std::string respell_symbols(const std::string & text) {
    struct Rule {
        const char * replacement;
        int kind;  // 0: (?<=d)WS?%  1: °C  2: °  3: /  4: *  5: ^  6: =  7: +  8: <  9: >  10: -
    };
    static const Rule kRules[] = {
        {" procent", 0},          {" stopni Celsjusza", 1}, {" stopni", 2},
        {" przez ", 3},           {" razy ", 4},            {" do potęgi ", 5},
        {" równa się ", 6},       {" plus ", 7},            {" mniejsze niż ", 8},
        {" większe niż ", 9},     {" minus ", 10},
    };
    std::string out = text;
    for (const auto & rule : kRules) {
        const std::vector<uint32_t> cps = loudr_utf8_to_codepoints(out);
        std::string next;
        size_t i = 0;
        while (i < cps.size()) {
            bool matched = false;
            const bool digit_before = i > 0 && is_ascii_digit_cp(cps[i - 1]);
            if (rule.kind == 0 && digit_before) {
                size_t scan = i;
                if (scan < cps.size() && py_isspace_cp(cps[scan])) {
                    ++scan;
                }
                if (scan < cps.size() && cps[scan] == '%') {
                    next += rule.replacement;
                    i = scan + 1;
                    matched = true;
                }
            } else if ((rule.kind == 1 || rule.kind == 2) && digit_before) {
                size_t scan = i;
                if (scan < cps.size() && py_isspace_cp(cps[scan])) {
                    ++scan;
                }
                if (rule.kind == 1) {
                    size_t e = 0;
                    if (match_lit(cps, scan, "\u00B0C", e)) {
                        next += rule.replacement;
                        i = e;
                        matched = true;
                    }
                } else if (scan < cps.size() && cps[scan] == 0xB0) {
                    next += rule.replacement;
                    i = scan + 1;
                    matched = true;
                }
            } else if ((rule.kind >= 3 && rule.kind <= 5) && digit_before) {
                size_t scan = i;
                while (scan < cps.size() && py_isspace_cp(cps[scan])) {
                    ++scan;
                }
                const uint32_t mark = rule.kind == 3 ? '/' : (rule.kind == 4 ? '*' : '^');
                if (scan < cps.size() && cps[scan] == mark) {
                    ++scan;
                    while (scan < cps.size() && py_isspace_cp(cps[scan])) {
                        ++scan;
                    }
                    if (scan < cps.size() && is_ascii_digit_cp(cps[scan])) {
                        next += rule.replacement;
                        i = scan;
                        matched = true;
                    }
                }
            } else if (rule.kind >= 6) {
                // SPACE mark SPACE
                const uint32_t mark = rule.kind == 6   ? '='
                                      : rule.kind == 7 ? '+'
                                      : rule.kind == 8 ? '<'
                                      : rule.kind == 9 ? '>'
                                                       : '-';
                size_t scan = i;
                size_t spaces_before = 0;
                while (scan < cps.size() && py_isspace_cp(cps[scan])) {
                    ++scan;
                    ++spaces_before;
                }
                if (spaces_before >= 1 && scan < cps.size() && cps[scan] == mark) {
                    ++scan;
                    size_t spaces_after = 0;
                    while (scan < cps.size() && py_isspace_cp(cps[scan])) {
                        ++scan;
                        ++spaces_after;
                    }
                    if (spaces_after >= 1) {
                        next += rule.replacement;
                        i = scan;
                        matched = true;
                    }
                }
            }
            if (!matched) {
                next.append(cp_to_utf8(cps[i]));
                ++i;
            }
        }
        out = next;
    }
    return out;
}

// _respell_phrases: multi-word anglicisms respelled as a unit, in file order.
std::string respell_phrases(const std::string & text, const LoudrPolishRules & rules) {
    std::string out = text;
    for (const auto & [phrase, spoken] : rules.phrases) {
        const std::vector<uint32_t> cps = loudr_utf8_to_codepoints(out);
        std::string next;
        size_t i = 0;
        while (i < cps.size()) {
            size_t e = 0;
            if (match_ci(cps, i, phrase, e)) {
                next += spoken;
                i = e;
            } else {
                next.append(cp_to_utf8(cps[i]));
                ++i;
            }
        }
        out = next;
    }
    return out;
}

}  // namespace

std::string loudr_lexical_respelling(const std::string & text, const std::string & language,
                                     const LoudrFunnelData & data) {
    // Only Polish has a lexicon; every other language returns the text.
    if (language.empty() || lower_word(language) != "pl") {
        return text;
    }
    std::string out = respell_symbols(text);
    out = respell_phrases(out, data.rules);
    out = respell_words(out, data);
    return out;
}

// --- the funnel pipeline --------------------------------------------------------------

// Cleanup 1: [ \t]{2,} -> " ".
std::string collapse_space_tabs(const std::string & text) {
    const std::vector<uint32_t> cps = loudr_utf8_to_codepoints(text);
    std::string out;
    size_t i = 0;
    while (i < cps.size()) {
        if (cps[i] == ' ' || cps[i] == '\t') {
            while (i < cps.size() && (cps[i] == ' ' || cps[i] == '\t')) {
                ++i;
            }
            out.push_back(' ');
            continue;
        }
        out.append(cp_to_utf8(cps[i]));
        ++i;
    }
    return out;
}

// Cleanup 2: [WS]+([.,;:!?]) -> \1 (no space before punctuation).
std::string drop_space_before_punct(const std::string & text) {
    static const std::vector<uint32_t> kPunct = {'.', ',', ';', ':', '!', '?'};
    const std::vector<uint32_t> cps = loudr_utf8_to_codepoints(text);
    std::string out;
    size_t i = 0;
    while (i < cps.size()) {
        if (py_isspace_cp(cps[i])) {
            size_t scan = i;
            while (scan < cps.size() && py_isspace_cp(cps[scan])) {
                ++scan;
            }
            if (scan < cps.size() &&
                std::find(kPunct.begin(), kPunct.end(), cps[scan]) != kPunct.end()) {
                out.append(cp_to_utf8(cps[scan]));  // Drop the space run.
                i = scan + 1;
            } else {
                out.append(range_to_utf8(cps, i, scan));
                i = scan;
            }
            continue;
        }
        out.append(cp_to_utf8(cps[i]));
        ++i;
    }
    return out;
}

// Cleanup 3: ([.,;:])(?:[WS]*[.,;:])+" -> \1 (collapse clause-mark runs).
std::string collapse_clause_marks(const std::string & text) {
    static const std::vector<uint32_t> kClause = {'.', ',', ';', ':'};
    const std::vector<uint32_t> cps = loudr_utf8_to_codepoints(text);
    std::string out;
    size_t i = 0;
    while (i < cps.size()) {
        if (std::find(kClause.begin(), kClause.end(), cps[i]) != kClause.end()) {
            out.append(cp_to_utf8(cps[i]));  // group 1
            size_t j = i + 1;
            size_t subsequent = 0;
            while (true) {
                size_t k = j;
                while (k < cps.size() && py_isspace_cp(cps[k])) {
                    ++k;
                }
                if (k < cps.size() &&
                    std::find(kClause.begin(), kClause.end(), cps[k]) != kClause.end()) {
                    j = k + 1;
                    ++subsequent;
                } else {
                    break;
                }
            }
            if (subsequent >= 1) {
                i = j;
                continue;
            }
            ++i;
            continue;
        }
        out.append(cp_to_utf8(cps[i]));
        ++i;
    }
    return out;
}

std::string py_strip(const std::string & text) {
    const std::vector<uint32_t> cps = loudr_utf8_to_codepoints(text);
    size_t begin = 0;
    size_t end = cps.size();
    while (begin < end && py_isspace_cp(cps[begin])) {
        ++begin;
    }
    while (end > begin && py_isspace_cp(cps[end - 1])) {
        --end;
    }
    return loudr_codepoints_to_utf8(std::vector<uint32_t>(cps.begin() + begin,
                                                          cps.begin() + end));
}

std::string loudr_speech_text(const std::string & text, const std::string & language,
                              const LoudrFunnelData & data) {
    const std::string lang = language.empty() ? language : lower_word(language);
    const std::string tagged = lang.empty() ? "en" : lang;

    // NFC first, before anything inspects a character.
    std::string out =
        engine::text::normalization::normalize_unicode(text, engine::text::normalization::UnicodeForm::NFC);
    out = loudr_fold_foreign_digits(out, tagged, data.numbers);
    out = strip_invisibles(out);
    out = drop_paired_comparison(out);
    out = drop_markup_tags(out);
    out = entities_pass(out);
    {
        const std::vector<uint32_t> cps = loudr_utf8_to_codepoints(out);
        out = leading_zero_dots(cps);
        out = leading_zero_commas(loudr_utf8_to_codepoints(out));
    }
    out = compact_grouped_numbers(out, tagged, data.numbers);
    if (tagged == "pl") {
        out = expand_polish_quantities(out, data.numbers);
    }
    out = fold_numerals(out, data.numerals);
    out = speak_symbols(out, lang, data.numbers);
    out = drop_footnote_markers(out);
    {
        const auto * grammar = loudr_find_grammar(data.numbers, tagged);
        if (grammar) {
            out = loudr_expand_roman_numerals(out, *grammar);
            out = loudr_spell_acronyms(out, data.letters, tagged);
            out = loudr_expand_dates(out, tagged, data.dates, data.numbers);
            out = loudr_expand_ordinals(out, tagged, data.dates, data.numbers);
            out = loudr_expand_abbreviations(out, tagged, data.numbers);
            out = loudr_expand_times(out, tagged, data.numbers);
            out = loudr_expand_numbers(out, *grammar);
        }
    }
    out = punctuation_for_speech(out);
    out = loudr_lexical_respelling(out, lang, data);
    out = collapse_space_tabs(out);
    out = drop_space_before_punct(out);
    out = collapse_clause_marks(out);
    return py_strip(out);
}

LoudrFunnelData loudr_load_funnel_data(const std::string & numbers_json,
                                       const std::string & numerals_json,
                                       const std::string & respell_json,
                                       const std::string & rules_json) {
    LoudrFunnelData data;
    data.numbers = loudr_parse_number_grammars(numbers_json);
    data.dates = loudr_parse_date_rules(numbers_json);
    data.letters = loudr_parse_letter_tables(numbers_json);
    data.numerals = parse_numerals(numerals_json);
    data.respell = parse_respell(respell_json);
    data.rules = parse_rules(rules_json);
    return data;
}

}  // namespace engine::community_models::loudr::components