// Port of loudkit's frontend/letters.py. See loudr_letters.h for the contract.
#include "loudr_letters.h"

#include "engine/framework/io/json.h"
#include "loudr_numbers.h"
#include "utf8proc.h"

#include <algorithm>
#include <stdexcept>

namespace engine::community_models::loudr::components {

namespace {

using io::json::Value;

constexpr int kMinLetters = 2;
constexpr int kMaxLetters = 5;

// Python str.isalpha(): every character a letter (category L*).
bool py_isalpha(const std::string & s) {
    const std::vector<uint32_t> cps = loudr_utf8_to_codepoints(s);
    if (cps.empty()) {
        return false;
    }
    for (uint32_t cp : cps) {
        const int cat = utf8proc_category(static_cast<utf8proc_int32_t>(cp));
        if (cat != UTF8PROC_CATEGORY_LU && cat != UTF8PROC_CATEGORY_LL &&
            cat != UTF8PROC_CATEGORY_LT && cat != UTF8PROC_CATEGORY_LM &&
            cat != UTF8PROC_CATEGORY_LO) {
            return false;
        }
    }
    return true;
}

// Python str.isupper(): at least one cased character and none lowercase.
bool py_isupper(const std::string & s) {
    const std::vector<uint32_t> cps = loudr_utf8_to_codepoints(s);
    bool seen_cased = false;
    for (uint32_t cp : cps) {
        const int cat = utf8proc_category(static_cast<utf8proc_int32_t>(cp));
        if (cat == UTF8PROC_CATEGORY_LU || cat == UTF8PROC_CATEGORY_LT) {
            seen_cased = true;
        } else if (cat == UTF8PROC_CATEGORY_LL) {
            seen_cased = true;
            return false;
        }
    }
    return seen_cased;
}

std::string py_lower(const std::string & s) {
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

bool is_word_cp(uint32_t cp) { return loudr_py_word_char(cp); }

// re.split(r"(\W+)", text): maximal non-word runs become tokens, the segments
// between them (possibly empty) become tokens too.
std::vector<std::string> split_wplus(const std::string & text) {
    const std::vector<uint32_t> cps = loudr_utf8_to_codepoints(text);
    std::vector<std::string> tokens;
    size_t i = 0;
    size_t seg_start = 0;
    while (i < cps.size()) {
        if (is_word_cp(cps[i])) {
            ++i;
            continue;
        }
        tokens.push_back(loudr_codepoints_to_utf8(
            std::vector<uint32_t>(cps.begin() + static_cast<ptrdiff_t>(seg_start),
                                  cps.begin() + static_cast<ptrdiff_t>(i))));
        const size_t run_start = i;
        while (i < cps.size() && !is_word_cp(cps[i])) {
            ++i;
        }
        tokens.push_back(loudr_codepoints_to_utf8(
            std::vector<uint32_t>(cps.begin() + static_cast<ptrdiff_t>(run_start),
                                  cps.begin() + static_cast<ptrdiff_t>(i))));
        seg_start = i;
    }
    tokens.push_back(loudr_codepoints_to_utf8(
        std::vector<uint32_t>(cps.begin() + static_cast<ptrdiff_t>(seg_start), cps.end())));
    return tokens;
}

// _ONLY_SPACE: the explicit whitespace class; fullmatch is None when the token
// carries a non-space character (a "mark").
bool only_space(const std::string & token) {
    const std::vector<uint32_t> cps = loudr_utf8_to_codepoints(token);
    for (uint32_t cp : cps) {
        const bool space = (cp >= 0x09 && cp <= 0x0D) || cp == 0x20 || cp == 0x85 ||
                           cp == 0xA0 || cp == 0x1680 || (cp >= 0x2000 && cp <= 0x200A) ||
                           cp == 0x2028 || cp == 0x2029 || cp == 0x202F || cp == 0x205F ||
                           cp == 0x3000;
        if (!space) {
            return false;
        }
    }
    return true;
}

std::vector<std::string> split_hyphen(const std::string & s) {
    std::vector<std::string> out;
    size_t start = 0;
    for (size_t i = 0; i <= s.size(); ++i) {
        if (i == s.size() || s[i] == '-') {
            out.push_back(s.substr(start, i - start));
            start = i + 1;
        }
    }
    return out;
}

}  // namespace

LoudrLetterTables loudr_parse_letter_tables(const std::string & numbers_json) {
    const Value doc = io::json::parse(numbers_json);
    const Value * languages = doc.find("languages");
    if (languages == nullptr || !languages->is_object()) {
        throw std::runtime_error("loudr numbers.json must carry a 'languages' object");
    }
    LoudrLetterTables tables;
    for (const auto & [language, raw_value] : languages->as_object()) {
        if (!raw_value.is_object()) {
            continue;
        }
        const Value * names = raw_value.find("letter_names");
        if (names == nullptr || !names->is_object() || names->as_object().empty()) {
            continue;
        }
        LoudrLetterTable table;
        for (const auto & [letter, name] : names->as_object()) {
            if (name.is_string()) {
                table.names.emplace(letter, name.as_string());
            }
        }
        if (const auto * words = raw_value.find("word_acronyms");
            words != nullptr && words->is_array()) {
            for (const auto & w : words->as_array()) {
                if (w.is_string()) {
                    table.word_acronyms.push_back(w.as_string());
                }
            }
        }
        if (const auto * spoken = raw_value.find("spoken_acronyms");
            spoken != nullptr && spoken->is_object()) {
            for (const auto & [acronym, said] : spoken->as_object()) {
                if (said.is_string()) {
                    table.spoken_acronyms.emplace(acronym, said.as_string());
                }
            }
        }
        tables.emplace(language, std::move(table));
    }
    return tables;
}

bool loudr_spells_acronyms(const LoudrLetterTables & tables, const std::string & language) {
    return tables.find(language) != tables.end();
}

std::optional<std::string> loudr_letter_name(const LoudrLetterTables & tables,
                                             const std::string & letter,
                                             const std::string & language) {
    const auto it = tables.find(language);
    if (it == tables.end()) {
        return std::nullopt;
    }
    const auto found = it->second.names.find(py_lower(letter));
    if (found == it->second.names.end()) {
        return std::nullopt;
    }
    return found->second;
}

std::optional<std::string> loudr_spell_acronym(const LoudrLetterTables & tables,
                                               const std::string & word,
                                               const std::string & language) {
    const auto it = tables.find(language);
    const size_t letters = loudr_utf8_to_codepoints(word).size();
    if (it == tables.end() || letters < static_cast<size_t>(kMinLetters) ||
        !py_isupper(word) || !py_isalpha(word)) {
        return std::nullopt;
    }
    const LoudrLetterTable & entry = it->second;
    const std::string lowered = py_lower(word);
    if (std::find(entry.word_acronyms.begin(), entry.word_acronyms.end(), lowered) !=
        entry.word_acronyms.end()) {
        // A word, not an initialism: read as itself, lowercased.
        return lowered;
    }
    const auto spoken = entry.spoken_acronyms.find(lowered);
    if (spoken != entry.spoken_acronyms.end()) {
        return spoken->second;
    }
    if (static_cast<int>(letters) > kMaxLetters) {
        return std::nullopt;
    }
    std::vector<std::string> names;
    const std::vector<uint32_t> cps = loudr_utf8_to_codepoints(lowered);
    for (uint32_t cp : cps) {
        const std::string ch = loudr_codepoints_to_utf8(std::vector<uint32_t>(1, cp));
        const auto found = entry.names.find(ch);
        if (found == entry.names.end()) {
            return std::nullopt;
        }
        names.push_back(found->second);
    }
    std::string out;
    for (const auto & name : names) {
        if (!out.empty()) {
            out += "-";
        }
        out += name;
    }
    return out;
}

int loudr_said_parts(const LoudrLetterTables & tables,
                     const std::vector<std::string> & parts,
                     const std::string & language) {
    const auto it = tables.find(language);
    if (it == tables.end()) {
        return 0;
    }
    const LoudrLetterTable & entry = it->second;
    // Python checks `parts[count] in names` where names is the set of the
    // table's *values* (the spoken names), not its keys (the letters).
    std::vector<std::string> name_values;
    name_values.reserve(entry.names.size());
    for (const auto & [letter, name] : entry.names) {
        name_values.push_back(name);
    }
    int count = 0;
    while (count < static_cast<int>(parts.size()) &&
           std::find(name_values.begin(), name_values.end(),
                      parts[static_cast<size_t>(count)]) != name_values.end()) {
        ++count;
    }
    int longest = count >= kMinLetters ? count : 0;
    for (const auto & [acronym, said] : entry.spoken_acronyms) {
        (void)acronym;
        const std::vector<std::string> pieces = split_hyphen(said);
        if (static_cast<int>(pieces.size()) > longest &&
            static_cast<size_t>(pieces.size()) <= parts.size() &&
            std::equal(pieces.begin(), pieces.end(), parts.begin())) {
            longest = static_cast<int>(pieces.size());
        }
    }
    return longest;
}

std::string loudr_spell_acronyms(const std::string & text,
                                 const LoudrLetterTables & tables,
                                 const std::string & language) {
    const auto it = tables.find(language);
    if (it == tables.end()) {
        return text;
    }
    const LoudrLetterTable & entry = it->second;
    // No capital letter at all: nothing to spell.
    bool any_upper = false;
    for (const char c : text) {
        if (c >= 'A' && c <= 'Z') {
            any_upper = true;
            break;
        }
    }
    if (!any_upper && !py_isupper(text) ) {
        // py_isupper covers non-ASCII capitals; the ASCII scan above is the
        // fast path for the common case.
        const std::vector<uint32_t> cps = loudr_utf8_to_codepoints(text);
        any_upper = false;
        for (uint32_t cp : cps) {
            if (utf8proc_category(static_cast<utf8proc_int32_t>(cp)) ==
                UTF8PROC_CATEGORY_LU) {
                any_upper = true;
                break;
            }
        }
        if (!any_upper) {
            return text;
        }
    }

    const std::vector<std::string> tokens = split_wplus(text);
    std::vector<std::string> words;
    for (const auto & token : tokens) {
        if (!token.empty() && py_isalpha(token) &&
            loudr_utf8_to_codepoints(token).size() > 1) {
            words.push_back(token);
        }
    }
    if (words.size() > 1) {
        bool all_upper = true;
        for (const auto & w : words) {
            if (!py_isupper(w)) {
                all_upper = false;
                break;
            }
        }
        if (all_upper) {
            bool all_spoken = true;
            for (const auto & w : words) {
                const std::string lowered = py_lower(w);
                if (entry.spoken_acronyms.find(lowered) == entry.spoken_acronyms.end()) {
                    all_spoken = false;
                    break;
                }
            }
            if (!all_spoken) {
                // The whole text is capitals: a shout or a headline.
                return text;
            }
        }
    }

    auto is_caps = [&tokens](size_t index) {
        const std::string & token = tokens[index];
        return !token.empty() && py_isalpha(token) && py_isupper(token) &&
               loudr_utf8_to_codepoints(token).size() > 1;
    };
    auto is_mark = [&tokens](size_t index) { return !only_space(tokens[index]); };

    std::vector<std::string> out = tokens;
    for (size_t i = 0; i < tokens.size(); ++i) {
        if (!is_caps(i)) {
            continue;
        }
        const std::string lowered = py_lower(tokens[i]);
        const bool known = entry.spoken_acronyms.find(lowered) != entry.spoken_acronyms.end();
        const bool before = i >= 2 && is_caps(i - 2) && !(known && is_mark(i - 1));
        const bool after = i + 2 < tokens.size() && is_caps(i + 2) &&
                           !(known && is_mark(i + 1));
        if (before || after) {
            continue;  // Part of a run: emphasis, not an initialism.
        }
        const auto said = loudr_spell_acronym(tables, tokens[i], language);
        if (said) {
            out[i] = *said;
        }
    }
    std::string joined;
    for (const auto & token : out) {
        joined += token;
    }
    return joined;
}

}  // namespace engine::community_models::loudr::components