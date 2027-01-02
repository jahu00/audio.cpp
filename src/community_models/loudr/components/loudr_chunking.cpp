// Port of loudkit's frontend/chunking.py -- see docs/design/text-funnel.md in
// the loudkit repo. Everything operates on codepoints (std::vector<uint32_t>)
// so indexing, isspace and the punctuation classes agree with Python's
// codepoint-indexed strings.
#include "loudr_chunking.h"

#include <algorithm>
#include <cmath>

namespace engine::community_models::loudr::components {

namespace {

constexpr double kCharsPerToken = 0.5;

// WORD_BOUNDARIES: characters split_in_half and _word_cut may cut on.
bool is_word_boundary(uint32_t c) {
    return c == 0x20 || c == 0x09 || c == 0x0A || c == 0x0D || c == 0x00A0 || c == 0x2007 ||
           c == 0x202F;
}

// Python str.isspace() over codepoints (the set str.isspace accepts).
bool is_py_space(uint32_t c) {
    return (c >= 0x09 && c <= 0x0D) || c == 0x1C || c == 0x1D || c == 0x1E || c == 0x1F ||
           c == 0x20 || c == 0x85 || c == 0xA0 || c == 0x1680 || (c >= 0x2000 && c <= 0x200A) ||
           c == 0x2028 || c == 0x2029 || c == 0x202F || c == 0x205F || c == 0x3000;
}

bool is_ascii_word(uint32_t c) {
    return (c >= '0' && c <= '9') || (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z');
}

bool is_lower(uint32_t c) { return c >= 'a' && c <= 'z'; }
bool is_upper(uint32_t c) { return c >= 'A' && c <= 'Z'; }

// The prose punctuation class: [.!?;:,–—] followed by closing quotes/brackets.
bool is_punct_head(uint32_t c) {
    return c == '.' || c == '!' || c == '?' || c == ';' || c == ':' || c == ',' || c == 0x2013 ||
           c == 0x2014;
}
bool is_punct_tail(uint32_t c) {
    return c == '"' || c == '\'' || c == 0x201D || c == 0x2019 || c == 0x00BB || c == 0x203A ||
           c == 0x201C || c == 0x2018 || c == 0x00AB || c == 0x2039 || c == ')' || c == ']' ||
           c == '}';
}

// One punctuation mark: head + trailing closers. Returns the end offset (one
// past the last character of the mark), or -1 when text[at] is not a mark.
int64_t punct_mark_end(const std::vector<uint32_t> & text, int64_t at, int64_t limit) {
    if (at >= limit || at < 0 || !is_punct_head(text[static_cast<size_t>(at)])) {
        return -1;
    }
    int64_t end = at + 1;
    while (end < limit && is_punct_tail(text[static_cast<size_t>(end)])) {
        ++end;
    }
    return end;
}

// Words whose following period does not end a sentence: text[start:dot] ends
// with one of the listed abbreviations, delimited on its left.
bool listed_abbreviation(
    const std::vector<uint32_t> & text,
    int64_t start,
    int64_t dot,
    const LoudrChunkConfig & config) {
    for (const auto & abbreviation : config.abbreviations) {
        const auto abbrev = loudr_utf8_to_codepoints(abbreviation);
        const int64_t len = static_cast<int64_t>(abbrev.size());
        if (dot - start < len) {
            continue;
        }
        bool ends_with = true;
        for (int64_t i = 0; i < len; ++i) {
            if (text[static_cast<size_t>(dot - len + i)] != abbrev[static_cast<size_t>(i)]) {
                ends_with = false;
                break;
            }
        }
        if (!ends_with) {
            continue;
        }
        const int64_t before = dot - len;
        if (before == start || !is_ascii_word(text[static_cast<size_t>(before - 1)])) {
            return true;
        }
    }
    return false;
}

// _holds: whether the candidate at `at` is a period inside a sentence.
bool holds(
    const std::vector<uint32_t> & look,
    int64_t at,
    const std::string & sep,
    const LoudrChunkConfig & config) {
    if (config.mid_sentence_period != "hold" || sep.empty() || sep[0] != '.') {
        return false;
    }
    const auto sep_cp = loudr_utf8_to_codepoints(sep);
    const int64_t after = at + static_cast<int64_t>(sep_cp.size());
    if (after < static_cast<int64_t>(look.size()) && is_lower(look[static_cast<size_t>(after)])) {
        return true;
    }
    return listed_abbreviation(look, 0, at, config);
}

int64_t next_word(const std::vector<uint32_t> & text, int64_t end) {
    while (end < static_cast<int64_t>(text.size()) &&
           is_py_space(text[static_cast<size_t>(end)])) {
        ++end;
    }
    return end;
}

// _held_period: a "." at `dot` (within text[start:]) that does not end a
// sentence -- an abbreviation, an initial, or a mid-sentence period.
bool held_period(
    const std::vector<uint32_t> & text,
    int64_t start,
    int64_t dot,
    int64_t following,
    const LoudrChunkConfig & config) {
    if (config.mid_sentence_period != "hold" || following == static_cast<int64_t>(text.size())) {
        return false;
    }
    if (is_lower(text[static_cast<size_t>(following)])) {
        return true;
    }
    if (dot > start && (dot == start + 1 || !is_ascii_word(text[static_cast<size_t>(dot - 2)])) &&
        is_upper(text[static_cast<size_t>(dot - 1)]) && text[static_cast<size_t>(dot - 1)] != 'I' &&
        is_upper(text[static_cast<size_t>(following)])) {
        return true;
    }
    return listed_abbreviation(text, start, dot, config);
}

// text[end:].split() word count (Python split(): runs of whitespace).
int64_t word_count_after(const std::vector<uint32_t> & text, int64_t end) {
    int64_t count = 0;
    bool in_word = false;
    for (int64_t i = end; i < static_cast<int64_t>(text.size()); ++i) {
        const uint32_t c = text[static_cast<size_t>(i)];
        if (is_py_space(c)) {
            in_word = false;
        } else if (!in_word) {
            in_word = true;
            ++count;
        }
    }
    return count;
}

int64_t word_cut(
    const std::vector<uint32_t> & text,
    int64_t start,
    int64_t budget,
    const LoudrChunkConfig & config,
    const std::string & language);

// _english_clause_cut: "through the valley while | the children followed"
// loses the clause before its subject. Move only this last word, keeping both
// windows viable.
int64_t english_clause_cut(
    const std::vector<uint32_t> & text,
    int64_t start,
    int64_t cut,
    int64_t budget) {
    // _CLAUSE_END = (?:although|because|unless|whereas|while)\Z searched in
    // text[max(start, cut-8):cut]. All matches end at `cut`; the leftmost
    // start wins, i.e. the longest word that is a suffix ending at cut (all
    // five have distinct lengths), subject to the search window and a word
    // boundary in front.
    static const std::vector<const char *> kClauseWords = {
        "although", "because", "unless", "whereas", "while"};
    const int64_t window_begin = std::max(start, cut - 8);
    int64_t match_start = -1;
    int64_t match_len = 0;
    for (const char * word : kClauseWords) {
        const auto w = loudr_utf8_to_codepoints(word);
        const int64_t len = static_cast<int64_t>(w.size());
        const int64_t candidate = cut - len;
        if (candidate < window_begin || candidate <= start) {
            continue;
        }
        bool ok = true;
        for (int64_t i = 0; i < len; ++i) {
            if (text[static_cast<size_t>(candidate + i)] != w[static_cast<size_t>(i)]) {
                ok = false;
                break;
            }
        }
        if (ok && (match_start < 0 || candidate < match_start)) {
            match_start = candidate;
            match_len = len;
        }
    }
    if (match_start >= 0 && !is_word_boundary(text[static_cast<size_t>(match_start - 1)])) {
        return cut;
    }
    if (match_start < 0) {
        return cut;
    }
    // _WHILE_SUBJECT = (?:the|they|we|she|he|it|you)(?=[ \t\n\r\u00a0\u2007\u202f]|$)
    // matched at the first word after the cut. Alternation order matters: try
    // each in order, first one whose lookahead holds wins.
    const int64_t subject = next_word(text, cut);
    static const std::vector<const char *> kSubjects = {"the", "they", "we", "she", "he", "it", "you"};
    bool subject_ok = false;
    int64_t matched_len = 0;
    for (const char * subject_word : kSubjects) {
        const auto w = loudr_utf8_to_codepoints(subject_word);
        const int64_t len = static_cast<int64_t>(w.size());
        if (subject + len > static_cast<int64_t>(text.size())) {
            continue;
        }
        bool ok = true;
        for (int64_t i = 0; i < len; ++i) {
            if (text[static_cast<size_t>(subject + i)] != w[static_cast<size_t>(i)]) {
                ok = false;
                break;
            }
        }
        if (!ok) {
            continue;
        }
        const int64_t after = subject + len;
        if (after == static_cast<int64_t>(text.size()) ||
            text[static_cast<size_t>(after)] == 0x20 || text[static_cast<size_t>(after)] == 0x09 ||
            text[static_cast<size_t>(after)] == 0x0A || text[static_cast<size_t>(after)] == 0x0D ||
            text[static_cast<size_t>(after)] == 0x00A0 || text[static_cast<size_t>(after)] == 0x2007 ||
            text[static_cast<size_t>(after)] == 0x202F) {
            subject_ok = true;
            matched_len = len;
            break;
        }
    }
    (void)matched_len;
    const bool while_word = match_len == 5;  // "while"
    if (while_word && !subject_ok) {
        return cut;
    }
    const int64_t before = match_start;
    if ((before - start - 1) * 4 >= budget &&
        (static_cast<int64_t>(text.size()) - subject > budget ||
         static_cast<int64_t>(text.size()) - before <= budget)) {
        return before;
    }
    return cut;
}

int64_t word_cut(
    const std::vector<uint32_t> & text,
    int64_t start,
    int64_t budget,
    const LoudrChunkConfig & config,
    const std::string & language) {
    // A right-edge cut on a nearly full final window can leave just one word
    // to be rendered as an entire utterance. Balance this pair inside the budget.
    const int64_t remaining = static_cast<int64_t>(text.size()) - start;
    const bool balance = budget >= 64 && (remaining - budget) * 4 < budget;
    const int64_t limit = start + budget;
    int64_t best = 0;
    int64_t latest = 0;
    for (int64_t i = start + 1; i <= limit; ++i) {
        if (i >= static_cast<int64_t>(text.size())) {
            break;
        }
        if (!is_word_boundary(text[static_cast<size_t>(i)]) ||
            is_word_boundary(text[static_cast<size_t>(i - 1)])) {
            continue;
        }
        latest = i;
        if (text[static_cast<size_t>(i - 1)] == '.' &&
            held_period(text, start, i - 1, next_word(text, i), config)) {
            continue;
        }
        const int64_t distance = std::abs(2 * (i - start) - remaining);
        if (!balance || best == 0 || distance < std::abs(2 * (best - start) - remaining)) {
            best = i;
        }
    }
    int64_t cut = best != 0 ? best : (latest != 0 ? latest : limit);
    if (language == "en" && budget >= 64 && best != 0) {
        return english_clause_cut(text, start, cut, budget);
    }
    return cut;
}

// _prose_cut: the next absolute cut. The token window is the final authority
// on fit. Returns the cut offset (absolute).
int64_t prose_cut(
    const std::vector<uint32_t> & text,
    int64_t start,
    int64_t budget,
    int64_t overrun,
    const LoudrChunkConfig & config,
    const std::string & language) {
    const int64_t limit = start + budget;
    const int64_t text_len = static_cast<int64_t>(text.size());
    int64_t sentence = 0;
    int64_t extension = 0;
    int64_t clause = 0;
    int64_t comma = 0;
    int64_t pauses = 0;
    const int64_t scan_end = std::min(text_len, limit + overrun);
    for (int64_t at = start; at < scan_end;) {
        const int64_t mark_end = punct_mark_end(text, at, scan_end);
        if (mark_end < 0) {
            ++at;
            continue;
        }
        const int64_t mark_start = at;
        at = mark_end;
        const int64_t end = mark_end;
        if (end < text_len && !is_py_space(text[static_cast<size_t>(end)])) {
            continue;
        }
        const uint32_t character = text[static_cast<size_t>(mark_start)];
        if (character == '.' || character == '!' || character == '?') {
            if (character == '.' &&
                held_period(text, start, mark_start, next_word(text, end), config)) {
                continue;
            }
            if (end <= limit) {
                sentence = end;
            } else if (extension == 0) {
                extension = end;
            }
        } else if (end <= limit && (budget < 64 || (end - start) * 4 >= budget)) {
            if (budget >= 64 && text_len - end <= 24 && word_count_after(text, end) == 1) {
                continue;
            }
            if (character == ',') {
                comma = end;
                ++pauses;
            } else if (character == ';' || character == ':' ||
                       (mark_start > start && is_py_space(text[static_cast<size_t>(mark_start - 1)]) &&
                        mark_start + 1 < text_len &&
                        is_py_space(text[static_cast<size_t>(mark_start + 1)]))) {
                clause = end;
                ++pauses;
            }
        }
    }
    if (sentence != 0) {
        return sentence;
    }
    if (extension != 0 && pauses < 2) {
        return extension;
    }
    if (clause != 0) {
        return clause;
    }
    if (comma != 0) {
        return comma;
    }
    return word_cut(text, start, budget, config, language);
}

int64_t literal_cut(
    const std::vector<uint32_t> & text,
    int64_t start,
    int64_t budget,
    const LoudrChunkConfig & config) {
    // Honor custom separator order and take the latest literal match at each
    // priority.
    const int64_t text_len = static_cast<int64_t>(text.size());
    const int64_t head_end = std::min(text_len, start + budget + 1);
    const int64_t look_end = std::min(text_len, start + budget + 2);
    for (const auto & sep : config.split_on) {
        const auto sep_cp = loudr_utf8_to_codepoints(sep);
        const int64_t sep_len = static_cast<int64_t>(sep_cp.size());
        int64_t found = -1;
        for (int64_t at = head_end - sep_len; at > 0; --at) {
            bool ok = true;
            for (int64_t i = 0; i < sep_len; ++i) {
                if (text[static_cast<size_t>(at + i)] != sep_cp[static_cast<size_t>(i)]) {
                    ok = false;
                    break;
                }
            }
            if (!ok) {
                continue;
            }
            // _holds rejection: keep searching earlier.
            std::vector<uint32_t> look(text.begin() + start, text.begin() + look_end);
            if (holds(look, at - start, sep, config)) {
                continue;
            }
            found = at;
            break;
        }
        if (found > 0) {
            return start + found + sep_len;
        }
    }
    int64_t gap = -1;
    for (int64_t i = head_end - 1; i > 0; --i) {
        if (is_word_boundary(text[static_cast<size_t>(i)])) {
            gap = i;
            break;
        }
    }
    return start + (gap > 0 ? gap : std::max<int64_t>(1, budget));
}

}  // namespace

bool loudr_is_prose_separators(const std::vector<std::string> & split_on) {
    static const std::vector<std::string> kProse = {". ", "! ", "? ", "; ", ", "};
    return split_on == kProse;
}

int64_t loudr_estimate_tokens(const std::vector<uint32_t> & text) {
    return static_cast<int64_t>(static_cast<double>(text.size()) / kCharsPerToken) + 1;
}

std::vector<std::vector<uint32_t>> loudr_split_text(
    const std::vector<uint32_t> & text_in,
    const LoudrChunkConfig & config,
    const std::string & language) {
    // text.strip()
    int64_t at = 0;
    int64_t end = static_cast<int64_t>(text_in.size());
    while (at < end && is_py_space(text_in[static_cast<size_t>(at)])) {
        ++at;
    }
    while (end > at && is_py_space(text_in[static_cast<size_t>(end - 1)])) {
        --end;
    }
    std::vector<uint32_t> text(text_in.begin() + at, text_in.begin() + end);
    std::vector<std::vector<uint32_t>> chunks;
    if (text.empty()) {
        return chunks;
    }
    const bool enabled = config.enabled;
    const bool has_first = config.has_first_chunk_max_tokens;
    const int64_t first_budget_tokens = has_first ? config.first_chunk_max_tokens : -1;
    if (!enabled || (first_budget_tokens < 0 && loudr_estimate_tokens(text) <= config.max_tokens)) {
        chunks.push_back(text);
        return chunks;
    }
    const int64_t budget = static_cast<int64_t>(config.max_tokens * kCharsPerToken);
    const int64_t first_budget =
        has_first ? static_cast<int64_t>(first_budget_tokens * kCharsPerToken) : budget;
    const bool prose = loudr_is_prose_separators(config.split_on);
    std::string lang = language;
    std::transform(lang.begin(), lang.end(), lang.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });

    at = 0;
    end = static_cast<int64_t>(text.size());
    while (at < end) {
        const bool first_chunk = chunks.empty();
        const int64_t this_budget = first_chunk ? first_budget : budget;
        if (end - at <= this_budget) {
            // text[at:].strip()
            int64_t s = at;
            int64_t e = end;
            while (s < e && is_py_space(text[static_cast<size_t>(s)])) {
                ++s;
            }
            while (e > s && is_py_space(text[static_cast<size_t>(e - 1)])) {
                --e;
            }
            if (s < e) {
                chunks.emplace_back(text.begin() + s, text.begin() + e);
            }
            break;
        }
        int64_t cut;
        if (prose) {
            const int64_t overrun =
                (config.max_tokens == 255 &&
                 (first_budget_tokens < 0 || first_budget_tokens == config.max_tokens || !first_chunk) &&
                 config.cap_resplit == "word")
                    ? 24
                    : 0;
            cut = prose_cut(text, at, this_budget, overrun, config, lang);
        } else {
            cut = literal_cut(text, at, this_budget, config);
        }
        // text[at:cut].strip()
        int64_t s = at;
        int64_t e = cut;
        while (s < e && is_py_space(text[static_cast<size_t>(s)])) {
            ++s;
        }
        while (e > s && is_py_space(text[static_cast<size_t>(e - 1)])) {
            --e;
        }
        if (s < e) {
            chunks.emplace_back(text.begin() + s, text.begin() + e);
        }
        at = next_word(text, cut);
    }
    return chunks;
}

bool loudr_split_in_half(
    const std::vector<uint32_t> & text,
    std::vector<uint32_t> & first,
    std::vector<uint32_t> & second) {
    const int64_t len = static_cast<int64_t>(text.size());
    const double middle = static_cast<double>(len) / 2.0;
    bool have_best = false;
    double best_distance = 0.0;
    int64_t best_at = 0;
    for (int64_t index = 0; index < len; ++index) {
        if (!is_word_boundary(text[static_cast<size_t>(index)]) || index <= 0 || index >= len - 1) {
            continue;
        }
        const double distance = std::abs(static_cast<double>(index) - middle);
        if (!have_best || distance < best_distance) {
            have_best = true;
            best_distance = distance;
            best_at = index + 1;
        }
    }
    if (!have_best) {
        return false;
    }
    auto strip_range = [](const std::vector<uint32_t> & t, int64_t s, int64_t e) {
        while (s < e && is_py_space(t[static_cast<size_t>(s)])) {
            ++s;
        }
        while (e > s && is_py_space(t[static_cast<size_t>(e - 1)])) {
            --e;
        }
        return std::vector<uint32_t>(t.begin() + s, t.begin() + e);
    };
    first = strip_range(text, 0, best_at);
    second = strip_range(text, best_at, len);
    if (first.empty() || second.empty()) {
        return false;
    }
    return true;
}

std::vector<int32_t> loudr_carry_pair_aligned(
    const std::vector<int32_t> & tokens,
    int64_t wanted,
    bool fusion) {
    if (wanted == 0) {
        return {};
    }
    int64_t end = static_cast<int64_t>(tokens.size());
    int64_t start = end - wanted;
    if (fusion) {
        end -= end % 2;
        start = end - wanted;
        if (start % 2 != 0) {
            --start;
        }
    }
    if (start < 0) {
        start = 0;
    }
    return std::vector<int32_t>(tokens.begin() + start, tokens.begin() + end);
}

std::vector<uint32_t> loudr_utf8_to_codepoints(const std::string & text) {
    std::vector<uint32_t> out;
    out.reserve(text.size());
    size_t i = 0;
    while (i < text.size()) {
        const unsigned char c = static_cast<unsigned char>(text[i]);
        uint32_t cp;
        size_t extra;
        if (c < 0x80) {
            cp = c;
            extra = 0;
        } else if ((c & 0xE0) == 0xC0) {
            cp = c & 0x1F;
            extra = 1;
        } else if ((c & 0xF0) == 0xE0) {
            cp = c & 0x0F;
            extra = 2;
        } else if ((c & 0xF8) == 0xF0) {
            cp = c & 0x07;
            extra = 3;
        } else {
            // Invalid lead byte: pass it through as itself.
            out.push_back(c);
            ++i;
            continue;
        }
        if (i + extra >= text.size()) {
            out.push_back(c);
            ++i;
            continue;
        }
        bool ok = true;
        for (size_t j = 1; j <= extra; ++j) {
            const unsigned char cc = static_cast<unsigned char>(text[i + j]);
            if ((cc & 0xC0) != 0x80) {
                ok = false;
                break;
            }
            cp = (cp << 6) | (cc & 0x3F);
        }
        if (!ok) {
            out.push_back(c);
            ++i;
            continue;
        }
        out.push_back(cp);
        i += extra + 1;
    }
    return out;
}

std::string loudr_codepoints_to_utf8(const std::vector<uint32_t> & text) {
    std::string out;
    out.reserve(text.size());
    for (uint32_t cp : text) {
        if (cp < 0x80) {
            out.push_back(static_cast<char>(cp));
        } else if (cp < 0x800) {
            out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        } else if (cp < 0x10000) {
            out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        } else {
            out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        }
    }
    return out;
}

}  // namespace engine::community_models::loudr::components