#include "engine/community_models/loudr/text_tokenizer.h"

#include "engine/framework/io/json.h"
#include "engine/framework/text/codepoints.h"
#include "engine/framework/text/preparation.h"
#include "unicode.h"

#include <algorithm>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace engine::community_models::loudr {

namespace {

// loudkit's _WRAPPED_SPACE rule (frontend/text.py): a run that contains at least
// one non-space whitespace character (tab, newline, CR, NEL, line/paragraph
// separator) together with its surrounding spaces represents one word boundary
// and collapses to a single space. Runs of plain spaces are kept (they become
// [SPACE] tokens downstream); the lookbehind in the reference regex keeps long
// runs of literal spaces linear, which this single pass reproduces.
bool is_wrapped_space_codepoint(uint32_t cp) {
    return (cp >= 0x09 && cp <= 0x0D) || cp == 0x85 || cp == 0x2028 || cp == 0x2029;
}

std::string collapse_wrapped_spaces(const std::vector<uint32_t> & codepoints) {
    std::string out;
    out.reserve(codepoints.size());
    size_t i = 0;
    while (i < codepoints.size()) {
        const uint32_t cp = codepoints[i];
        if (cp == ' ') {
            // Look ahead: does this space run contain a wrapped-space character?
            size_t j = i;
            while (j < codepoints.size() && codepoints[j] == ' ') {
                ++j;
            }
            bool has_wrapped = false;
            size_t k = j;
            while (k < codepoints.size() && (codepoints[k] == ' ' || is_wrapped_space_codepoint(codepoints[k]))) {
                if (is_wrapped_space_codepoint(codepoints[k])) {
                    has_wrapped = true;
                }
                ++k;
            }
            if (has_wrapped) {
                // The whole run (spaces + wrapped chars) collapses to one space;
                // continue after it. Leading plain spaces before the run were
                // already kept when the run started at a non-space character;
                // here the reference's (?<! ) lookbehind would have prevented the
                // match from starting at these spaces only when a space precedes,
                // which cannot happen mid-scan.
                out += ' ';
                i = k;
                continue;
            }
            for (size_t s = i; s < j; ++s) {
                out += unicode_cpt_to_utf8(codepoints[s]);
            }
            i = j;
            continue;
        }
        out += unicode_cpt_to_utf8(cp);
        ++i;
    }
    return out;
}

// Lowercase per codepoint, then NFKD -- loudkit applies unicodedata.normalize(
// "NFKD", text.lower()). U+0130 lowercases to two codepoints in Python.
std::string lower_and_normalize_nfkd(const std::string & text) {
    std::vector<uint32_t> lowered;
    lowered.reserve(text.size());
    for (const uint32_t codepoint : unicode_cpts_from_utf8(text)) {
        if (codepoint == 0x130) {
            lowered.push_back(0x69);
            lowered.push_back(0x307);
            continue;
        }
        lowered.push_back(unicode_tolower(codepoint));
    }
    return engine::text::normalization::normalize_unicode(
        engine::text::encode_codepoints(lowered), engine::text::normalization::UnicodeForm::NFKD);
}

// Rank-based BPE over one whitespace-free segment, matching the tokenizers
// crate's Bpe::encode: split into codepoint symbols, repeatedly merge the
// adjacent pair with the lowest merge rank, then look symbols up in the vocab
// (unknown symbols become [UNK]).
std::vector<int32_t> bpe_encode_segment(
    const LoudrTextFrontend & tokenizer,
    const std::string & segment) {
    std::vector<std::string> symbols;
    for (const auto & symbol : text::split_codepoints(segment)) {
        symbols.push_back(symbol);
    }
    while (symbols.size() > 1) {
        int32_t best_rank = -1;
        size_t best_index = symbols.size() - 1;  // no merge available
        for (size_t i = 0; i + 1 < symbols.size(); ++i) {
            const auto it = tokenizer.merge_ranks.find({symbols[i], symbols[i + 1]});
            if (it == tokenizer.merge_ranks.end()) {
                continue;
            }
            if (best_rank < 0 || it->second < best_rank) {
                best_rank = it->second;
                best_index = i;
            }
        }
        if (best_rank < 0) {
            break;
        }
        std::vector<std::string> merged;
        merged.reserve(symbols.size() - 1);
        for (size_t i = 0; i < symbols.size();) {
            if (i == best_index) {
                merged.push_back(symbols[i] + symbols[i + 1]);
                i += 2;
            } else {
                merged.push_back(symbols[i]);
                ++i;
            }
        }
        symbols = std::move(merged);
    }
    std::vector<int32_t> ids;
    ids.reserve(symbols.size());
    for (const auto & symbol : symbols) {
        const auto it = tokenizer.vocab.find(symbol);
        ids.push_back(it != tokenizer.vocab.end() ? it->second : tokenizer.unk_id);
    }
    return ids;
}

// Encode `marked` (already normalized and space-marked): added tokens match
// atomically anywhere; the text between them is whitespace-split (the shipped
// pre_tokenizer is Whitespace) and BPE-encoded per word.
std::vector<int32_t> encode_marked_text(
    const LoudrTextFrontend & tokenizer,
    const std::string & marked) {
    std::vector<int32_t> ids;
    std::string segment;
    size_t pos = 0;
    size_t added_end = 0;
    for (const auto & character : text::split_codepoints(marked)) {
        if (pos < added_end) {
            pos += character.size();
            continue;
        }
        bool matched = false;
        for (const auto & [token, id] : tokenizer.added_tokens) {
            if (pos + token.size() > marked.size() ||
                marked.compare(pos, token.size(), token) != 0) {
                continue;
            }
            if (!segment.empty()) {
                const auto segment_ids = bpe_encode_segment(tokenizer, segment);
                ids.insert(ids.end(), segment_ids.begin(), segment_ids.end());
                segment.clear();
            }
            ids.push_back(id);
            added_end = pos + token.size();
            matched = true;
            break;
        }
        if (!matched) {
            segment += character;
        }
        pos += character.size();
    }
    if (!segment.empty()) {
        const auto segment_ids = bpe_encode_segment(tokenizer, segment);
        ids.insert(ids.end(), segment_ids.begin(), segment_ids.end());
    }
    return ids;
}

}  // namespace

std::shared_ptr<const LoudrTextFrontend> LoudrTextFrontend::load(
    const std::filesystem::path & tokenizer_json_path) {
    auto frontend = std::make_shared<LoudrTextFrontend>();
    const auto root = engine::io::json::parse_file(tokenizer_json_path);
    const auto & model = root.require("model");
    if (model.require("type").as_string() != "BPE") {
        throw std::runtime_error("loudR tokenizer.json: expected a BPE model");
    }

    const auto & vocab_map = model.require("vocab").as_object();
    frontend->vocab.reserve(vocab_map.size());
    for (const auto & [piece, id_value] : vocab_map) {
        frontend->vocab.emplace(piece, static_cast<int32_t>(id_value.as_i64()));
    }

    const auto & merges = model.require("merges").as_array();
    for (size_t rank = 0; rank < merges.size(); ++rank) {
        const auto & merge = merges[rank].as_string();
        const auto sep = merge.find(' ');
        if (sep == std::string::npos) {
            throw std::runtime_error("loudR tokenizer.json: invalid merge pair '" + merge + "'");
        }
        frontend->merge_ranks.emplace(
            std::make_pair(merge.substr(0, sep), merge.substr(sep + 1)),
            static_cast<int32_t>(rank));
    }

    // Added tokens: atomic, matched before BPE. Sorted longest-first so a longer
    // token never loses its prefix to a shorter one.
    if (const auto * added = root.find("added_tokens"); added != nullptr) {
        for (const auto & item : added->as_array()) {
            frontend->added_tokens.emplace_back(
                engine::io::json::require_string(item, "content"),
                static_cast<int32_t>(engine::io::json::require_i64(item, "id")));
        }
        std::sort(frontend->added_tokens.begin(), frontend->added_tokens.end(),
            [](const auto & a, const auto & b) { return a.first.size() > b.first.size(); });
    }

    const auto unk = frontend->vocab.find("[UNK]");
    frontend->unk_id = unk != frontend->vocab.end() ? unk->second : 1;
    const auto start = frontend->vocab.find("[START]");
    frontend->start_id = start != frontend->vocab.end() ? start->second : 255;
    const auto stop = frontend->vocab.find("[STOP]");
    frontend->stop_id = stop != frontend->vocab.end() ? stop->second : 0;
    return frontend;
}

std::vector<int32_t> LoudrTextFrontend::encode(
    const std::string & text,
    const std::string & language) const {
    // loudkit's language tag check: the tag must exist in the vocabulary.
    const std::string tag = "[" + language + "]";
    if (vocab.find(tag) == vocab.end()) {
        throw std::runtime_error("loudR text frontend: unsupported language '" + language + "'");
    }

    std::vector<uint32_t> codepoints;
    for (const uint32_t codepoint : unicode_cpts_from_utf8(lower_and_normalize_nfkd(text))) {
        codepoints.push_back(codepoint);
    }
    // Square brackets never reach the tokenizer from user text (loudkit replaces
    // them with spaces so user text cannot synthesize tags or markers).
    std::string without_brackets;
    without_brackets.reserve(codepoints.size());
    for (const uint32_t codepoint : codepoints) {
        if (codepoint == '[' || codepoint == ']') {
            without_brackets += ' ';
        } else {
            without_brackets += unicode_cpt_to_utf8(codepoint);
        }
    }

    // Wrapped-space pass over the normalized text, then every remaining space
    // becomes the [SPACE] added token (loudkit replaces spaces before encoding).
    std::vector<uint32_t> normalized_codepoints;
    for (const uint32_t codepoint : unicode_cpts_from_utf8(without_brackets)) {
        normalized_codepoints.push_back(codepoint);
    }
    const std::string collapsed = collapse_wrapped_spaces(normalized_codepoints);

    std::string space_marked;
    space_marked.reserve(collapsed.size() + 16);
    for (const char ch : collapsed) {
        if (ch == ' ') {
            space_marked += "[SPACE]";
        } else {
            space_marked.push_back(ch);
        }
    }

    std::vector<int32_t> ids;
    ids.push_back(start_id);
    ids.push_back(vocab.at(tag));
    const auto body_ids = encode_marked_text(*this, space_marked);
    ids.insert(ids.end(), body_ids.begin(), body_ids.end());
    ids.push_back(stop_id);
    return ids;
}

}  // namespace engine::community_models::loudr