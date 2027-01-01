#pragma once

#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace engine::community_models::loudr {

struct MergePairHash {
    size_t operator()(const std::pair<std::string, std::string> & value) const noexcept {
        return std::hash<std::string>()(value.first) ^ (std::hash<std::string>()(value.second) << 1U);
    }
};

// loudR-1's text frontend: the loudkit grapheme BPE recipe
// (frontend/text.py GraphemeTextFrontend) plus the T3 text framing
// ([START] + [lang] + normalized text + [STOP]).
//
// The shipped tokenizer.json is a standard Hugging Face tokenizers BPE:
// - `model.vocab` / `model.merges`: rank-based BPE over codepoint symbols;
// - `added_tokens`: atomic tokens matched before BPE ([STOP], [SPACE], the
//   language tags, ...) -- they are NOT producible by merges;
// - `pre_tokenizer`: Whitespace, so BPE segments never span a space. loudkit
//   replaces every space with the [SPACE] added token before encoding, which
//   is what this frontend does too.
class LoudrTextFrontend {
public:
    static std::shared_ptr<const LoudrTextFrontend> load(const std::filesystem::path & tokenizer_json_path);

    // Returns the T3 text-token ids for one chunk: [START] + [lang] + encoded
    // text + [STOP]. `language` must be a two-letter code the tokenizer carries
    // a tag for (en, es, de, pt, fr, it, pl, nl, sv, da).
    std::vector<int32_t> encode(const std::string & text, const std::string & language) const;

    std::unordered_map<std::string, int32_t> vocab;
    std::unordered_map<std::pair<std::string, std::string>, int32_t, MergePairHash> merge_ranks;
    // Added tokens sorted longest-first so "[en]" never loses to "[".
    std::vector<std::pair<std::string, int32_t>> added_tokens;
    int32_t unk_id = 1;
    int32_t start_id = 255;
    int32_t stop_id = 0;
};

}  // namespace engine::community_models::loudr