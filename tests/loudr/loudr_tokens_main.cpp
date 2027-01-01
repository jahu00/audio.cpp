// Token-level parity probe for the loudR-1 text frontend: compares
// LoudrTextFrontend::encode against the reference ids dumped by the loudkit
// recipe (tokenizers BPE + [lang] tagging + [SPACE] marking + [START]/[STOP]
// framing). See tests/loudr/loudr_reference_ids.py for the reference side.
//
// Usage: loudr_tokens <reference_ids.json> <tokenizer.json>
#include "engine/community_models/loudr/text_tokenizer.h"
#include "engine/framework/io/json.h"

#include <cstdio>
#include <exception>
#include <string>
#include <vector>

int main(int argc, char ** argv) {
    if (argc != 3) {
        std::fprintf(stderr, "usage: loudr_tokens <reference_ids.json> <tokenizer.json>\n");
        return 2;
    }
    try {
        const auto reference = engine::io::json::parse_file(argv[1]);
        const auto frontend = engine::community_models::loudr::LoudrTextFrontend::load(argv[2]);

        int failed = 0;
        int matched = 0;
        for (const auto & case_value : reference.as_array()) {
            const std::string text = engine::io::json::require_string(case_value, "text");
            const std::string language = engine::io::json::require_string(case_value, "lang");
            const auto expected_ids = case_value.require("ids").as_array();
            const auto actual_ids = frontend->encode(text, language);

            std::printf("%s\t", text.c_str());
            bool ok = actual_ids.size() == expected_ids.size();
            if (ok) {
                for (size_t i = 0; i < expected_ids.size(); ++i) {
                    if (actual_ids[i] != expected_ids[i].as_i64()) {
                        ok = false;
                        break;
                    }
                }
            }
            if (ok) {
                ++matched;
                std::printf("MATCH (%zu ids)\n", actual_ids.size());
            } else {
                ++failed;
                std::printf("MISMATCH\n  expected:");
                for (const auto & id : expected_ids) {
                    std::printf(" %lld", static_cast<long long>(id.as_i64()));
                }
                std::printf("\n  actual:  ");
                for (const int32_t id : actual_ids) {
                    std::printf(" %d", id);
                }
                std::printf("\n");
            }
        }
        std::printf("%d matched, %d failed\n", matched, failed);
        return failed == 0 ? 0 : 1;
    } catch (const std::exception & error) {
        std::fprintf(stderr, "error: %s\n", error.what());
        return 1;
    }
}