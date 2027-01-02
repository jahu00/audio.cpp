// Quick parity harness for the loudr chunker port: prints one chunk per line
// (UTF-8). Compare against loudkit's split_text on the same inputs:
//   python -c "from loudkit.frontend.chunking import split_text; from loudkit.config import ChunkConfig; ..."
#include "components/loudr_chunking.h"

#include <iostream>
#include <string>

using namespace engine::community_models::loudr::components;

int main(int argc, char ** argv) {
    std::string text;
    {
        std::string line;
        bool first = true;
        while (std::getline(std::cin, line)) {
            if (!first) {
                text += "\n";
            }
            text += line;
            first = false;
        }
    }
    LoudrChunkConfig config;  // manifest defaults: enabled, 255/6, prose seps
    const auto cps = loudr_utf8_to_codepoints(text);
    const auto chunks = loudr_split_text(cps, config, "en");
    std::cerr << "estimate_tokens: " << loudr_estimate_tokens(cps) << "  chunks: " << chunks.size()
              << "\n";
    for (const auto & chunk : chunks) {
        std::cout << loudr_codepoints_to_utf8(chunk) << "\n";
    }
    return 0;
}