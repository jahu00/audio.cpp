// loudR-1 T3 parity probe: runs audio.cpp's T3 prefill and decode steps on the
// fixed inputs dumped by tests/loudr/loudr_t3_reference.py and writes the
// resulting logits for comparison. Test-only harness; see the probe methods on
// T3InferenceComponent.
//
// Usage: loudr_t3_logits <reference.json> <model.gguf> <output.json>
#include "engine/community_models/loudr/assets.h"
#include "engine/community_models/loudr/t3_component.h"
#include "engine/community_models/loudr/voices.h"
#include "engine/framework/core/execution_context.h"
#include "engine/framework/io/json.h"

#include <cstdio>
#include <exception>
#include <string>
#include <vector>

namespace loudr = engine::community_models::loudr;

int main(int argc, char ** argv) {
    if (argc != 4) {
        std::fprintf(stderr, "usage: loudr_t3_logits <reference.json> <model.gguf> <output.json>\n");
        return 2;
    }
    try {
        const auto reference = engine::io::json::parse_file(argv[1]);
        const auto assets = loudr::load_loudr_assets(argv[2]);
        engine::core::ExecutionContext execution({engine::core::BackendType::Cpu, 0, 8});
        const auto weights = loudr::load_t3_inference_weights(
            *assets->t3_weights, execution, engine::assets::TensorStorageType::F32);
        loudr::T3InferenceComponent component(weights, execution);

        std::string output = "{\n  \"cases\": [\n";
        bool first_case = true;
        for (const auto & case_value : reference.require("cases").as_array()) {
            const std::string name = engine::io::json::require_string(case_value, "name");

            // Isolation probe: first N rows of the case's real prefill embeds.
            if (const auto * mode = case_value.find("mode");
                mode != nullptr && mode->as_string() == "embed_prefix") {
                const int64_t take = case_value.require("prefix_rows").as_i64();
                loudr::T3GenerateRequest request;
                for (const auto & id : case_value.require("speaker_embedding").as_array()) {
                    request.speaker_embedding.push_back(id.as_f32());
                }
                for (const auto & id : case_value.require("cond_prompt_tokens").as_array()) {
                    request.cond_prompt_speech_tokens.push_back(static_cast<int32_t>(id.as_i64()));
                }
                request.emotion_adv = {0.5f};
                for (const auto & id : case_value.require("text_tokens").as_array()) {
                    request.text_tokens.push_back(static_cast<int32_t>(id.as_i64()));
                }
                const auto prefill = component.probe_prefill(request, take);
                if (!first_case) {
                    output += ",\n";
                }
                first_case = false;
                output += "    {\n      \"name\": \"" + name + "_embed" + std::to_string(take) + "\",\n";
                output += "      \"prefill_logits\": [";
                for (size_t i = 0; i < prefill.logits.size(); ++i) {
                    if (i > 0) {
                        output += ", ";
                    }
                    output += std::to_string(prefill.logits[i]);
                }
                output += "],\n      \"layer_keys\": [\n";
                for (size_t layer = 0; layer < prefill.layer_keys.size(); ++layer) {
                    if (layer > 0) {
                        output += ",\n";
                    }
                    output += "        [";
                    const auto & keys = prefill.layer_keys[layer];
                    for (size_t i = 0; i < keys.size(); ++i) {
                        if (i > 0) {
                            output += ", ";
                        }
                        output += std::to_string(keys[i]);
                    }
                    output += "]";
                }
                output += "\n      ],\n      \"layer_hiddens\": [\n";
                for (size_t layer = 0; layer < prefill.layer_hiddens.size(); ++layer) {
                    if (layer > 0) {
                        output += ",\n";
                    }
                    output += "        [";
                    const auto & hidden = prefill.layer_hiddens[layer];
                    for (size_t i = 0; i < hidden.size(); ++i) {
                        if (i > 0) {
                            output += ", ";
                        }
                        output += std::to_string(hidden[i]);
                    }
                    output += "]";
                }
                output += "\n      ],\n      \"step_logits\": []\n    }";
                std::printf("%s: embed_prefix(%lld) probe done\n", name.c_str(), static_cast<long long>(take));
                continue;
            }

            // Isolation probe: a single bos token, no conditioning/text.
            if (const auto * mode = case_value.find("mode");
                mode != nullptr && mode->as_string() == "bos_single") {
                const auto speech_emb = assets->t3_weights->require_f32(
                    "speech_emb.weight",
                    assets->t3_weights->require_metadata("speech_emb.weight").shape);
                const auto speech_pos = assets->t3_weights->require_f32(
                    "speech_pos_emb.emb.weight",
                    assets->t3_weights->require_metadata("speech_pos_emb.emb.weight").shape);
                const int64_t hidden_size = weights->hidden_size;
                std::vector<float> bos(static_cast<size_t>(hidden_size));
                for (int64_t i = 0; i < hidden_size; ++i) {
                    bos[static_cast<size_t>(i)] =
                        speech_emb[static_cast<size_t>(6561 * hidden_size + i)] +
                        speech_pos[static_cast<size_t>(i)];
                }
                const auto prefill = component.probe_prefill_embeddings(bos);
                if (!first_case) {
                    output += ",\n";
                }
                first_case = false;
                output += "    {\n      \"name\": \"" + name + "\",\n";
                output += "      \"prefill_logits\": [";
                for (size_t i = 0; i < prefill.logits.size(); ++i) {
                    if (i > 0) {
                        output += ", ";
                    }
                    output += std::to_string(prefill.logits[i]);
                }
                output += "],\n      \"layer_hiddens\": [\n";
                for (size_t layer = 0; layer < prefill.layer_hiddens.size(); ++layer) {
                    if (layer > 0) {
                        output += ",\n";
                    }
                    output += "        [";
                    const auto & hidden = prefill.layer_hiddens[layer];
                    for (size_t i = 0; i < hidden.size(); ++i) {
                        if (i > 0) {
                            output += ", ";
                        }
                        output += std::to_string(hidden[i]);
                    }
                    output += "]";
                }
                output += "\n      ],\n      \"step_logits\": []\n    }";
                std::printf("%s: bos_single probe done\n", name.c_str());
                continue;
            }

            loudr::T3GenerateRequest request;
            for (const auto & id : case_value.require("speaker_embedding").as_array()) {
                request.speaker_embedding.push_back(id.as_f32());
            }
            for (const auto & id : case_value.require("cond_prompt_tokens").as_array()) {
                request.cond_prompt_speech_tokens.push_back(static_cast<int32_t>(id.as_i64()));
            }
            request.emotion_adv = {0.5f};
            for (const auto & id : case_value.require("text_tokens").as_array()) {
                request.text_tokens.push_back(static_cast<int32_t>(id.as_i64()));
            }

            const auto prefill = component.probe_prefill(request);
            const int64_t prefill_len =
                static_cast<int64_t>(case_value.require("prefill_len").as_i64());

            if (!first_case) {
                output += ",\n";
            }
            first_case = false;
            output += "    {\n      \"name\": \"" + name + "\",\n";
            output += "      \"prefill_logits\": [";
            for (size_t i = 0; i < prefill.logits.size(); ++i) {
                if (i > 0) {
                    output += ", ";
                }
                output += std::to_string(prefill.logits[i]);
            }
            output += "],\n      \"layer_keys\": [\n";
            for (size_t layer = 0; layer < prefill.layer_keys.size(); ++layer) {
                if (layer > 0) {
                    output += ",\n";
                }
                output += "        [";
                const auto & keys = prefill.layer_keys[layer];
                for (size_t i = 0; i < keys.size(); ++i) {
                    if (i > 0) {
                        output += ", ";
                    }
                    output += std::to_string(keys[i]);
                }
                output += "]";
            }
            output += "\n      ],\n      \"layer_hiddens\": [\n";
            for (size_t layer = 0; layer < prefill.layer_hiddens.size(); ++layer) {
                if (layer > 0) {
                    output += ",\n";
                }
                output += "        [";
                const auto & hidden = prefill.layer_hiddens[layer];
                for (size_t i = 0; i < hidden.size(); ++i) {
                    if (i > 0) {
                        output += ", ";
                    }
                    output += std::to_string(hidden[i]);
                }
                output += "]";
            }
            output += "\n      ],\n      \"embeddings\": [";
            for (size_t i = 0; i < prefill.embeddings.size(); ++i) {
                if (i > 0) {
                    output += ", ";
                }
                output += std::to_string(prefill.embeddings[i]);
            }
            output += "],\n      \"step_logits\": [\n";

            const auto & greedy = case_value.require("greedy_tokens").as_array();
            const auto & step_logits_ref = case_value.require("step_logits").as_array();
            bool first_step = true;
            std::shared_ptr<void> step_cache = prefill.cache;
            for (size_t step = 0; step < greedy.size(); ++step) {
                const int32_t token = static_cast<int32_t>(greedy[step].as_i64());
                const auto step_outputs = component.probe_step(
                    step_cache, token, static_cast<int64_t>(step) + 1, prefill_len + static_cast<int64_t>(step));
                step_cache = step_outputs.cache;
                const auto & logits = step_outputs.logits;
                if (!first_step) {
                    output += ",\n";
                }
                first_step = false;
                output += "      [";
                for (size_t i = 0; i < logits.size(); ++i) {
                    if (i > 0) {
                        output += ", ";
                    }
                    output += std::to_string(logits[i]);
                }
                output += "]";
            }
            output += "\n      ]\n    }";
            std::printf("%s: prefill argmax computed, %zu steps\n", name.c_str(), greedy.size());
        }
        output += "\n  ]\n}\n";

        FILE * handle = std::fopen(argv[3], "wb");
        if (handle == nullptr) {
            throw std::runtime_error(std::string("cannot open ") + argv[3]);
        }
        std::fwrite(output.data(), 1, output.size(), handle);
        std::fclose(handle);
        std::printf("wrote %s\n", argv[3]);
        return 0;
    } catch (const std::exception & error) {
        std::fprintf(stderr, "error: %s\n", error.what());
        return 1;
    }
}