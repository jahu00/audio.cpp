#include "engine/community_models/loudr/loader.h"

#include "engine/community_models/loudr/session.h"

#include "engine/framework/model_spec/package.h"

#include <memory>
#include <stdexcept>

namespace engine::community_models::loudr {

namespace {

runtime::CapabilitySet capabilities(const LoudrAssets &) {
    runtime::CapabilitySet out;
    out.supported_tasks.push_back(
        {runtime::VoiceTaskKind::Tts, {runtime::RunMode::Offline, runtime::RunMode::Streaming}});
    out.languages = {"en", "es", "de", "pt", "fr", "it", "pl", "nl", "sv", "da"};
    // Reference-audio cloning is supported whenever the package carries the
    // enrollment weights; a package without them reports the capability and
    // the session refuses the request with a reconversion hint.
    out.supports_speaker_reference = true;
    out.supports_style_condition = false;
    return out;
}

runtime::ModelMetadata metadata(const LoudrAssets &) {
    runtime::ModelMetadata out;
    out.family = "loudr";
    out.description =
        "loudR-1: compact multilingual TTS (Llama-style T3 generator + conditional-flow S3Gen + HiFT "
        "vocoder) with 64 built-in voices across ten languages, plus reference-audio voice cloning "
        "via loudkit's enrollment recipe.";
    return out;
}

runtime::ModelCliInterface cli() {
    runtime::ModelCliInterface out;
    out.request_options = {
        {"voice_id", "string", "Built-in voice ID (one of the 64 shipped profiles). Default: joe.", false, "joe"},
        {"language", "string", "Text language code: en, es, de, pt, fr, it, pl, nl, sv, da. Default: en.", false, "en"},
        {"seed", "int", "RNG seed for this request; omitted requests choose a fresh random seed.", false, "0", "0", "4294967295"},
        {"temperature", "float", "T3 sampling temperature; must be > 0. Default: the checkpoint's 0.8.", false, "0.8"},
        {"min_p", "float", "T3 min_p cutoff in logit space. Default: the checkpoint's 0.05.", false, "0.05"},
        {"repetition_penalty", "float", "T3 token repetition penalty over seen tokens. Default: the checkpoint's 1.2.", false, "1.2"},
        {"max_tokens", "int", "Maximum generated speech tokens for the request. Default: 255 (the checkpoint's chunk budget).", false, "255", "1"},
    };
    return out;
}

class LoudrLoader final : public runtime::IVoiceModelLoader {
public:
    std::string family() const override {
        return "loudr";
    }

    runtime::CapabilitySet advertised_capabilities() const override {
        LoudrAssets assets;
        return capabilities(assets);
    }

    bool can_load(const runtime::ModelLoadRequest & request) const override {
        try {
            (void) engine::model_spec::load_resource_bundle(
                request.model_path,
                engine::model_spec::default_spec_path(family()));
            return !request.family_hint.has_value() || *request.family_hint == family();
        } catch (...) {
            return false;
        }
    }

    runtime::ModelInspection inspect(const runtime::ModelLoadRequest & request) const override {
        const auto assets = load_loudr_assets(request.model_path);
        runtime::ModelInspection inspection;
        inspection.model_root = assets->resources.model_root();
        inspection.metadata = metadata(*assets);
        inspection.capabilities = capabilities(*assets);
        inspection.cli = cli();
        const auto spec_path = engine::model_spec::default_spec_path(family());
        inspection.discovered_configs = runtime::discover_named_assets_from_package_spec(
            request.model_path,
            spec_path,
            engine::model_spec::ResourceKind::Files);
        inspection.discovered_weights = runtime::discover_named_assets_from_package_spec(
            request.model_path,
            spec_path,
            engine::model_spec::ResourceKind::Tensors);
        return inspection;
    }

    std::unique_ptr<runtime::ILoadedVoiceModel> load(const runtime::ModelLoadRequest & request) const override {
        return load_loudr_model(request.model_path);
    }
};

}  // namespace

LoudrLoadedModel::LoudrLoadedModel(
    runtime::ModelMetadata metadata,
    runtime::CapabilitySet capabilities,
    std::shared_ptr<const LoudrAssets> assets)
    : metadata_(std::move(metadata)),
      capabilities_(std::move(capabilities)),
      assets_(std::move(assets)) {
    if (assets_ == nullptr) {
        throw std::runtime_error("loudR loaded model requires assets");
    }
}

const runtime::ModelMetadata & LoudrLoadedModel::metadata() const noexcept {
    return metadata_;
}

const runtime::CapabilitySet & LoudrLoadedModel::capabilities() const noexcept {
    return capabilities_;
}

std::unique_ptr<runtime::IVoiceTaskSession> LoudrLoadedModel::create_task_session(
    const runtime::TaskSpec & task,
    const runtime::SessionOptions & options) const {
    if (task.task != runtime::VoiceTaskKind::Tts) {
        throw std::runtime_error("loudR supports TTS only");
    }
    return std::make_unique<LoudrSession>(task, options, assets_);
}

std::unique_ptr<LoudrLoadedModel> load_loudr_model(const std::filesystem::path & model_root) {
    auto assets = load_loudr_assets(model_root);
    return std::make_unique<LoudrLoadedModel>(metadata(*assets), capabilities(*assets), std::move(assets));
}

std::shared_ptr<runtime::IVoiceModelLoader> make_loudr_loader() {
    return std::make_shared<LoudrLoader>();
}

}  // namespace engine::community_models::loudr