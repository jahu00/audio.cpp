#pragma once

#include "engine/framework/runtime/model.h"
#include "engine/community_models/loudr/assets.h"

#include <filesystem>
#include <memory>

namespace engine::community_models::loudr {

class LoudrLoadedModel final : public runtime::ILoadedVoiceModel {
public:
    LoudrLoadedModel(
        runtime::ModelMetadata metadata,
        runtime::CapabilitySet capabilities,
        std::shared_ptr<const LoudrAssets> assets);

    const runtime::ModelMetadata & metadata() const noexcept override;
    const runtime::CapabilitySet & capabilities() const noexcept override;
    std::unique_ptr<runtime::IVoiceTaskSession> create_task_session(
        const runtime::TaskSpec & task,
        const runtime::SessionOptions & options) const override;

private:
    runtime::ModelMetadata metadata_;
    runtime::CapabilitySet capabilities_;
    std::shared_ptr<const LoudrAssets> assets_;
};

std::unique_ptr<LoudrLoadedModel> load_loudr_model(const std::filesystem::path & model_root);
std::shared_ptr<runtime::IVoiceModelLoader> make_loudr_loader();

}  // namespace engine::community_models::loudr