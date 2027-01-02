#pragma once

#include "engine/framework/runtime/session_base.h"
#include "engine/community_models/loudr/assets.h"
#include "engine/community_models/loudr/tts.h"

#include <memory>
#include <string>

namespace engine::community_models::loudr {

class LoudrSession final
    : public runtime::RuntimeSessionBase
    , public runtime::IOfflineVoiceTaskSession {
public:
    LoudrSession(
        runtime::TaskSpec task,
        runtime::SessionOptions options,
        std::shared_ptr<const LoudrAssets> assets);
    ~LoudrSession() override;

    std::string family() const override;
    runtime::VoiceTaskKind task_kind() const override;
    runtime::RunMode run_mode() const override;
    void prepare(const runtime::SessionPreparationRequest & request) override;
    runtime::TaskResult run(const runtime::TaskRequest & request) override;

private:
    runtime::TaskSpec task_;
    std::shared_ptr<const LoudrAssets> assets_;
    std::unique_ptr<LoudrTTSComponent> component_;
    // `loudr.weight_type` (default F32): the S3Gen weight storage the prepared
    // component loads with; see the storage rationale in tts.cpp.
    engine::assets::TensorStorageType s3gen_storage_ = engine::assets::TensorStorageType::F32;
};

}  // namespace engine::community_models::loudr