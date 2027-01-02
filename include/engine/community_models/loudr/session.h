#pragma once

#include "engine/framework/runtime/session_base.h"
#include "engine/framework/runtime/streaming_tts_session.h"
#include "engine/community_models/loudr/assets.h"
#include "engine/community_models/loudr/tts.h"

#include <memory>
#include <string>

namespace engine::community_models::loudr {

// Offline joins every rendered window before returning; streaming publishes
// each edge-faded window as its render completes (loudkit's stream: one Result
// per window, concatenated joins are the same bytes), so a long passage starts
// playing after its first window instead of after the last one.
class LoudrSession final
    : public runtime::RuntimeSessionBase
    , public runtime::IOfflineVoiceTaskSession
    , public runtime::StreamingTtsSessionBase {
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
    runtime::TaskResult generate_stream(const runtime::TaskRequest & request) override;
    void reset_stream_state() override;
    runtime::TaskResult synthesize(const runtime::TaskRequest & request, bool streaming);

    runtime::TaskSpec task_;
    std::shared_ptr<const LoudrAssets> assets_;
    std::unique_ptr<LoudrTTSComponent> component_;
    // `loudr.weight_type` (default F32): the S3Gen weight storage the prepared
    // component loads with; see the storage rationale in tts.cpp.
    engine::assets::TensorStorageType s3gen_storage_ = engine::assets::TensorStorageType::F32;
};

}  // namespace engine::community_models::loudr