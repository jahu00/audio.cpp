#include "engine/community_models/loudr/assets.h"

#include "engine/framework/model_spec/package.h"

namespace engine::community_models::loudr {

std::shared_ptr<const LoudrAssets> load_loudr_assets(const std::filesystem::path & model_path) {
    auto out = std::make_shared<LoudrAssets>();
    out->resources = engine::model_spec::load_resource_bundle(
        model_path,
        engine::model_spec::default_spec_path("loudr"));
    out->t3_weights = out->resources.open_tensor_source("t3");
    out->s3gen_weights = out->resources.open_tensor_source("s3gen");
    out->voices = out->resources.open_tensor_source("voices");
    if (out->resources.has_tensor_source("enrollment")) {
        out->enrollment = out->resources.open_tensor_source("enrollment");
        out->voice_encoder = out->resources.open_tensor_source("voice_encoder");
    }
    return out;
}

}  // namespace engine::community_models::loudr