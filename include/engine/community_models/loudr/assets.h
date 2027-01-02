#pragma once

#include "engine/framework/assets/resource_bundle.h"
#include "engine/framework/assets/tensor_source.h"

#include <filesystem>
#include <memory>

namespace engine::community_models::loudr {

struct LoudrAssets {
    engine::assets::ResourceBundle resources;
    std::shared_ptr<const engine::assets::TensorSource> t3_weights;
    std::shared_ptr<const engine::assets::TensorSource> s3gen_weights;
    std::shared_ptr<const engine::assets::TensorSource> voices;
    // Reference-audio cloning weights (loudr-1-enrollment.safetensors with the
    // s3gen. prefix stripped, and ve.safetensors). Null when the package was
    // converted without them: built-in voices still work, cloning does not.
    std::shared_ptr<const engine::assets::TensorSource> enrollment;
    std::shared_ptr<const engine::assets::TensorSource> voice_encoder;
};

std::shared_ptr<const LoudrAssets> load_loudr_assets(const std::filesystem::path & model_path);

}  // namespace engine::community_models::loudr