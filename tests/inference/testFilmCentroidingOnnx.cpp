/**
 * @file testFilmCentroidingOnnx.cpp
 * @brief Image-plus-prior FiLM model contract checks on CPU and optional CUDA.
 */

#include <catch2/catch_test_macros.hpp>
#include <inference/inference_build_info.h>
#include <inference/model_facade.h>
#include <inference/task_adapters.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <memory>
#include <string>
#include <vector>

namespace
{
    namespace fs = std::filesystem;
    namespace infer = ptafdeploy::inference;

    constexpr int64_t kImageHeight = 1536;
    constexpr int64_t kImageWidth = 2048;
    constexpr double kReferenceSizeMinM = 1.0e2;
    constexpr double kReferenceSizeMaxM = 1.0e7;
    constexpr double kReferenceSizeGamma = 0.85;

    struct SSyntheticCentroidingSample
    {
        infer::SFloatTensor image{};
        infer::SFloatTensor prior_vector{};
    };

    [[nodiscard]] std::string GetOptionalFilmCentroidingOnnxPath()
    {
        if (const char* env_path = std::getenv("PTAFDEPLOY_FILM_CENTROIDING_ONNX"))
        {
            return env_path;
        }

        return {};
    }

    [[nodiscard]] SSyntheticCentroidingSample MakeLambertianCentroidingSample()
    {
        constexpr float centre_x_px = 1032.0F;
        constexpr float centre_y_px = 742.0F;
        constexpr float radius_px = 210.0F;
        constexpr float phase_angle_rad = 0.0F;
        constexpr float sun_direction_angle_rad = 0.0F;
        constexpr float reference_size_m = 1250.0F;

        std::vector<float> image_values(static_cast<size_t>(kImageHeight * kImageWidth), 0.0F);
        const float cos_phase = std::cos(phase_angle_rad);
        const float sin_phase = std::sin(phase_angle_rad);
        const float light_x = sin_phase * std::cos(sun_direction_angle_rad);
        const float light_y = sin_phase * std::sin(sun_direction_angle_rad);
        const float light_z = cos_phase;

        for (int64_t y = 0; y < kImageHeight; ++y)
        {
            for (int64_t x = 0; x < kImageWidth; ++x)
            {
                const float dx = (static_cast<float>(x) - centre_x_px) / radius_px;
                const float dy = (static_cast<float>(y) - centre_y_px) / radius_px;
                const float radial_sq = dx * dx + dy * dy;
                if (radial_sq >= 1.0F)
                {
                    continue;
                }

                const float normal_z = std::sqrt(1.0F - radial_sq);
                const float lambertian =
                    std::max(0.0F, dx * light_x + dy * light_y + normal_z * light_z);
                image_values[static_cast<size_t>(y * kImageWidth + x)] = lambertian;
            }
        }

        SSyntheticCentroidingSample sample;
        sample.image = infer::SFloatTensor{
            "image", {1, 1, kImageHeight, kImageWidth}, std::move(image_values)};
        const float normalized_size = static_cast<float>(infer::NormalizeLogFixedBounds(
            reference_size_m, kReferenceSizeMinM, kReferenceSizeMaxM, kReferenceSizeGamma));
        sample.prior_vector = infer::SFloatTensor{
            "prior_vector", {1, 3}, {phase_angle_rad, sun_direction_angle_rad, normalized_size}};
        return sample;
    }

    [[nodiscard]] fs::path WriteRuntimeManifest(const fs::path& onnx_path,
                                               const infer::EExecutionTarget execution_target)
    {
        const std::string target_name = infer::ToString(execution_target);
        const fs::path manifest_path =
            fs::temp_directory_path() /
            ("ptafdeploy_film_centroiding_" + target_name + "_" +
             std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) +
             ".ptafmodel");
        std::ofstream manifest;
        manifest.exceptions(std::ios::badbit | std::ios::failbit);
        manifest.open(manifest_path);
        manifest << "{\"schema_version\":1,\"artifact_path\":"
                 << std::quoted(fs::absolute(onnx_path).generic_string())
                 << ",\"task\":\"centroiding\",\"backend\":\"onnxruntime\","
                 << "\"preprocessing\":\"external_lambertian_grayscale_nchw_with_film_prior\","
                 << "\"postprocessing\":\"normalized_centroid_xy_and_cob\","
                 << "\"artifact\":\"onnx\",\"execution_target_priority\":["
                 << std::quoted(target_name);
        // ORT places shape/control nodes on CPU even when CUDA executes the learned layers.
        // Require CUDA registration while explicitly permitting these CPU graph nodes.
        if (execution_target == infer::EExecutionTarget::cuda)
        {
            manifest << ",\"cpu\"";
        }
        manifest << "],\"allow_fallback\":false}\n";
        manifest.close();
        return manifest_path;
    }

    void RunFilmCentroidingCase(const infer::EExecutionTarget execution_target,
                               const std::string& required_backend_fragment)
    {
        const fs::path onnx_path = GetOptionalFilmCentroidingOnnxPath();
        if (onnx_path.empty())
        {
            SKIP("Set PTAFDEPLOY_FILM_CENTROIDING_ONNX to run the FiLM centroiding ONNX contract "
                 "test.");
        }

        REQUIRE(fs::is_regular_file(onnx_path));
        const fs::path manifest_path = WriteRuntimeManifest(onnx_path, execution_target);
        struct Cleanup
        {
            fs::path path;
            ~Cleanup()
            {
                std::error_code ignored;
                fs::remove(path, ignored);
            }
        } cleanup{manifest_path};
        infer::CModelFacade model;
        model.LoadModelConfig(manifest_path.string());

        REQUIRE(model.GetRole() == "centroiding");
        REQUIRE(model.GetNumInputs() == 2);
        REQUIRE(model.GetNumOutputs() == 2);
        REQUIRE(model.GetInputInfo(0).name == "image");
        REQUIRE(model.GetInputInfo(0).shape ==
                std::vector<int64_t>{-1, 1, kImageHeight, kImageWidth});
        REQUIRE(model.GetInputInfo(1).name == "prior_vector");
        REQUIRE(model.GetInputInfo(1).shape == std::vector<int64_t>{-1, 3});
        REQUIRE(model.GetBackendDetail().find(required_backend_fragment) != std::string::npos);

        const SSyntheticCentroidingSample sample = MakeLambertianCentroidingSample();
        // Append the prior first: named inputs are routed by name, not by position.
        infer::CTensorTuple inputs;
        inputs.append(sample.prior_vector);
        inputs.append(sample.image);
        const infer::CTensorTuple outputs = model.InferTensors(inputs);

        const infer::SFloatTensor prediction =
            infer::MakeFloatTensor(*(outputs.getByName("prediction")));
        const infer::SFloatTensor centre_of_brightness =
            infer::MakeFloatTensor(*(outputs.getByName("centre_of_brightness")));

        REQUIRE(prediction.shape == std::vector<int64_t>{1, 2});
        REQUIRE(centre_of_brightness.shape == std::vector<int64_t>{1, 2});
        REQUIRE(prediction.values.size() == 2);
        REQUIRE(centre_of_brightness.values.size() == 2);
        REQUIRE(std::isfinite(prediction.values[0]));
        REQUIRE(std::isfinite(prediction.values[1]));

        infer::SFeatureRowSchema feature_schema;
        feature_schema.x_index = 0U;
        feature_schema.y_index = 1U;
        const std::vector<infer::SFeature2D> cob_features =
            infer::DecodeFeatureRows(centre_of_brightness, feature_schema);
        REQUIRE(cob_features.size() == 1U);

        // Synthetic illumination exercises the input contract, not learned accuracy.
        REQUIRE(std::isfinite(cob_features.front().position.x));
        REQUIRE(std::isfinite(cob_features.front().position.y));
    }
} // namespace

TEST_CASE("film_centroiding_onnx_runs_on_cpu_with_coherent_synthetic_inputs",
          "[inference][centroiding][film][ort][optional]")
{
    RunFilmCentroidingCase(infer::EExecutionTarget::cpu, "applied_ort_providers=cpu");
}

TEST_CASE("film_centroiding_onnx_runs_on_cuda_when_available",
          "[inference][centroiding][film][ort][cuda][optional]")
{
    if (!infer::IsOrtExecutionTargetAvailable(infer::EExecutionTarget::cuda))
    {
        SKIP("CUDA execution provider is not available in this ONNX Runtime installation");
    }
    RunFilmCentroidingCase(infer::EExecutionTarget::cuda, "applied_ort_providers=cuda,cpu");
}
