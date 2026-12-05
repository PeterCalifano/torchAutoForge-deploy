/**
 * @file testReloadSafety.cpp
 * @brief Preserve public facade behavior across failed reloads and backend switches.
 */

#include <catch2/catch_template_test_macros.hpp>
#include <catch2/catch_test_macros.hpp>
#include <inference/inference_manager.h>
#include <inference/model_facade.h>

#include <chrono>
#include <filesystem>
#include <fstream>
#include <type_traits>
#include <vector>

namespace infer = ptafdeploy::inference;
namespace fs = std::filesystem;

TEMPLATE_TEST_CASE("Public facades retain usable models after reload failure",
                   "[inference][reload]", infer::CInferenceManager, infer::CModelFacade)
{
    const auto onnx_path = fs::path(__FILE__).parent_path().parent_path() /
                           "matlab/testSamples/tracedSampleModel.onnx";
    const auto temp_dir =
        fs::temp_directory_path() /
        ("ptaf-reload-" +
         std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    REQUIRE(fs::create_directory(temp_dir));
    struct SDirectoryCleanup
    {
        fs::path path;
        ~SDirectoryCleanup()
        {
            std::error_code error;
            fs::remove_all(path, error);
        }
    } cleanup{temp_dir};
    const auto corrupt_path = temp_dir / "corrupt.onnx";
    {
        std::ofstream file;
        file.exceptions(std::ios::badbit | std::ios::failbit);
        file.open(corrupt_path);
        file << "invalid ONNX";
        file.close();
    }

    infer::SRuntimeConfig runtime;
    runtime.UseCpuOnly();
    runtime.SetThreadCounts(1, 1);
    const std::vector<float> traced_input{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11};
    TestType model;
    REQUIRE_THROWS(model.LoadModelWithRuntimeConfig(corrupt_path.string(), runtime));
    REQUIRE_THROWS(model.InferSingleFloatInput(traced_input, {1, 11}));

    model.LoadModelWithRuntimeConfig(onnx_path.string(), runtime);

    // The single-leaf tree returns its stored targets for every image.
    const auto second_path = fs::path(__FILE__).parent_path() / "test_data/cpu_tree_centroid.onnx";
    const std::vector<float> image{1, 2, 3, 4};
    const std::vector<float> centroid{0.25F, 0.75F};
    model.LoadModelWithRuntimeConfig(second_path.string(), runtime);
    REQUIRE(model.InferSingleFloatInput(image, {1, 1, 2, 2}) == centroid);
    const auto backend_detail = model.GetBackendDetail();
    const auto input_info = model.GetInputInfo(0);

    // Each failure must leave the most recently loaded model usable.
    for (const auto& path : {corrupt_path, temp_dir / "missing.onnx", temp_dir / "missing.engine"})
    {
        CAPTURE(path);
        REQUIRE_THROWS(model.LoadModel(path.string()));
        REQUIRE(model.GetBackendDetail() == backend_detail);
        REQUIRE(model.GetInputInfo(0).name == input_info.name);
        REQUIRE(model.GetInputInfo(0).shape == input_info.shape);
        REQUIRE(model.InferSingleFloatInput(image, {1, 1, 2, 2}) == centroid);
        if constexpr (std::is_same_v<TestType, infer::CModelFacade>)
        {
            const auto contract = model.GetContract();
            REQUIRE(contract.artifact_path == second_path.string());
            REQUIRE(contract.runtime.execution_target_priority ==
                    runtime.execution_target_priority);
            REQUIRE_FALSE(contract.runtime.allow_fallback);
        }
    }
    if constexpr (std::is_same_v<TestType, infer::CModelFacade>)
    {
        const auto original_contract = model.GetContract();
        auto replacement_runtime = runtime;
        replacement_runtime.SetDeviceId(7); // CPU execution still records the selected device.
        const auto invalid_role = static_cast<infer::EModelRole>(999);
        const infer::SModelRoleConfig invalid_config{invalid_role};

        // Cover each public role entry point, including valid artifacts with invalid contracts.
        REQUIRE_THROWS(model.LoadModelWithRole(onnx_path.string(), invalid_role));
        REQUIRE_THROWS(model.LoadModelWithRoleConfig(onnx_path.string(), invalid_config));
        REQUIRE_THROWS(model.LoadModelWithRoleAndRuntimeConfig(
            onnx_path.string(), invalid_role, replacement_runtime));
        REQUIRE_THROWS(model.LoadModelWithRoleConfigAndRuntimeConfig(
            onnx_path.string(), invalid_config, replacement_runtime));
        REQUIRE_THROWS(model.LoadModelConfig(corrupt_path.string()));
        REQUIRE_THROWS(model.LoadModelConfigWithRuntimeConfig(
            corrupt_path.string(), replacement_runtime));

        REQUIRE(model.GetBackendDetail() == backend_detail);
        REQUIRE(model.GetContract().role == original_contract.role);
        REQUIRE(model.GetContract().runtime.device_id == original_contract.runtime.device_id);
        REQUIRE(model.InferSingleFloatInput(image, {1, 1, 2, 2}) == centroid);
    }
}
