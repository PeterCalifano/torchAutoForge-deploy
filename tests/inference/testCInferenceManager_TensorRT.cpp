/**
 * @file testCInferenceManager_TensorRT.cpp
 * @brief Standalone TensorRT tests on engines built for the test machine.
 * @details Set PTAFDEPLOY_TENSORRT_RUNTIME_FIXTURES to the output directory of
 *          tests/inference/test_data/make_tensorrt_runtime_fixtures.py.
 */

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>
#include <inference/tensorrt/tensorrt_inference_engine.h>

#include <array>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <span>
#include <vector>

namespace
{
    namespace infer = ptafdeploy::inference;
    using CBackend = infer::tensorrt::CInferenceManager_TensorRT_Engine;
    using Catch::Matchers::ContainsSubstring;

    constexpr std::array<float, 4> kLeft{1.0F, 2.0F, 3.0F, 4.0F};
    constexpr std::array<float, 4> kRight{10.0F, 20.0F, 30.0F, 40.0F};
    const std::vector<float> kSum{11.0F, 22.0F, 33.0F, 44.0F};

    [[nodiscard]] std::filesystem::path FixturePath(const char* filename)
    {
        const char* directory = std::getenv("PTAFDEPLOY_TENSORRT_RUNTIME_FIXTURES");
        if (directory == nullptr || *directory == '\0')
        {
            SKIP("Set PTAFDEPLOY_TENSORRT_RUNTIME_FIXTURES to the generated engine directory");
        }
        return std::filesystem::path(directory) / filename;
    }

    [[nodiscard]] infer::SInferenceOptions MakeOptions(const int profile_index)
    {
        infer::SInferenceOptions options;
        const char* device_env = std::getenv("PTAFDEPLOY_TENSORRT_TEST_DEVICE");
        options.device_id = device_env == nullptr ? 0 : std::atoi(device_env);
        options.execution_target_priority = {infer::EExecutionTarget::cuda};
        options.allow_fallback = false;
        options.tensorrt_optimization_profile_index = profile_index;
        options.max_allocation_bytes = 0;
        return options;
    }

    void RequireSum(const CBackend& backend, const std::span<const float> left,
                    const std::span<const float> right, const std::vector<float>& expected)
    {
        constexpr auto kFloat32 = infer::ETensorElementType::float32;
        constexpr auto kHost = infer::EMemoryLocation::host;
        const auto outputs =
            backend.Infer({{{"left", kFloat32, {static_cast<int64_t>(left.size())}, kHost},
                            left.data(),
                            left.size_bytes()},
                           {{"right", kFloat32, {static_cast<int64_t>(right.size())}, kHost},
                            right.data(),
                            right.size_bytes()}});
        REQUIRE(outputs.size() == 1U);
        REQUIRE(outputs.front().descriptor.name == "sum");
        REQUIRE(outputs.front().descriptor.shape ==
                std::vector<int64_t>{static_cast<int64_t>(expected.size())});
        const auto values = infer::GetTensorValues<float>(outputs.front());
        REQUIRE(std::vector<float>(values.begin(), values.end()) == expected);
    }
} // namespace

TEST_CASE("TensorRT runs empty tensors before and between non-empty calls", "[inference][tensorrt]")
{
    const CBackend backend(FixturePath("dense_sum.engine"), MakeOptions(0));

    RequireSum(backend, {}, {}, {});
    RequireSum(backend, kLeft, kRight, kSum);
    RequireSum(backend, {}, {}, {});
    RequireSum(backend, std::span(kLeft).first<2>(), std::span(kRight).first<2>(), {11.0F, 22.0F});
}

TEST_CASE("TensorRT refuses a packed input and keeps the loaded engine", "[inference][tensorrt]")
{
    const auto options = MakeOptions(0);
    CBackend backend(FixturePath("dense_sum.engine"), options);
    const auto packed_path = FixturePath("packed_input.engine");

    REQUIRE_THROWS_WITH(backend.LoadModel(packed_path, options),
                        ContainsSubstring("dense LINEAR storage") && ContainsSubstring("'value'"));
    RequireSum(backend, kLeft, kRight, kSum);
}
