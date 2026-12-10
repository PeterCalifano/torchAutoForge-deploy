/**
 * @file testCInferenceManager_TensorRT.cpp
 * @brief Standalone TensorRT tests on engines built for the test machine.
 * @details Set PTAFDEPLOY_TENSORRT_RUNTIME_FIXTURES to the output directory of
 *          tests/inference/test_data/make_tensorrt_runtime_fixtures.py.
 */

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>
#include <inference/tensorrt/tensorrt_inference_engine.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <iterator>
#include <span>
#include <string>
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

    const std::vector<float> kFewNonZero{0.0F, -2.0F, 0.0F, 3.0F, 0.0F, -4.0F, 0.0F, 0.0F};

    /** @brief Build the single view of the nonzero engine. */
    [[nodiscard]] std::vector<infer::STensorView>
    MakeNonZeroInputs(const std::span<const float> values)
    {
        return {{{"values",
                  infer::ETensorElementType::float32,
                  {static_cast<int64_t>(values.size())},
                  infer::EMemoryLocation::host},
                 values.data(),
                 values.size_bytes()}};
    }

    [[nodiscard]] const infer::STensorBuffer&
    FindOutput(const std::vector<infer::STensorBuffer>& outputs, const std::string& name)
    {
        const auto output = std::find_if(outputs.begin(), outputs.end(),
                                         [&](const infer::STensorBuffer& candidate)
                                         { return candidate.descriptor.name == name; });
        REQUIRE(output != outputs.end());
        return *output;
    }

    /**
     * @brief Check one index output of the nonzero engine.
     * @details The engine views its input as one row, so each value it finds has row index 0
     *          and its position as column index. The output holds all row indices, then all
     *          column indices.
     */
    void RequireIndices(const std::vector<infer::STensorBuffer>& outputs, const std::string& name,
                        const std::vector<int32_t>& positions)
    {
        const infer::STensorBuffer& output = FindOutput(outputs, name);
        REQUIRE(output.descriptor.shape ==
                std::vector<int64_t>{2, static_cast<int64_t>(positions.size())});
        std::vector<int32_t> expected(positions.size(), 0);
        expected.insert(expected.end(), positions.begin(), positions.end());
        const std::span<const int32_t> indices = infer::GetTensorValues<int32_t>(output);
        REQUIRE(std::vector<int32_t>(indices.begin(), indices.end()) == expected);
    }

    /** @brief Run the nonzero engine and check its two index outputs and the input copy. */
    void RequireNonZero(const CBackend& backend, const std::vector<float>& values,
                        const std::vector<int32_t>& nonzero_positions,
                        const std::vector<int32_t>& negative_positions)
    {
        const auto outputs = backend.Infer(MakeNonZeroInputs(values));
        REQUIRE(outputs.size() == 3U);
        RequireIndices(outputs, "indices", nonzero_positions);
        RequireIndices(outputs, "negative_indices", negative_positions);
        const infer::STensorBuffer& echo = FindOutput(outputs, "echo");
        REQUIRE(echo.descriptor.shape == std::vector<int64_t>{static_cast<int64_t>(values.size())});
        const std::span<const float> echoed = infer::GetTensorValues<float>(echo);
        REQUIRE(std::vector<float>(echoed.begin(), echoed.end()) == values);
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

TEST_CASE("TensorRT returns data-dependent outputs of zero, few and many elements",
          "[inference][tensorrt]")
{
    const CBackend backend(FixturePath("nonzero.engine"), MakeOptions(0));
    const std::vector<float> zeros(8, 0.0F);
    std::vector<float> many{1, -1, 1, -1, 1, -1, 1, -1};
    many.resize(128, 0.0F);

    RequireNonZero(backend, zeros, {}, {});
    const auto few_outputs = backend.Infer(MakeNonZeroInputs(kFewNonZero));
    RequireNonZero(backend, many, {0, 1, 2, 3, 4, 5, 6, 7}, {1, 3, 5, 7});

    // Check the saved results while the current outputs still contain different indices.
    RequireIndices(few_outputs, "indices", {1, 3, 5});
    RequireIndices(few_outputs, "negative_indices", {1, 5});
    RequireNonZero(backend, kFewNonZero, {1, 3, 5}, {1, 5});
    RequireNonZero(backend, zeros, {}, {});
}

TEST_CASE("TensorRT stays usable after the allocation limit refuses an output",
          "[inference][tensorrt]")
{
    // 16384 input values take 65536 bytes and their index pairs 131072 bytes.
    const std::vector<float> all_nonzero(16384, 1.0F);
    infer::SInferenceOptions options = MakeOptions(0);

    // This limit admits the input but not the index output TensorRT requests while it runs.
    options.max_allocation_bytes = 100000;
    const CBackend output_limited(FixturePath("nonzero.engine"), options);
    RequireNonZero(output_limited, kFewNonZero, {1, 3, 5}, {1, 5});
    REQUIRE_THROWS_WITH(
        output_limited.Infer(MakeNonZeroInputs(all_nonzero)),
        "Native allocation refused for TensorRT device buffer: requested_bytes=131072, "
        "max_allocation_bytes=100000");
    RequireNonZero(output_limited, kFewNonZero, {1, 3, 5}, {1, 5});
}

TEST_CASE("TensorRT owns mixed-size outputs across reuse and reload", "[inference][tensorrt]")
{
    auto options = MakeOptions(0);
    options.max_allocation_bytes = 4'000'000;
    CBackend backend(FixturePath("mixed_size_outputs.engine"), options);
    const infer::SFloatTensor offsets{"offsets", {1, 1024}, std::vector<float>(1024, 2.0F)};

    const auto infer_outputs = [&](const int64_t rows, const float input)
    {
        const infer::SFloatTensor values{
            "values", {rows, 1}, std::vector<float>(static_cast<size_t>(rows), input)};
        return backend.Infer({infer::MakeTensorView(values), infer::MakeTensorView(offsets)});
    };
    const auto require_wide = [](const std::vector<infer::STensorBuffer>& outputs,
                                 const int64_t rows, const float expected)
    {
        const auto& wide = FindOutput(outputs, "wide");
        REQUIRE(wide.descriptor.shape == std::vector<int64_t>{rows, 1024});
        const auto values = infer::GetTensorValues<float>(wide);
        REQUIRE(std::ranges::count(values, expected) == std::ssize(values));
    };

    auto first = infer_outputs(800, 1.0F);
    const auto second = infer_outputs(800, 2.0F);
    const auto counts = infer::GetTensorValues<int32_t>(FindOutput(second, "count_copy"));
    REQUIRE(std::ranges::equal(counts, std::array{2, 2}));
    require_wide(first, 800, 3.0F);
    for (auto& output : first)
    {
        output.storage.front() ^= std::byte{1};
    }
    require_wide(second, 800, 4.0F);

    require_wide(infer_outputs(1, 3.0F), 1, 5.0F);
    require_wide(infer_outputs(0, 0.0F), 0, 0.0F);
    require_wide(infer_outputs(900, 4.0F), 900, 6.0F);
    REQUIRE_THROWS_WITH(infer_outputs(1025, 5.0F),
                        "Native allocation refused for owned tensor buffer: "
                        "requested_bytes=4198400, max_allocation_bytes=4000000");
    require_wide(infer_outputs(800, 6.0F), 800, 8.0F);

    backend.LoadModel(FixturePath("dense_sum.engine"), options);
    RequireSum(backend, kLeft, kRight, kSum);
    require_wide(second, 800, 4.0F);
}

TEST_CASE("TensorRT runs an input that fits only optimization profile 1", "[inference][tensorrt]")
{
    // The dense_sum profiles allow at most 8 and 16 elements.
    const CBackend backend(FixturePath("dense_sum.engine"), MakeOptions(1));

    RequireSum(backend, std::vector<float>(12, 3.0F), std::vector<float>(12, 5.0F),
               std::vector<float>(12, 8.0F));
}

TEST_CASE("TensorRT fixes input shapes at load and refuses other shapes", "[inference][tensorrt]")
{
    auto options = MakeOptions(0);
    options.tensorrt_input_shapes = {{"left", {4}}, {"right", {4}}};
    CBackend backend(FixturePath("dense_sum.engine"), options);
    RequireSum(backend, kLeft, kRight, kSum);

    REQUIRE_THROWS_WITH(RequireSum(backend, std::span(kLeft).first<2>(),
                                   std::span(kRight).first<2>(), {11.0F, 22.0F}),
                        "Input shape mismatch for tensor: left; expected [4], given [2]");
    RequireSum(backend, kLeft, kRight, kSum);

    // Profile 0 admits at most 8 elements.
    options.tensorrt_input_shapes = {{"left", {12}}};
    REQUIRE_THROWS_WITH(
        backend.LoadModel(FixturePath("dense_sum.engine"), options),
        "TensorRT rejected the fixed input shape for optimization profile 0: left [12]");
    RequireSum(backend, kLeft, kRight, kSum);

    // Each shape fits profile 0, but the sum cannot add 2 and 4 elements.
    options.tensorrt_input_shapes = {{"left", {2}}, {"right", {4}}};
    REQUIRE_THROWS_WITH(
        backend.LoadModel(FixturePath("dense_sum.engine"), options),
        "TensorRT rejected the fixed input shapes for optimization profile 0: left [2], right [4]");
    RequireSum(backend, kLeft, kRight, kSum);
}
