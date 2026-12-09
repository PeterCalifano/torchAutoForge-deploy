/**
 * @file testFeatureMatchingOnnx.cpp
 * @brief Mixed-dtype tuple inference on a model with the SuperGlue input and output contract.
 * @details The fixture `test_data/mixed_dtype_matcher.onnx` comes from
 *          `test_data/make_mixed_dtype_matcher.py`. Expected values are derived by hand from
 *          `scores = (d0^T d1 + k0 k1^T) * (s0 s1^T)`, `matches0 = argmax(scores, axis 2)` and
 *          `matching_scores0 = max(scores, axis 2)`, with `k` keypoints, `d` descriptors and `s`
 *          scores.
 */

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>
#include <inference/model_facade.h>

#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace
{
    namespace fs = std::filesystem;
    namespace infer = ptafdeploy::inference;
    using Catch::Matchers::ContainsSubstring;

    [[nodiscard]] fs::path GetMatcherConfigPath()
    {
        return fs::path(__FILE__).parent_path() / "model_configs" / "mixed_dtype_matcher.ptafmodel";
    }

    [[nodiscard]] infer::CTensorTuple MakeInputTuple(const std::vector<infer::SFloatTensor>& inputs)
    {
        infer::CTensorTuple tuple;
        for (const infer::SFloatTensor& input : inputs)
        {
            tuple.append(input);
        }

        return tuple;
    }

    // Case A: N = 3, M = 2, D = 2, listed in an order different from the model's inputs.
    [[nodiscard]] std::vector<infer::SFloatTensor> MakeCaseAInputs()
    {
        return {{"scores1", {1, 2}, {1.0F, 4.0F}},
                {"descriptors0", {1, 2, 3}, {1.0F, 0.0F, 1.0F, 0.0F, 1.0F, 1.0F}},
                {"keypoints1", {1, 2, 2}, {1.0F, 1.0F, 0.0F, -1.0F}},
                {"scores0", {1, 3}, {1.0F, 2.0F, 0.5F}},
                {"keypoints0", {1, 3, 2}, {1.0F, 0.0F, 0.0F, 1.0F, 2.0F, 2.0F}},
                {"descriptors1", {1, 2, 2}, {1.0F, 0.0F, 0.0F, 2.0F}}};
    }

    [[nodiscard]] std::vector<float> ReadFloat32(const infer::STensorBuffer& tensor)
    {
        const std::span<const float> values = infer::GetTensorValues<float>(tensor);
        return {values.begin(), values.end()};
    }

    [[nodiscard]] std::vector<int64_t> ReadInt64(const infer::STensorBuffer& tensor)
    {
        const std::span<const int64_t> values = infer::GetTensorValues<int64_t>(tensor);
        return {values.begin(), values.end()};
    }
} // namespace

TEST_CASE("feature_matching_onnx_runs_mixed_dtype_tuples", "[inference][feature_matching][ort]")
{
    infer::CModelFacade model;
    model.LoadModelConfig(GetMatcherConfigPath().string());

    SECTION("The contract reports names, dtypes and dynamic dimensions")
    {
        REQUIRE(model.GetRole() == "feature_matching");
        REQUIRE(model.GetNumInputs() == 6U);
        REQUIRE(model.GetNumOutputs() == 3U);
        const std::vector<std::string> input_names{"keypoints0",   "keypoints1", "descriptors0",
                                                   "descriptors1", "scores0",    "scores1"};
        for (size_t i = 0U; i < input_names.size(); ++i)
        {
            REQUIRE(model.GetInputInfo(i).name == input_names[i]);
            REQUIRE(model.GetInputInfo(i).dtype == "float32");
        }
        REQUIRE(model.GetInputInfo(0).shape == std::vector<int64_t>{1, -1, 2});
        REQUIRE(model.GetInputInfo(2).shape == std::vector<int64_t>{1, -1, -1});
        REQUIRE(model.GetOutputInfo(0).name == "scores");
        REQUIRE(model.GetOutputInfo(0).dtype == "float32");
        REQUIRE(model.GetOutputInfo(1).name == "matches0");
        REQUIRE(model.GetOutputInfo(1).dtype == "int64");
        REQUIRE(model.GetOutputInfo(2).name == "matching_scores0");
        REQUIRE(model.GetOutputInfo(2).dtype == "float32");
    }

    SECTION("Named inputs are routed by name and outputs keep their dtypes")
    {
        const infer::CTensorTuple outputs = model.InferTensors(MakeInputTuple(MakeCaseAInputs()));

        REQUIRE(outputs.names() ==
                std::vector<std::string>{"scores", "matches0", "matching_scores0"});
        const infer::STensorBuffer& scores = *(outputs.getByName("scores"));
        const infer::STensorBuffer& matches = *(outputs.getByName("matches0"));
        const infer::STensorBuffer& matching_scores = *(outputs.getByName("matching_scores0"));
        REQUIRE(scores.descriptor.shape == std::vector<int64_t>{1, 3, 2});
        REQUIRE(ReadFloat32(scores) == std::vector<float>{2.0F, 0.0F, 2.0F, 8.0F, 2.5F, 0.0F});
        REQUIRE(matches.descriptor.dtype == infer::ETensorElementType::int64);
        REQUIRE(matches.descriptor.shape == std::vector<int64_t>{1, 3});
        REQUIRE(ReadInt64(matches) == std::vector<int64_t>{0, 1, 0});
        REQUIRE(ReadFloat32(matching_scores) == std::vector<float>{2.0F, 8.0F, 2.5F});
    }

    SECTION("Dynamic sizes change between calls without a reload")
    {
        // Case B: N = 1, M = 3, D = 2.
        const std::vector<infer::SFloatTensor> inputs{
            {"keypoints0", {1, 1, 2}, {1.0F, 1.0F}},
            {"keypoints1", {1, 3, 2}, {0.0F, 0.0F, 1.0F, 0.0F, 0.0F, -3.0F}},
            {"descriptors0", {1, 2, 1}, {2.0F, 1.0F}},
            {"descriptors1", {1, 2, 3}, {1.0F, 0.0F, 1.0F, 0.0F, 1.0F, 1.0F}},
            {"scores0", {1, 1}, {2.0F}},
            {"scores1", {1, 3}, {1.0F, 3.0F, 5.0F}}};
        static_cast<void>(model.InferTensors(MakeInputTuple(MakeCaseAInputs())));
        const infer::CTensorTuple outputs = model.InferTensors(MakeInputTuple(inputs));

        REQUIRE(outputs.getByName("scores")->descriptor.shape == std::vector<int64_t>{1, 1, 3});
        REQUIRE(ReadFloat32(*(outputs.getByName("scores"))) ==
                std::vector<float>{4.0F, 12.0F, 0.0F});
        REQUIRE(ReadInt64(*(outputs.getByName("matches0"))) == std::vector<int64_t>{1});
        REQUIRE(ReadFloat32(*(outputs.getByName("matching_scores0"))) == std::vector<float>{12.0F});
    }

    SECTION("No keypoints in the first image give empty outputs that keep shape and dtype")
    {
        // Case Z: N = 0, M = 2, D = 2.
        const std::vector<infer::SFloatTensor> inputs{
            {"keypoints0", {1, 0, 2}, {}},   {"keypoints1", {1, 2, 2}, {1.0F, 1.0F, 0.0F, -1.0F}},
            {"descriptors0", {1, 2, 0}, {}}, {"descriptors1", {1, 2, 2}, {1.0F, 0.0F, 0.0F, 2.0F}},
            {"scores0", {1, 0}, {}},         {"scores1", {1, 2}, {1.0F, 4.0F}}};
        const infer::CTensorTuple outputs = model.InferTensors(MakeInputTuple(inputs));

        const infer::STensorBuffer& scores = *(outputs.getByName("scores"));
        const infer::STensorBuffer& matches = *(outputs.getByName("matches0"));
        const infer::STensorBuffer& matching_scores = *(outputs.getByName("matching_scores0"));
        REQUIRE(scores.descriptor.shape == std::vector<int64_t>{1, 0, 2});
        REQUIRE(matches.descriptor.dtype == infer::ETensorElementType::int64);
        REQUIRE(matches.descriptor.shape == std::vector<int64_t>{1, 0});
        REQUIRE(matching_scores.descriptor.shape == std::vector<int64_t>{1, 0});
        REQUIRE(ReadFloat32(scores).empty());
        REQUIRE(ReadInt64(matches).empty());
        REQUIRE(ReadFloat32(matching_scores).empty());
    }

    SECTION("The float helpers explain how to run a mixed-dtype model")
    {
        REQUIRE_THROWS_WITH(model.InferFloatTensors(MakeCaseAInputs()),
                            ContainsSubstring("Output 'matches0' is int64") &&
                                ContainsSubstring("Use InferTensors"));

        const infer::CTensorTuple outputs = model.InferTensors(MakeInputTuple(MakeCaseAInputs()));
        const std::shared_ptr<infer::STensorBuffer> matches = outputs.getByName("matches0");
        REQUIRE_THROWS_WITH(infer::GetTensorValues<float>(*matches),
                            ContainsSubstring("holds int64 values; requested float32"));
    }

    SECTION("Missing and wrongly typed inputs are rejected by name")
    {
        std::vector<infer::SFloatTensor> renamed = MakeCaseAInputs();
        renamed.front().name = "scores_typo";
        REQUIRE_THROWS_WITH(model.InferTensors(MakeInputTuple(renamed)),
                            ContainsSubstring("Missing input tensor: scores1"));

        std::vector<infer::SFloatTensor> float_inputs = MakeCaseAInputs();
        std::erase_if(float_inputs,
                      [](const infer::SFloatTensor& input) { return input.name == "scores0"; });
        infer::CTensorTuple wrong_dtype = MakeInputTuple(float_inputs);
        const std::vector<int64_t> integer_scores{1, 2, 0};
        wrong_dtype.append(std::make_shared<infer::STensorBuffer>(
            infer::MakeTensorBuffer<int64_t>("scores0", {1, 3}, integer_scores)));
        REQUIRE_THROWS_WITH(model.InferTensors(wrong_dtype),
                            ContainsSubstring("Input dtype mismatch for tensor: scores0"));
    }
}
