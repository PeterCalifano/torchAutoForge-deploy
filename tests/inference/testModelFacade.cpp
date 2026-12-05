/**
 * @file testModelFacade.cpp
 * @brief Target-owned model-role configuration and facade inference tests.
 */

#include <algorithm>
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>
#include <filesystem>
#include <inference/inference_config_parsing.h>
#include <inference/model_facade.h>
#include <memory>
#include <vector>

namespace
{
    namespace infer = ptafdeploy::inference;
    namespace fs = std::filesystem;
    using Catch::Matchers::ContainsSubstring;

    fs::path GetOrtFixturePath()
    {
        const fs::path test_source_path(__FILE__);
        return test_source_path.parent_path().parent_path() / "matlab" / "testSamples" /
               "tracedSampleModel.onnx";
    }

    fs::path GetModelConfigPath(const std::string& filename)
    {
        const fs::path test_source_path(__FILE__);
        return test_source_path.parent_path() / "model_configs" / filename;
    }

#if defined(PTAFDEPLOY_ENABLE_ORT)
    void RequireReferenceOutput(const std::vector<float>& values)
    {
        REQUIRE(values.size() == 2);
        REQUIRE(values[0] == Catch::Approx(1.686690331F).margin(1.0e-5F));
        REQUIRE(values[1] == Catch::Approx(4.697796822F).margin(1.0e-5F));
    }
#endif // PTAFDEPLOY_ENABLE_ORT

    bool ContainsRole(const std::vector<std::string>& roles, const std::string& role)
    {
        return std::find(roles.begin(), roles.end(), role) != roles.end();
    }
} // namespace

#if defined(PTAFDEPLOY_ENABLE_ORT)
TEST_CASE("CModelFacade_exposes_role_contract", "[inference][model_facade]")
{
    const std::string model_path = GetOrtFixturePath().string();
    infer::CModelFacade model(model_path, infer::EModelRole::centroiding);

    const infer::SModelContract contract = model.GetContract();
    REQUIRE(contract.artifact_path == model_path);
    REQUIRE(contract.role == infer::EModelRole::centroiding);
    REQUIRE(contract.preprocessing == "caller_supplied_tensors");
    REQUIRE(contract.postprocessing == "raw_model_outputs");
    REQUIRE(contract.inputs.size() == 1);
    REQUIRE(contract.outputs.size() == 1);
    REQUIRE(contract.inputs.front().name == "input");

    REQUIRE(model.GetRole() == "centroiding");
    REQUIRE(model.GetNumInputs() == 1);
    REQUIRE(model.GetNumOutputs() == 1);
    REQUIRE(model.GetInputInfo(0).shape[1] == 11);
    REQUIRE(model.GetOutputInfo(0).shape[1] == 2);
}
#endif // PTAFDEPLOY_ENABLE_ORT

#if defined(PTAFDEPLOY_ENABLE_ORT)
TEST_CASE("CModelFacade_runs_float_inference_for_role_models", "[inference][model_facade]")
{
    infer::SModelRoleConfig config{infer::EModelRole::object_detection, "image_tensor_nchw",
                                   "raw_detection_tensor"};
    infer::CModelFacade model(GetOrtFixturePath().string(), config);

    REQUIRE(model.GetRole() == "object_detection");
    REQUIRE(model.GetPreprocessing() == "image_tensor_nchw");
    REQUIRE(model.GetPostprocessing() == "raw_detection_tensor");

    const std::vector<float> input_values{1.0F, 2.0F, 3.0F, 4.0F,  5.0F, 6.0F,
                                          7.0F, 8.0F, 9.0F, 10.0F, 11.0F};
    RequireReferenceOutput(model.InferSingleFloatInput(input_values, {1, 11}));
}
#endif // PTAFDEPLOY_ENABLE_ORT

#if defined(PTAFDEPLOY_ENABLE_ORT)
TEST_CASE("CModelFacade_runs_tensor_tuple_inference", "[inference][model_facade][tuple]")
{
    infer::SRuntimeConfig runtime;
    runtime.UseCpuOnly();
    infer::CModelFacade model;
    model.LoadModelWithRoleAndRuntimeConfig(GetOrtFixturePath().string(),
                                            infer::EModelRole::centroiding, runtime);
    infer::CInferenceManager manager;
    manager.LoadModelWithRuntimeConfig(GetOrtFixturePath().string(), runtime);

    const infer::SFloatTensor input{"input", {1, 11}, {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11}};
    infer::CTensorTuple inputs;
    inputs.append(input);

    SECTION("Facade and manager return the reference output as a float32 tuple")
    {
        for (const infer::CTensorTuple& outputs :
             {model.InferTensors(inputs), manager.InferTensors(inputs)})
        {
            REQUIRE(outputs.size() == 1U);
            const std::shared_ptr<infer::STensorBuffer> output = outputs.get(0);
            REQUIRE(output->descriptor.dtype == infer::ETensorElementType::float32);
            REQUIRE(output->descriptor.shape == std::vector<int64_t>{1, 2});
            RequireReferenceOutput(infer::MakeFloatTensor(*output).values);
        }
    }

    SECTION("The facade runs host tensor views")
    {
        const std::vector<infer::STensorBuffer> outputs =
            model.Infer({infer::MakeTensorView(input)});
        REQUIRE(outputs.size() == 1U);
        RequireReferenceOutput(infer::MakeFloatTensor(outputs.front()).values);
    }

    SECTION("A tuple input with the wrong dtype is rejected by name")
    {
        const std::vector<int64_t> values(11, 1);
        infer::CTensorTuple wrong_dtype;
        wrong_dtype.append(std::make_shared<infer::STensorBuffer>(
            infer::MakeTensorBuffer<int64_t>("input", {1, 11}, values)));
        REQUIRE_THROWS_WITH(model.InferTensors(wrong_dtype),
                            ContainsSubstring("Input dtype mismatch for tensor: input"));
    }
}
#endif // PTAFDEPLOY_ENABLE_ORT

TEST_CASE("CModelFacade_validates_roles_and_loaded_state", "[inference][model_facade]")
{
    SECTION("Recognized roles include executable and reserved contract names")
    {
        const std::vector<std::string> roles = infer::CModelFacade::GetRecognizedRoles();
        REQUIRE(ContainsRole(roles, "raw_tensor"));
        REQUIRE(ContainsRole(roles, "centroiding"));
        REQUIRE(ContainsRole(roles, "object_detection"));
        REQUIRE(ContainsRole(roles, "feature_matching"));
        REQUIRE(ContainsRole(roles, "tracking"));
        REQUIRE(ContainsRole(roles, "optical_flow"));
    }

    SECTION("Runtime config uses enums and rejects impossible device ids")
    {
        infer::SRuntimeConfig runtime_config;
        runtime_config.backend = infer::EInferenceBackend::onnxruntime;
        runtime_config.artifact = infer::EModelArtifact::onnx;
        runtime_config.execution_target_priority = {infer::EExecutionTarget::cpu};
        runtime_config.device_id = -1;

        infer::CModelFacade model;
        REQUIRE_THROWS_WITH(model.LoadModelWithRoleAndRuntimeConfig(GetOrtFixturePath().string(),
                                                                    infer::EModelRole::centroiding,
                                                                    runtime_config),
                            ContainsSubstring("device_id"));
    }

    SECTION("Unloaded model reports clear error")
    {
        infer::CModelFacade model;
        REQUIRE_THROWS_WITH(model.GetContract(), ContainsSubstring("No model has been loaded"));
        REQUIRE_THROWS_WITH(model.InferSingleFloatInput({}, {0}),
                            ContainsSubstring("No model has been loaded"));
        REQUIRE_THROWS_WITH(model.InferTensors(infer::CTensorTuple{}),
                            ContainsSubstring("No model has been loaded"));
        REQUIRE_THROWS_WITH(model.Infer({}), ContainsSubstring("No model has been loaded"));
    }
}

#if defined(PTAFDEPLOY_ENABLE_ORT)
TEST_CASE("CModelFacade_loads_role_configs", "[inference][model_facade]")
{
    SECTION("Centroiding config loads model and runs fixture inference")
    {
        infer::CModelFacade model;
        model.LoadModelConfig(GetModelConfigPath("centroiding_fixture.ptafmodel").string());

        const infer::SModelContract contract = model.GetContract();
        REQUIRE(contract.role == infer::EModelRole::centroiding);
        REQUIRE(contract.preprocessing == "caller_supplied_tensors");
        REQUIRE(contract.postprocessing == "centroid_xy_float32");
        REQUIRE(contract.runtime.backend == infer::EInferenceBackend::onnxruntime);
        REQUIRE(contract.runtime.execution_target_priority ==
                std::vector<infer::EExecutionTarget>{infer::EExecutionTarget::cpu});
        REQUIRE(contract.backend_detail.find("applied_ort_providers=cpu") != std::string::npos);
        REQUIRE(contract.config_path.find("centroiding_fixture.ptafmodel") != std::string::npos);
        REQUIRE(contract.artifact_path.find("tracedSampleModel.onnx") != std::string::npos);

        const std::vector<float> input_values{1.0F, 2.0F, 3.0F, 4.0F,  5.0F, 6.0F,
                                              7.0F, 8.0F, 9.0F, 10.0F, 11.0F};
        RequireReferenceOutput(model.InferSingleFloatInput(input_values, {1, 11}));
    }

    SECTION("Object-detection config dispatches through same facade without ORT specialization")
    {
        infer::CModelFacade model;
        model.LoadModelConfig(GetModelConfigPath("object_detection_fixture.ptafmodel").string());

        REQUIRE(model.GetRole() == "object_detection");
        REQUIRE(model.GetPreprocessing() == "caller_supplied_tensors");
        REQUIRE(model.GetPostprocessing() == "raw_detection_tensor");
        REQUIRE(model.GetNumInputs() == 1);
        REQUIRE(model.GetNumOutputs() == 1);
    }

    SECTION("Bad config keys are rejected")
    {
        infer::CModelFacade model;
        REQUIRE_THROWS_WITH(
            model.LoadModelConfig(GetModelConfigPath("bad_unknown_key.ptafmodel").string()),
            ContainsSubstring("additionalProperties"));
    }

    SECTION("Bad enum-like config values are rejected before model load")
    {
        infer::CModelFacade model;
        REQUIRE_THROWS_WITH(
            model.LoadModelConfig(GetModelConfigPath("bad_execution_target.ptafmodel").string()),
            ContainsSubstring("execution_target_priority"));
    }

    SECTION("Bad scalar runtime values are rejected before model load")
    {
        infer::CModelFacade model;
        REQUIRE_THROWS_WITH(
            model.LoadModelConfig(GetModelConfigPath("bad_negative_device.ptafmodel").string()),
            ContainsSubstring("device_id"));
        REQUIRE_THROWS_WITH(
            model.LoadModelConfig(GetModelConfigPath("bad_negative_threads.ptafmodel").string()),
            ContainsSubstring("intra_op_num_threads"));
        REQUIRE_THROWS_WITH(
            model.LoadModelConfig(
                GetModelConfigPath("bad_negative_tensorrt_profile.ptafmodel").string()),
            ContainsSubstring("tensorrt_optimization_profile_index"));
        REQUIRE_THROWS_WITH(model.LoadModelConfig(
                                GetModelConfigPath("bad_negative_tensorrt_dla.ptafmodel").string()),
                            ContainsSubstring("tensorrt_dla_core"));
    }

    SECTION("Bad direct runtime thread values are rejected before backend load")
    {
        infer::SRuntimeConfig runtime_config;
        runtime_config.intra_op_num_threads = -1;

        infer::CModelFacade model;
        REQUIRE_THROWS_WITH(
            model.LoadModelWithRuntimeConfig(GetOrtFixturePath().string(), runtime_config),
            ContainsSubstring("thread counts"));

        runtime_config.intra_op_num_threads = 1;
        runtime_config.tensorrt_optimization_profile_index = -1;
        REQUIRE_THROWS_WITH(
            model.LoadModelWithRuntimeConfig(GetOrtFixturePath().string(), runtime_config),
            ContainsSubstring("TensorRT optimization profile"));
    }

    SECTION("TensorRT profile selection remains validated value config even when another backend "
            "is used")
    {
        infer::CModelFacade model;
        model.LoadModelConfig(
            GetModelConfigPath("runtime_tensorrt_options_fixture.ptafmodel").string());

        const infer::SModelContract contract = model.GetContract();
        REQUIRE(contract.runtime.tensorrt_optimization_profile_index == 2);
    }

    SECTION("Manifest schema version is required and validated")
    {
        infer::CModelFacade model;
        REQUIRE_THROWS_WITH(
            model.LoadModelConfig(GetModelConfigPath("bad_missing_schema.ptafmodel").string()),
            ContainsSubstring("schema_version"));
        REQUIRE_THROWS_WITH(
            model.LoadModelConfig(GetModelConfigPath("bad_schema_version.ptafmodel").string()),
            ContainsSubstring("schema_version"));
    }
}
#endif // PTAFDEPLOY_ENABLE_ORT

TEST_CASE("Model runtime policy can be read before loading", "[inference][model_facade]")
{
    const auto runtime = infer::ReadPtafModelRuntimeConfig(
        GetModelConfigPath("cpu_tree_centroid.ptafmodel").string());
    REQUIRE(runtime.execution_target_priority ==
            std::vector<infer::EExecutionTarget>{infer::EExecutionTarget::cpu});
    REQUIRE_FALSE(runtime.allow_fallback);
    REQUIRE(runtime.backend == infer::EInferenceBackend::onnxruntime);
    REQUIRE(runtime.artifact == infer::EModelArtifact::onnx);
    REQUIRE(runtime.intra_op_num_threads == 2);
    REQUIRE(runtime.inter_op_num_threads == 3);
    REQUIRE(runtime.log_id == "manifest_runtime_policy");
}

TEST_CASE("Manifest validation rejects ambiguous JSON without loading a model",
          "[inference][model_facade]")
{
    const std::string valid_json =
        R"({"schema_version":1,"artifact_path":"absent.onnx","task":"raw_tensor"})";
    REQUIRE_NOTHROW(infer::ValidatePtafModelJson(valid_json, "model.ptafmodel"));

    SECTION("Raw NUL cannot hide trailing input")
    {
        REQUIRE_THROWS_WITH(
            infer::ValidatePtafModelJson(valid_json + '\0' + "trailing", "model.ptafmodel"),
            ContainsSubstring("raw NUL at byte"));
    }

    SECTION("Duplicate properties have no first-value or last-value semantics")
    {
        REQUIRE_THROWS_WITH(infer::ValidatePtafModelJson(
            R"({"schema_version":1,"artifact_path":"a.onnx","task":"raw_tensor","task":"custom"})",
            "model.ptafmodel"), ContainsSubstring("duplicate property /task"));
    }

    SECTION("Decoded NUL cannot truncate an artifact path")
    {
        REQUIRE_THROWS_WITH(infer::ValidatePtafModelJson(
            R"({"schema_version":1,"artifact_path":"a.onnx\u0000suffix","task":"raw_tensor"})",
            "model.ptafmodel"), ContainsSubstring("NUL in property /artifact_path"));
    }

    SECTION("Runtime integers are validated before native conversion")
    {
        for (const std::string value : {"0", "2147483647"})
        {
            REQUIRE_NOTHROW(infer::ValidatePtafModelJson(
                valid_json.substr(0, valid_json.size() - 1) + ",\"device_id\":" + value + "}",
                "model.ptafmodel"));
        }
        for (const std::string value : {"-1", "0.5", "2147483648"})
        {
            REQUIRE_THROWS_WITH(infer::ValidatePtafModelJson(
                valid_json.substr(0, valid_json.size() - 1) + ",\"device_id\":" + value + "}",
                "model.ptafmodel"), ContainsSubstring("device_id"));
        }
    }
}
