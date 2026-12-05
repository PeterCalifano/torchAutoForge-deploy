/**
 * @file testCInferenceManager_ORT.cpp
 * @brief Target-owned ONNX Runtime metadata, inference, and facade tests.
 */

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <catch2/matchers/catch_matchers_exception.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>
#include <algorithm>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <inference/inference_manager.h>
#include <inference/onnx_runtime/onnxruntime_inference_tools.hpp>
#include <map>
#include <string>
#include <vector>

namespace
{
    namespace infer = ptafdeploy::inference;
    namespace fs = std::filesystem;
    using Catch::Matchers::ContainsSubstring;
    using Catch::Matchers::Message;

    fs::path GetOrtFixturePath()
    {
        const fs::path test_source_path(__FILE__);
        return test_source_path.parent_path().parent_path() / "matlab" / "testSamples" /
               "tracedSampleModel.onnx";
    }

    infer::STensorDescriptor MakeConcreteInputDescriptor(const infer::STensorDescriptor& descriptor)
    {
        infer::STensorDescriptor concrete_descriptor = descriptor;
        for (int64_t& dim : concrete_descriptor.shape)
        {
            if (dim < 0)
            {
                dim = 1;
            }
        }

        return concrete_descriptor;
    }

    infer::STensorBuffer MakeSequentialInputBuffer(const infer::STensorDescriptor& model_input,
                                                   const std::string& name = {})
    {
        infer::STensorDescriptor descriptor = MakeConcreteInputDescriptor(model_input);
        descriptor.name = name;

        infer::STensorBuffer input_buffer = infer::MakeOwnedTensorBuffer(descriptor);
        auto* input_values = reinterpret_cast<float*>(input_buffer.storage.data());
        for (size_t i = 0; i < infer::ComputeElementCount(input_buffer.descriptor.shape); ++i)
        {
            input_values[i] = static_cast<float>(i + 1);
        }

        return input_buffer;
    }

    std::vector<float> ReadFloatOutput(const infer::STensorBuffer& output_buffer)
    {
        REQUIRE(output_buffer.storage.size() % sizeof(float) == 0U);

        std::vector<float> values(output_buffer.storage.size() / sizeof(float));
        if (!values.empty())
        {
            std::memcpy(values.data(), output_buffer.storage.data(), output_buffer.storage.size());
        }
        return values;
    }

    void RequireReferenceOutput(const infer::STensorBuffer& output_buffer)
    {
        const std::vector<float> values = ReadFloatOutput(output_buffer);
        REQUIRE(values.size() == 2);
        REQUIRE(values[0] == Catch::Approx(1.686690331F).margin(1.0e-5F));
        REQUIRE(values[1] == Catch::Approx(4.697796822F).margin(1.0e-5F));
    }
} // namespace

TEST_CASE("CInferenceManager_ORT_loads_model_metadata", "[inference][ort]")
{
    const fs::path model_path = GetOrtFixturePath();
    SECTION("File not found or incorrect extension")
    {
        const std::string invalid_model_path = "invalid_model.onnx";
        ptafdeploy::inference::onnxruntime::CInferenceManager_ORT inference_manager;
        REQUIRE_THROWS_AS(inference_manager.LoadModel(invalid_model_path), std::invalid_argument);

        const std::string invalid_extension_path = "CMakeLists.txt";
        REQUIRE_THROWS_AS(inference_manager.LoadModel(invalid_extension_path),
                          std::invalid_argument);
    }

    SECTION("Session setup populates model metadata")
    {
        ptafdeploy::inference::onnxruntime::CInferenceManager_ORT inference_manager(model_path);
        const auto& metadata = inference_manager.GetModelMetadata();

        REQUIRE(metadata.backend == infer::EInferenceBackend::onnxruntime);
        REQUIRE(metadata.inputs.size() == 1);
        REQUIRE(metadata.outputs.size() == 1);
        REQUIRE(metadata.inputs.front().name == "input");
        REQUIRE(metadata.inputs.front().dtype == infer::ETensorElementType::float32);
        REQUIRE(metadata.inputs.front().shape.size() == 2);
        REQUIRE(metadata.inputs.front().shape[0] < 0);
        REQUIRE(metadata.inputs.front().shape[1] == 11);
        REQUIRE(metadata.outputs.front().dtype == infer::ETensorElementType::float32);
        REQUIRE(metadata.outputs.front().shape.size() == 2);
        REQUIRE(metadata.outputs.front().shape[0] < 0);
        REQUIRE(metadata.outputs.front().shape[1] == 2);
    }
}

TEST_CASE("CInferenceManager_ORT_runs_inference", "[inference][ort]")
{
    infer::onnxruntime::CInferenceManager_ORT inference_manager(GetOrtFixturePath());
    const auto& metadata = inference_manager.GetModelMetadata();

    infer::STensorBuffer input_buffer = MakeSequentialInputBuffer(metadata.inputs.front());

    const std::vector<infer::STensorBuffer> outputs =
        inference_manager.Infer({input_buffer.AsView()});
    REQUIRE(outputs.size() == 1);
    REQUIRE(outputs.front().descriptor.shape == std::vector<int64_t>{1, 2});
    REQUIRE(outputs.front().descriptor.dtype == infer::ETensorElementType::float32);
    REQUIRE(outputs.front().bytes() == sizeof(float) * 2U);
    RequireReferenceOutput(outputs.front());
}

TEST_CASE("CInferenceManager_ORT_validates_input_contract", "[inference][ort]")
{
    infer::onnxruntime::CInferenceManager_ORT inference_manager(GetOrtFixturePath());
    const auto& metadata = inference_manager.GetModelMetadata();
    const infer::STensorDescriptor& model_input = metadata.inputs.front();

    SECTION("Named input mapping accepts model input name")
    {
        infer::STensorBuffer input_buffer =
            MakeSequentialInputBuffer(model_input, model_input.name);
        const std::vector<infer::STensorBuffer> outputs =
            inference_manager.Infer({input_buffer.AsView()});
        REQUIRE(outputs.size() == 1);
        RequireReferenceOutput(outputs.front());
    }

    SECTION("Mixed named and unnamed inputs are rejected before count mapping")
    {
        infer::STensorBuffer named_input = MakeSequentialInputBuffer(model_input, model_input.name);
        infer::STensorBuffer unnamed_input = MakeSequentialInputBuffer(model_input);
        REQUIRE_THROWS_WITH(inference_manager.Infer({named_input.AsView(), unnamed_input.AsView()}),
                            ContainsSubstring("Mixed named and unnamed"));
    }

    SECTION("Duplicate named inputs are rejected")
    {
        infer::STensorBuffer first_input = MakeSequentialInputBuffer(model_input, model_input.name);
        infer::STensorBuffer second_input =
            MakeSequentialInputBuffer(model_input, model_input.name);
        REQUIRE_THROWS_WITH(inference_manager.Infer({first_input.AsView(), second_input.AsView()}),
                            ContainsSubstring("Duplicate input tensor name"));
    }

    SECTION("Missing named input is rejected")
    {
        infer::STensorBuffer input_buffer =
            MakeSequentialInputBuffer(model_input, "not_the_model_input");
        REQUIRE_THROWS_WITH(inference_manager.Infer({input_buffer.AsView()}),
                            ContainsSubstring("Missing input tensor: input"));
    }

    SECTION("Dtype mismatch is rejected")
    {
        infer::STensorBuffer input_buffer = MakeSequentialInputBuffer(model_input);
        input_buffer.descriptor.dtype = infer::ETensorElementType::float64;
        REQUIRE_THROWS_WITH(inference_manager.Infer({input_buffer.AsView()}),
                            ContainsSubstring("Input dtype mismatch"));
    }

    SECTION("Shape mismatch is rejected")
    {
        infer::STensorBuffer input_buffer = MakeSequentialInputBuffer(model_input);
        input_buffer.descriptor.shape = {1, 10};
        input_buffer.storage.resize(infer::ComputeByteCount(input_buffer.descriptor));
        REQUIRE_THROWS_WITH(inference_manager.Infer({input_buffer.AsView()}),
                            ContainsSubstring("Input shape mismatch"));
    }

    SECTION("Byte-count mismatch is rejected")
    {
        infer::STensorBuffer input_buffer = MakeSequentialInputBuffer(model_input);
        infer::STensorView input_view = input_buffer.AsView();
        input_view.bytes -= sizeof(float);
        REQUIRE_THROWS_WITH(inference_manager.Infer({input_view}),
                            ContainsSubstring("Input byte count mismatch"));
    }

    SECTION("Null data is rejected for non-empty tensors")
    {
        infer::STensorBuffer input_buffer = MakeSequentialInputBuffer(model_input);
        infer::STensorView input_view = input_buffer.AsView();
        input_view.data = nullptr;
        REQUIRE_THROWS_WITH(inference_manager.Infer({input_view}),
                            ContainsSubstring("data pointer is null"));
    }

    SECTION("Non-host memory is rejected")
    {
        infer::STensorBuffer input_buffer = MakeSequentialInputBuffer(model_input);
        input_buffer.descriptor.location = infer::EMemoryLocation::device_cuda;
        REQUIRE_THROWS_WITH(inference_manager.Infer({input_buffer.AsView()}),
                            ContainsSubstring("Only host memory inputs"));
    }

    SECTION("Unloaded session is rejected")
    {
        infer::onnxruntime::CInferenceManager_ORT unloaded_manager;
        infer::STensorBuffer input_buffer = MakeSequentialInputBuffer(model_input);
        REQUIRE_THROWS_WITH(unloaded_manager.Infer({input_buffer.AsView()}),
                            ContainsSubstring("ONNX Runtime session has not been initialized"));
    }
}

TEST_CASE("CInferenceManager_facade_exposes_wrapper_safe_float_inference",
          "[inference][facade][ort]")
{
    infer::CInferenceManager inference_manager(GetOrtFixturePath().string());

    REQUIRE(inference_manager.GetNumInputs() == 1);
    REQUIRE(inference_manager.GetNumOutputs() == 1);

    const infer::STensorInfo input_info = inference_manager.GetInputInfo(0);
    REQUIRE(input_info.name == "input");
    REQUIRE(input_info.dtype == "float32");
    REQUIRE(input_info.shape.size() == 2);
    REQUIRE(input_info.shape[1] == 11);

    const std::vector<float> input_values{1.0F, 2.0F, 3.0F, 4.0F,  5.0F, 6.0F,
                                          7.0F, 8.0F, 9.0F, 10.0F, 11.0F};
    const std::vector<float> output_values =
        inference_manager.InferSingleFloatInput(input_values, std::vector<int64_t>{1, 11});

    REQUIRE(output_values.size() == 2);
    REQUIRE(output_values[0] == Catch::Approx(1.686690331F).margin(1.0e-5F));
    REQUIRE(output_values[1] == Catch::Approx(4.697796822F).margin(1.0e-5F));
}

TEST_CASE("CInferenceManager_single_float_helpers_return_reference_and_reject_short_values",
          "[inference][facade][ort]")
{
    infer::SInferenceOptions options;
    options.execution_target_priority = {infer::EExecutionTarget::cpu};
    options.allow_fallback = false;
    const infer::CInferenceManager inference_manager(GetOrtFixturePath(), options);
    const std::vector<float> input_values{1.0F, 2.0F, 3.0F, 4.0F,  5.0F, 6.0F,
                                          7.0F, 8.0F, 9.0F, 10.0F, 11.0F};

    SECTION("Both helpers return the reference output")
    {
        const infer::SFloatTensor output =
            inference_manager.InferSingleFloatTensor({"input", {1, 11}, input_values});
        REQUIRE(output.name == "output");
        REQUIRE(output.shape == std::vector<int64_t>{1, 2});
        REQUIRE(output.values.size() == 2);
        REQUIRE(output.values[0] == Catch::Approx(1.686690331F).margin(1.0e-5F));
        REQUIRE(output.values[1] == Catch::Approx(4.697796822F).margin(1.0e-5F));
        REQUIRE(inference_manager.InferSingleFloatInput(input_values, {1, 11}) == output.values);
    }

    SECTION("Values that do not fill the shape are rejected by the backend")
    {
        const std::vector<float> short_values(input_values.begin(), input_values.end() - 1);
        const auto byte_count_mismatch = Message("Input byte count mismatch for tensor: input");
        REQUIRE_THROWS_MATCHES(inference_manager.InferSingleFloatInput(short_values, {1, 11}),
                               std::invalid_argument, byte_count_mismatch);
        REQUIRE_THROWS_MATCHES(
            inference_manager.InferSingleFloatTensor({"input", {1, 11}, short_values}),
            std::invalid_argument, byte_count_mismatch);
    }
}

TEST_CASE("CInferenceManager_single_float_helpers_require_a_loaded_single_output_model",
          "[inference][facade][ort]")
{
    SECTION("An unloaded manager is rejected")
    {
        const infer::CInferenceManager unloaded_manager;
        const std::vector<float> values(11, 0.0F);
        const auto unloaded = Message("No inference backend has been loaded.");
        REQUIRE_THROWS_MATCHES(unloaded_manager.InferSingleFloatInput(values, {1, 11}),
                               std::runtime_error, unloaded);
        REQUIRE_THROWS_MATCHES(unloaded_manager.InferSingleFloatTensor({"input", {1, 11}, values}),
                               std::runtime_error, unloaded);
    }

    SECTION("A model with two outputs is rejected")
    {
        infer::SInferenceOptions options;
        options.execution_target_priority = {infer::EExecutionTarget::cpu};
        options.allow_fallback = false;
        const infer::CInferenceManager manager(
            fs::path(__FILE__).parent_path() / "test_data" / "one_input_two_outputs.onnx", options);
        REQUIRE(manager.GetNumInputs() == 1);
        REQUIRE(manager.GetNumOutputs() == 2);

        const auto not_single_output = Message("Expected exactly one model output tensor.");
        REQUIRE_THROWS_MATCHES(manager.InferSingleFloatInput({1.0F, 2.0F}, {1, 2}),
                               std::runtime_error, not_single_output);
        REQUIRE_THROWS_MATCHES(manager.InferSingleFloatTensor({"x", {1, 2}, {1.0F, 2.0F}}),
                               std::runtime_error, not_single_output);
    }
}

TEST_CASE("CInferenceManager_ORT_refuses_sequence_output_on_reload", "[inference][ort]")
{
    const auto model_path = fs::path(__FILE__).parent_path() / "test_data" / "sequence_output.onnx";
    infer::SInferenceOptions options;
    options.execution_target_priority = {infer::EExecutionTarget::cpu};
    options.allow_fallback = false;
    options.intra_op_num_threads = 1;
    options.inter_op_num_threads = 1;
    infer::onnxruntime::CInferenceManager_ORT manager(GetOrtFixturePath(), options);
    const auto input =
        MakeSequentialInputBuffer(manager.GetModelMetadata().inputs.front(), "input");

    REQUIRE_THROWS_WITH(manager.LoadModel(model_path, options),
                        "ONNX Runtime output 'items': only dense tensors are supported");
    const auto outputs = manager.Infer({input.AsView()});
    REQUIRE(outputs.size() == 1);
    RequireReferenceOutput(outputs.front());
}

TEST_CASE("CInferenceManager_ORT_preserves_state_after_failed_reload", "[inference][ort]")
{
    infer::SInferenceOptions options;
    options.execution_target_priority = {infer::EExecutionTarget::cpu};
    options.allow_fallback = false;
    infer::onnxruntime::CInferenceManager_ORT manager(GetOrtFixturePath(), options);
    const auto original_metadata = manager.GetModelMetadata();
    auto input = MakeSequentialInputBuffer(original_metadata.inputs.front());

    const fs::path corrupt_model = fs::temp_directory_path() /
        ("ptaf-corrupt-reload-" + std::to_string(
            std::chrono::steady_clock::now().time_since_epoch().count()) + ".onnx");
    {
        std::ofstream stream(corrupt_model);
        stream << "This is not an ONNX model";
        REQUIRE(stream.good());
    }

    // Exercise both direct session failure and the explicit retry path.
    options.log_id = "failed-reload";
    options.allow_fallback = GENERATE(false, true);
    REQUIRE_THROWS(manager.LoadModel(corrupt_model, options));
    fs::remove(corrupt_model);

    const auto& metadata = manager.GetModelMetadata();
    REQUIRE(metadata.backend_detail == original_metadata.backend_detail);
    REQUIRE(metadata.inputs.size() == original_metadata.inputs.size());
    REQUIRE(metadata.inputs.front().name == original_metadata.inputs.front().name);
    REQUIRE(metadata.outputs.size() == original_metadata.outputs.size());
    RequireReferenceOutput(manager.Infer({input.AsView()}).front());

    // A later successful reload must still replace the preserved state normally.
    manager.LoadModel(GetOrtFixturePath(), options);
    RequireReferenceOutput(manager.Infer({input.AsView()}).front());
}

TEST_CASE("CInferenceManager_ORT_enforces_accelerator_only_node_placement", "[inference][ort]")
{
    const fs::path model_path = fs::path(__FILE__).parent_path() /
        "test_data" / "cpu_tree_centroid.onnx";
    infer::SInferenceOptions options;
    options.execution_target_priority = {infer::EExecutionTarget::cpu};
    options.allow_fallback = false;
    infer::onnxruntime::CInferenceManager_ORT manager(model_path, options);
    auto input = MakeSequentialInputBuffer(manager.GetModelMetadata().inputs.front());
    REQUIRE(ReadFloatOutput(manager.Infer({input.AsView()}).front()) ==
            std::vector<float>{0.25F, 0.75F});

    if (!manager.IsExecutionTargetAvailable(infer::EExecutionTarget::cuda))
    {
        SKIP("CUDA provider is required to exercise implicit CPU node placement");
    }

    // The single-leaf TreeEnsembleRegressor has float IO but only a CPU kernel.
    // Relaxed CUDA may execute it; strict CUDA must reject that implicit placement.
    options.execution_target_priority = {infer::EExecutionTarget::cuda};
    options.allow_fallback = true;
    REQUIRE_NOTHROW(manager.LoadModel(model_path, options));
    options.allow_fallback = false;
    REQUIRE_THROWS_WITH(manager.LoadModel(model_path, options),
                        ContainsSubstring("fallback to CPU EP has been explicitly disabled"));

    // Including CPU in the requested chain is an explicit execution choice.
    options.execution_target_priority.push_back(infer::EExecutionTarget::cpu);
    REQUIRE_NOTHROW(manager.LoadModel(model_path, options));
    REQUIRE(ReadFloatOutput(manager.Infer({input.AsView()}).front()) ==
            std::vector<float>{0.25F, 0.75F});
}

TEST_CASE("ORT TensorRT provider builds its engine once with a cache directory", "[inference][ort]")
{
    using CManager = infer::onnxruntime::CInferenceManager_ORT;
    if (!CManager::IsExecutionTargetAvailable(infer::EExecutionTarget::tensorrt))
    {
        SKIP("The ONNX Runtime TensorRT provider is required to build and cache an engine");
    }

    const fs::path cache_directory =
        fs::temp_directory_path() /
        ("ptaf-ort-trt-cache-" +
         std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    infer::SRuntimeConfig runtime;
    runtime.AddExecutionTarget(infer::EExecutionTarget::tensorrt);
    runtime.AddExecutionTarget(infer::EExecutionTarget::cuda);
    runtime.AddExecutionTarget(infer::EExecutionTarget::cpu);
    runtime.SetAllowFallback(false);
    runtime.SetDeviceId(0);
    runtime.SetOrtTensorRtEngineCachePath(cache_directory.string());

    const auto run_new_session = [&]()
    {
        infer::CInferenceManager manager;
        manager.LoadModelWithRuntimeConfig(GetOrtFixturePath().string(), runtime);
        auto input = MakeSequentialInputBuffer(manager.GetModelMetadata().inputs.front());
        RequireReferenceOutput(manager.Infer({input.AsView()}).front());
    };
    const auto list_engine_files = [&]()
    {
        std::map<std::string, fs::file_time_type> write_times;
        if (fs::is_directory(cache_directory))
        {
            for (const fs::directory_entry& entry : fs::directory_iterator(cache_directory))
            {
                if (entry.path().extension() == ".engine")
                {
                    write_times[entry.path().filename().string()] = entry.last_write_time();
                }
            }
        }
        return write_times;
    };

    run_new_session();
    const auto built_engines = list_engine_files();
    REQUIRE_FALSE(built_engines.empty());

    run_new_session();
    REQUIRE(list_engine_files() == built_engines);

    fs::remove_all(cache_directory);
}

TEST_CASE("ORT CUDA provider keeps the full float32 mantissa with TF32 turned off",
          "[inference][ort]")
{
    using CManager = infer::onnxruntime::CInferenceManager_ORT;
    if (!CManager::IsExecutionTargetAvailable(infer::EExecutionTarget::cuda))
    {
        SKIP("The ONNX Runtime CUDA provider is required to exercise TF32");
    }

    infer::SRuntimeConfig runtime;
    runtime.AddExecutionTarget(infer::EExecutionTarget::cuda);
    runtime.SetAllowFallback(false);
    runtime.SetDeviceId(0);
    runtime.SetOrtCudaDisableTf32(true);
    infer::CInferenceManager manager;
    const auto model_path = fs::path(__FILE__).parent_path() / "test_data" / "square_matmul.onnx";
    manager.LoadModelWithRuntimeConfig(model_path.string(), runtime);

    // Each element of the product sums 512 terms of (1 + 2^-12) * 1. Every partial sum fits
    // the float32 mantissa, so the result is exactly 512.125 in any summation order. TF32
    // rounds 1 + 2^-12 to 1 and returns 512.
    constexpr int64_t kSize = 512;
    const std::vector<float> left(kSize * kSize, 1.0F + 0x1p-12F);
    const std::vector<float> right(kSize * kSize, 1.0F);
    const auto make_view = [&](const char* name, const std::vector<float>& values)
    {
        return infer::STensorView{{name,
                                   infer::ETensorElementType::float32,
                                   {kSize, kSize},
                                   infer::EMemoryLocation::host},
                                  values.data(),
                                  values.size() * sizeof(float)};
    };

    const auto outputs = manager.Infer({make_view("left", left), make_view("right", right)});
    REQUIRE(outputs.size() == 1U);
    const std::vector<float> product = ReadFloatOutput(outputs.front());
    REQUIRE(product.size() == left.size());
    CAPTURE(product.front());
    REQUIRE(std::count(product.begin(), product.end(), 512.125F) ==
            static_cast<std::ptrdiff_t>(product.size()));
}
