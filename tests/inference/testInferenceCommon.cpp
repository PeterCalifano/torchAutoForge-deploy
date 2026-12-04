/**
 * @file testInferenceCommon.cpp
 * @brief Target-owned tensor, artifact, and optional TensorRT behavior tests.
 */

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>
#include <inference/inference_common.h>
#include <inference/inference_manager.h>
#include <inference/tensorrt/tensorrt_inference_engine.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <memory>
#include <numeric>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace
{
    namespace infer = ptafdeploy::inference;

    template <typename T>
    concept CanBorrowTensorBuffer = requires(T&& tensor) { std::forward<T>(tensor).AsView(); };

    template <typename T>
    concept CanBorrowFloatTensor =
        requires(T&& tensor) { infer::MakeTensorView(std::forward<T>(tensor)); };

    static_assert(CanBorrowTensorBuffer<const infer::STensorBuffer&>);
    static_assert(!CanBorrowTensorBuffer<infer::STensorBuffer>);
    static_assert(!CanBorrowTensorBuffer<const infer::STensorBuffer>);
    static_assert(CanBorrowFloatTensor<const infer::SFloatTensor&>);
    static_assert(!CanBorrowFloatTensor<infer::SFloatTensor>);
    static_assert(!CanBorrowFloatTensor<const infer::SFloatTensor>);
} // namespace

#if defined(PTAFDEPLOY_ENABLE_TENSORRT)
#include <cuda_runtime_api.h>
namespace
{
    [[nodiscard]] int GetTensorRtTestDevice()
    {
        const char* device_env = std::getenv("PTAFDEPLOY_TENSORRT_TEST_DEVICE");
        return device_env == nullptr ? 0 : std::atoi(device_env);
    }
} // namespace
#endif

TEST_CASE("inference_common_tensor_helpers", "[inference][common]")
{
    using namespace ptafdeploy::inference;

    SECTION("element type sizes are mapped correctly")
    {
        REQUIRE(GetTensorElementTypeSize(ETensorElementType::boolean) == 1);
        REQUIRE(GetTensorElementTypeSize(ETensorElementType::float16) == 2);
        REQUIRE(GetTensorElementTypeSize(ETensorElementType::float32) == 4);
        REQUIRE(GetTensorElementTypeSize(ETensorElementType::float64) == 8);
    }

    SECTION("dynamic shapes are detected")
    {
        REQUIRE(HasDynamicShape({1, -1, 8}));
        REQUIRE_FALSE(HasDynamicShape({1, 2, 8}));
    }

    SECTION("owned tensor buffers allocate the expected number of bytes")
    {
        STensorDescriptor descriptor{
            "input", ETensorElementType::float32, {1, 11}, EMemoryLocation::host};
        STensorBuffer buffer = MakeOwnedTensorBuffer(descriptor);
        REQUIRE(buffer.bytes() == 44);
        REQUIRE(buffer.descriptor.name == "input");
    }

    SECTION("element and byte counts reject overflow")
    {
        REQUIRE_THROWS_AS(ComputeElementCount({std::numeric_limits<int64_t>::max(), 3}),
                          std::overflow_error);

        STensorDescriptor descriptor{"too_large",
                                     ETensorElementType::float64,
                                     {std::numeric_limits<int64_t>::max() / 4, 8},
                                     EMemoryLocation::host};
        REQUIRE_THROWS_AS(ComputeByteCount(descriptor), std::overflow_error);
    }

    SECTION("runtime target presets use enum-backed execution choices")
    {
        SRuntimeConfig runtime_config;
        runtime_config.UseCudaWithCpuFallback();
        REQUIRE(runtime_config.allow_fallback);
        REQUIRE(runtime_config.execution_target_priority ==
                std::vector<EExecutionTarget>{EExecutionTarget::cuda, EExecutionTarget::cpu});

        runtime_config.UseCpuOnly();
        REQUIRE_FALSE(runtime_config.allow_fallback);
        REQUIRE(runtime_config.execution_target_priority ==
                std::vector<EExecutionTarget>{EExecutionTarget::cpu});
    }

    SECTION("runtime config rejects impossible scalar values")
    {
        SRuntimeConfig runtime_config;
        REQUIRE_THROWS_WITH(runtime_config.SetDeviceId(-1),
                            Catch::Matchers::ContainsSubstring("device_id"));
        REQUIRE_THROWS_WITH(runtime_config.SetThreadCounts(-1, 1),
                            Catch::Matchers::ContainsSubstring("thread counts"));
        REQUIRE_THROWS_WITH(runtime_config.SetThreadCounts(1, -1),
                            Catch::Matchers::ContainsSubstring("thread counts"));
        REQUIRE_THROWS_WITH(runtime_config.SetTensorRtOptimizationProfileIndex(-1),
                            Catch::Matchers::ContainsSubstring("TensorRT optimization profile"));

        runtime_config.SetTensorRtOptimizationProfileIndex(3);
        REQUIRE(runtime_config.GetTensorRtOptimizationProfileIndex() == 3);
    }

    SECTION("common tensor validation supports positional and named inputs")
    {
        const std::vector<STensorDescriptor> expected_inputs{
            {"image", ETensorElementType::float32, {1, 3}, EMemoryLocation::host},
            {"state", ETensorElementType::float32, {1, 2}, EMemoryLocation::host}};
        const std::vector<float> image_values{1.0F, 2.0F, 3.0F};
        const std::vector<float> state_values{4.0F, 5.0F};

        const std::vector<STensorView> positional_inputs{
            {{"", ETensorElementType::float32, {1, 3}, EMemoryLocation::host},
             image_values.data(),
             image_values.size() * sizeof(float)},
            {{"", ETensorElementType::float32, {1, 2}, EMemoryLocation::host},
             state_values.data(),
             state_values.size() * sizeof(float)}};
        REQUIRE(OrderInputViews(expected_inputs, positional_inputs)[0] == &positional_inputs[0]);

        const std::vector<STensorView> named_inputs{
            {{"state", ETensorElementType::float32, {1, 2}, EMemoryLocation::host},
             state_values.data(),
             state_values.size() * sizeof(float)},
            {{"image", ETensorElementType::float32, {1, 3}, EMemoryLocation::host},
             image_values.data(),
             image_values.size() * sizeof(float)}};
        const std::vector<const STensorView*> ordered_named_inputs =
            OrderInputViews(expected_inputs, named_inputs);
        REQUIRE(ordered_named_inputs[0] == &named_inputs[1]);
        REQUIRE(ordered_named_inputs[1] == &named_inputs[0]);
        REQUIRE_NOTHROW(
            ValidateHostTensorView(expected_inputs[0], *ordered_named_inputs[0], "test"));
    }
}

TEST_CASE("inference_common_typed_tensors", "[inference][common][typed]")
{
    using namespace ptafdeploy::inference;
    using Catch::Matchers::ContainsSubstring;

    SECTION("C++ element types map to their dtype tags")
    {
        STATIC_REQUIRE(GetTensorElementType<bool>() == ETensorElementType::boolean);
        STATIC_REQUIRE(GetTensorElementType<uint8_t>() == ETensorElementType::uint8);
        STATIC_REQUIRE(GetTensorElementType<int8_t>() == ETensorElementType::int8);
        STATIC_REQUIRE(GetTensorElementType<uint16_t>() == ETensorElementType::uint16);
        STATIC_REQUIRE(GetTensorElementType<int16_t>() == ETensorElementType::int16);
        STATIC_REQUIRE(GetTensorElementType<uint32_t>() == ETensorElementType::uint32);
        STATIC_REQUIRE(GetTensorElementType<int32_t>() == ETensorElementType::int32);
        STATIC_REQUIRE(GetTensorElementType<uint64_t>() == ETensorElementType::uint64);
        STATIC_REQUIRE(GetTensorElementType<int64_t>() == ETensorElementType::int64);
        STATIC_REQUIRE(GetTensorElementType<float>() == ETensorElementType::float32);
        STATIC_REQUIRE(GetTensorElementType<double>() == ETensorElementType::float64);
    }

    SECTION("Typed values round trip with their dtype and shape")
    {
        // 2^53 + 1 and 2^24 + 1 change if a value passes through double or float32.
        const std::vector<int64_t> int64_values{9007199254740993LL, -7, 0,
                                                std::numeric_limits<int64_t>::max()};
        const STensorBuffer int64_tensor =
            MakeTensorBuffer<int64_t>("matches0", {1, 4}, int64_values);
        REQUIRE(int64_tensor.descriptor.name == "matches0");
        REQUIRE(int64_tensor.descriptor.dtype == ETensorElementType::int64);
        REQUIRE(int64_tensor.descriptor.shape == std::vector<int64_t>{1, 4});
        REQUIRE(int64_tensor.descriptor.location == EMemoryLocation::host);
        REQUIRE(int64_tensor.bytes() == 4U * sizeof(int64_t));
        const std::span<const int64_t> int64_read = GetTensorValues<int64_t>(int64_tensor);
        REQUIRE(std::vector<int64_t>(int64_read.begin(), int64_read.end()) == int64_values);

        const std::vector<int32_t> int32_values{16777217, -1};
        const STensorBuffer int32_tensor = MakeTensorBuffer<int32_t>("ids", {2}, int32_values);
        const std::span<const int32_t> int32_read = GetTensorValues<int32_t>(int32_tensor);
        REQUIRE(std::vector<int32_t>(int32_read.begin(), int32_read.end()) == int32_values);

        const std::vector<uint8_t> uint8_values{0, 7, 255};
        const STensorBuffer uint8_tensor = MakeTensorBuffer<uint8_t>("mask", {3, 1}, uint8_values);
        const std::span<const uint8_t> uint8_read = GetTensorValues<uint8_t>(uint8_tensor);
        REQUIRE(std::vector<uint8_t>(uint8_read.begin(), uint8_read.end()) == uint8_values);

        const std::vector<float> float_values{1.5F, -2.25F};
        const STensorBuffer float_tensor = MakeTensorBuffer<float>("scores", {1, 2}, float_values);
        const std::span<const float> float_read = GetTensorValues<float>(float_tensor);
        REQUIRE(std::vector<float>(float_read.begin(), float_read.end()) == float_values);

        // The span borrows the tensor storage instead of copying it.
        REQUIRE(static_cast<const void*>(float_read.data()) == float_tensor.data());
    }

    SECTION("An empty tensor reads as an empty span")
    {
        const STensorBuffer empty = MakeTensorBuffer<float>("empty", {0, 3}, {});
        REQUIRE(empty.bytes() == 0U);
        REQUIRE(GetTensorValues<float>(empty).empty());
    }

    SECTION("Reads never convert between dtypes")
    {
        const std::vector<int64_t> values{1, 2};
        const STensorBuffer tensor = MakeTensorBuffer<int64_t>("matches0", {2}, values);
        REQUIRE_THROWS_WITH(GetTensorValues<float>(tensor),
                            ContainsSubstring("'matches0' holds int64 values; requested float32"));
        REQUIRE_THROWS_AS(GetTensorValues<int32_t>(tensor), std::invalid_argument);
        REQUIRE_THROWS_AS(GetTensorValues<double>(tensor), std::invalid_argument);
    }

    SECTION("Value counts and storage must match the shape")
    {
        const std::vector<float> three{1.0F, 2.0F, 3.0F};
        REQUIRE_THROWS_WITH(MakeTensorBuffer<float>("x", {2, 2}, three),
                            ContainsSubstring("'x' has 3 values; shape [2,2] needs 4"));
        REQUIRE_THROWS_WITH(MakeTensorBuffer<float>("", {3, 2}, three),
                            ContainsSubstring("<unnamed> has 3 values"));
        REQUIRE_THROWS_AS(MakeTensorBuffer<float>("x", {-1, 3}, three), std::invalid_argument);

        STensorBuffer truncated = MakeTensorBuffer<float>("x", {3}, three);
        truncated.storage.pop_back();
        REQUIRE_THROWS_WITH(GetTensorValues<float>(truncated),
                            ContainsSubstring("'x' stores 11 bytes; shape [3] needs 12"));
    }

    SECTION("Float tensors bridge to typed tensors")
    {
        const SFloatTensor float_tensor{"image", {1, 3}, {0.25F, 0.5F, 0.75F}};

        const STensorView view = MakeTensorView(float_tensor);
        REQUIRE(view.descriptor.name == "image");
        REQUIRE(view.descriptor.dtype == ETensorElementType::float32);
        REQUIRE(view.descriptor.shape == float_tensor.shape);
        REQUIRE(view.data == float_tensor.values.data());
        REQUIRE(view.bytes == 3U * sizeof(float));

        const STensorBuffer buffer = MakeTensorBuffer(float_tensor);
        REQUIRE(buffer.descriptor.dtype == ETensorElementType::float32);
        REQUIRE(buffer.data() != static_cast<const void*>(float_tensor.values.data()));
        const SFloatTensor round_trip = MakeFloatTensor(buffer);
        REQUIRE(round_trip.name == float_tensor.name);
        REQUIRE(round_trip.shape == float_tensor.shape);
        REQUIRE(round_trip.values == float_tensor.values);

        const std::vector<int64_t> indices{4};
        REQUIRE_THROWS_WITH(MakeFloatTensor(MakeTensorBuffer<int64_t>("matches0", {1}, indices)),
                            ContainsSubstring("holds int64 values; requested float32"));
        REQUIRE_THROWS_AS(MakeTensorBuffer(SFloatTensor{"bad", {2, 2}, {1.0F}}),
                          std::invalid_argument);
    }
}

TEST_CASE("CTensorTuple_shares_tensors_and_keeps_names_unique", "[inference][common][tuple]")
{
    using namespace ptafdeploy::inference;
    using Catch::Matchers::ContainsSubstring;

    const std::vector<float> keypoint_values{1.0F, 0.0F, 0.0F, 1.0F};
    const std::vector<int64_t> index_values{0, 1};
    auto keypoints = std::make_shared<STensorBuffer>(
        MakeTensorBuffer<float>("keypoints0", {1, 2, 2}, keypoint_values));
    auto indices = std::make_shared<STensorBuffer>(
        MakeTensorBuffer<int64_t>("matches0", {1, 2}, index_values));

    SECTION("append, get and getByName share the same tensor")
    {
        CTensorTuple tuple;
        tuple.append(keypoints);
        tuple.append(indices);

        REQUIRE(tuple.size() == 2U);
        REQUIRE(tuple.get(0).get() == keypoints.get());
        REQUIRE(tuple.get(1).get() == indices.get());
        REQUIRE(tuple.getByName("matches0").get() == indices.get());
        REQUIRE(tuple.names() == std::vector<std::string>{"keypoints0", "matches0"});
    }

    SECTION("contains holds exactly when getByName succeeds")
    {
        CTensorTuple tuple;
        tuple.append(keypoints);

        REQUIRE(tuple.contains("keypoints0"));
        REQUIRE_NOTHROW(tuple.getByName("keypoints0"));
        REQUIRE_FALSE(tuple.contains("missing"));
        REQUIRE_THROWS_WITH(tuple.getByName("missing"),
                            ContainsSubstring("no tensor named 'missing'"));
        REQUIRE_FALSE(tuple.contains(""));
        REQUIRE_THROWS_WITH(tuple.getByName(""), ContainsSubstring("non-empty name"));
    }

    SECTION("A duplicate non-empty name is rejected and leaves the tuple unchanged")
    {
        CTensorTuple tuple;
        tuple.append(keypoints);
        auto duplicate = std::make_shared<STensorBuffer>(*keypoints);

        REQUIRE_THROWS_WITH(tuple.append(duplicate),
                            ContainsSubstring("already holds a tensor named 'keypoints0'"));
        REQUIRE(tuple.size() == 1U);

        std::vector<STensorBuffer> outputs{*keypoints, *keypoints};
        REQUIRE_THROWS_AS(CTensorTuple(std::move(outputs)), std::invalid_argument);
    }

    SECTION("Several unnamed tensors keep their order")
    {
        const std::vector<float> one{1.0F};
        const std::vector<float> two{2.0F};
        CTensorTuple tuple;
        tuple.append(std::make_shared<STensorBuffer>(MakeTensorBuffer<float>("", {1}, one)));
        tuple.append(std::make_shared<STensorBuffer>(MakeTensorBuffer<float>("", {1}, two)));

        REQUIRE(tuple.size() == 2U);
        const std::shared_ptr<STensorBuffer> second_tensor = tuple.get(1);
        const std::span<const float> second = GetTensorValues<float>(*second_tensor);
        REQUIRE(std::vector<float>(second.begin(), second.end()) == two);
        REQUIRE(tuple.names() == std::vector<std::string>{"", ""});
        REQUIRE_FALSE(tuple.contains(""));
    }

    SECTION("Null tensors and out-of-range positions are rejected")
    {
        CTensorTuple tuple;
        REQUIRE_THROWS_WITH(tuple.append(std::shared_ptr<STensorBuffer>{}),
                            ContainsSubstring("null tensor"));
        tuple.append(keypoints);

        REQUIRE_THROWS_AS(tuple.get(1), std::out_of_range);
        REQUIRE_THROWS_WITH(tuple.get(std::numeric_limits<size_t>::max()),
                            ContainsSubstring("outside a tuple of 1 tensor(s)"));
    }

    SECTION("Appending a float tensor copies it as float32")
    {
        SFloatTensor prior{"prior_vector", {1, 3}, {0.1F, 0.2F, 0.3F}};
        CTensorTuple tuple;
        tuple.append(prior);
        prior.values[0] = 99.0F;

        const std::shared_ptr<STensorBuffer> stored = tuple.get(0);
        REQUIRE(stored->descriptor.dtype == ETensorElementType::float32);
        const std::span<const float> stored_values = GetTensorValues<float>(*stored);
        REQUIRE(std::vector<float>(stored_values.begin(), stored_values.end()) ==
                std::vector<float>{0.1F, 0.2F, 0.3F});
    }

    SECTION("Construction from owned tensors keeps order and moves storage")
    {
        std::vector<STensorBuffer> outputs{*keypoints, *indices};
        const void* keypoint_storage = outputs[0].data();
        const CTensorTuple tuple(std::move(outputs));

        REQUIRE(tuple.names() == std::vector<std::string>{"keypoints0", "matches0"});
        REQUIRE(tuple.get(0)->data() == keypoint_storage);
    }
}

TEST_CASE("inference_manager_detects_artifact_type", "[inference][facade]")
{
    using namespace ptafdeploy::inference;

    SECTION("Explicit backend and artifact selections must be compatible")
    {
        CInferenceManager manager;

        SInferenceOptions onnx_options;
        onnx_options.backend = EInferenceBackend::onnxruntime;
        onnx_options.artifact = EModelArtifact::tensorrt_engine;
        REQUIRE_THROWS_WITH(
            manager.LoadModel("fake.engine", onnx_options),
            Catch::Matchers::ContainsSubstring("incompatible backend and artifact"));

        SInferenceOptions tensorrt_options;
        tensorrt_options.backend = EInferenceBackend::tensorrt_engine;
        tensorrt_options.artifact = EModelArtifact::onnx;
        REQUIRE_THROWS_WITH(
            manager.LoadModel("fake.onnx", tensorrt_options),
            Catch::Matchers::ContainsSubstring("incompatible backend and artifact"));
    }

    SECTION("Explicit artifact selection must match the file extension")
    {
        CInferenceManager manager;
        SInferenceOptions options;
        options.artifact = EModelArtifact::onnx;

        REQUIRE_THROWS_WITH(
            manager.LoadModel("fake.engine", options),
            Catch::Matchers::ContainsSubstring("artifact selection does not match"));
    }

    SInferenceOptions options;
    options.backend = EInferenceBackend::tensorrt_engine;

    ptafdeploy::inference::CInferenceManager manager;
    REQUIRE_THROWS_WITH(manager.GetNumInputs(),
                        Catch::Matchers::ContainsSubstring("No inference backend has been loaded"));
    REQUIRE_THROWS_WITH(manager.Infer(std::vector<STensorView>{}),
                        Catch::Matchers::ContainsSubstring("No inference backend has been loaded"));
#if defined(PTAFDEPLOY_ENABLE_TENSORRT)
    REQUIRE_THROWS_WITH(manager.LoadModel("fake.engine", options),
                        Catch::Matchers::ContainsSubstring("Could not open TensorRT engine file"));
#else
    REQUIRE_THROWS_WITH(manager.LoadModel("fake.engine", options),
                        Catch::Matchers::ContainsSubstring("TensorRT standalone backend"));
#endif
}

TEST_CASE("tensorrt_backend_reports_clear_load_error", "[inference][tensorrt]")
{
    ptafdeploy::inference::tensorrt::CInferenceManager_TensorRT_Engine backend;
#if defined(PTAFDEPLOY_ENABLE_TENSORRT)
    REQUIRE_THROWS_WITH(backend.LoadModel("placeholder.engine"),
                        Catch::Matchers::ContainsSubstring("Could not open TensorRT engine file"));
#else
    REQUIRE_THROWS_WITH(backend.LoadModel("placeholder.engine"),
                        Catch::Matchers::ContainsSubstring("TensorRT standalone backend"));
#endif
}

#if defined(PTAFDEPLOY_ENABLE_TENSORRT)
TEST_CASE("tensorrt_backend_runs_engine_when_fixture_is_provided", "[inference][tensorrt]")
{
    using namespace ptafdeploy::inference;

    const char* engine_path = std::getenv("PTAFDEPLOY_TENSORRT_TEST_ENGINE");
    if (engine_path == nullptr || std::string{engine_path}.empty())
    {
        SUCCEED(
            "PTAFDEPLOY_TENSORRT_TEST_ENGINE is not set; optional engine inference is not run.");
        return;
    }

    SRuntimeConfig runtime_config;
    runtime_config.SetBackend(EInferenceBackend::tensorrt_engine);
    runtime_config.SetArtifact(EModelArtifact::tensorrt_engine);
    runtime_config.SetDeviceId(GetTensorRtTestDevice());
    runtime_config.ClearExecutionTargetPriority();
    runtime_config.AddExecutionTarget(EExecutionTarget::tensorrt);

    CInferenceManager manager;
    manager.LoadModelWithRuntimeConfig(engine_path, runtime_config);
    REQUIRE(manager.GetNumInputs() == 1);
    REQUIRE(manager.GetNumOutputs() == 1);
    REQUIRE_THAT(manager.GetBackendDetail(),
                 Catch::Matchers::ContainsSubstring("backend=tensorrt_engine"));

    const std::vector<float> values(11, 0.0F);
    const std::vector<float> outputs = manager.InferSingleFloatInput(values, {1, 11});
    REQUIRE(outputs.size() == 2);

    // The tuple path runs the same engine and returns the same float32 output.
    CTensorTuple inputs;
    inputs.append(std::make_shared<STensorBuffer>(MakeTensorBuffer<float>("", {1, 11}, values)));
    const CTensorTuple tuple_outputs = manager.InferTensors(inputs);
    REQUIRE(tuple_outputs.size() == 1U);
    const std::shared_ptr<STensorBuffer> tuple_output = tuple_outputs.get(0);
    const std::span<const float> tuple_values = GetTensorValues<float>(*tuple_output);
    REQUIRE(std::vector<float>(tuple_values.begin(), tuple_values.end()) == outputs);
}
#endif

#if defined(PTAFDEPLOY_ENABLE_TENSORRT)
TEST_CASE("TensorRT target selection respects strict priority", "[inference][tensorrt]")
{
    using namespace ptafdeploy::inference;
    tensorrt::CInferenceManager_TensorRT_Engine backend;
    SInferenceOptions options;
    options.allow_fallback = false;
    options.execution_target_priority = {EExecutionTarget::cpu, EExecutionTarget::cuda};
    REQUIRE_THROWS_WITH(backend.LoadModel("absent.engine", options),
                        Catch::Matchers::ContainsSubstring("first target"));
    options.allow_fallback = true;
    options.execution_target_priority = {EExecutionTarget::cpu};
    REQUIRE_THROWS_WITH(backend.LoadModel("absent.engine", options),
                        Catch::Matchers::ContainsSubstring("CPU-only"));
}

TEST_CASE("TensorRT failed replacement preserves usable state", "[inference][tensorrt]")
{
    using namespace ptafdeploy::inference;
    const char* fixture = std::getenv("PTAFDEPLOY_TENSORRT_TEST_ENGINE");
    if (fixture == nullptr || std::string(fixture).empty())
        SKIP("Set PTAFDEPLOY_TENSORRT_TEST_ENGINE to a compatible engine");

    SInferenceOptions options;
    options.device_id = GetTensorRtTestDevice();
    options.allow_fallback = false;
    options.execution_target_priority = {EExecutionTarget::cuda};
    tensorrt::CInferenceManager_TensorRT_Engine backend;
    int caller_device = -1;
    REQUIRE(cudaGetDevice(&caller_device) == cudaSuccess);
    backend.LoadModel(fixture, options);
    int current_device = -1;
    REQUIRE(cudaGetDevice(&current_device) == cudaSuccess);
    REQUIRE(current_device == caller_device);
    const auto metadata = backend.GetModelMetadata();
    REQUIRE(metadata.inputs.size() == 1);
    auto descriptor = metadata.inputs.front();
    descriptor.shape = {1, 11}; // Same traced fixture contract as the existing engine smoke.
    std::vector<float> values(11, 0.0F);
    const std::vector<STensorView> inputs{
        {descriptor, values.data(), values.size() * sizeof(float)}};
    const auto reference = backend.Infer(inputs);

    const auto corrupt_path =
        std::filesystem::temp_directory_path() /
        ("ptaf-corrupt-" +
         std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + ".engine");
    struct SFileCleanup
    {
        std::filesystem::path path;
        ~SFileCleanup()
        {
            std::error_code error;
            std::filesystem::remove(path, error);
        }
    } cleanup{corrupt_path};
    {
        std::ofstream file;
        file.exceptions(std::ios::badbit | std::ios::failbit);
        file.open(corrupt_path);
        file << "invalid engine";
        file.close();
    }

    enum class EReloadFailure
    {
        missing_file,
        corrupt_engine,
        invalid_profile,
        rejected_targets
    };
    for (const auto failure : {EReloadFailure::missing_file, EReloadFailure::corrupt_engine,
                               EReloadFailure::invalid_profile, EReloadFailure::rejected_targets})
    {
        auto rejected_options = options;
        std::filesystem::path rejected_path = fixture;
        if (failure == EReloadFailure::missing_file)
            rejected_path = corrupt_path.string() + ".missing";
        if (failure == EReloadFailure::corrupt_engine)
            rejected_path = corrupt_path;
        if (failure == EReloadFailure::invalid_profile)
            rejected_options.tensorrt_optimization_profile_index = 999;
        if (failure == EReloadFailure::rejected_targets)
            rejected_options.execution_target_priority = {EExecutionTarget::cpu,
                                                          EExecutionTarget::cuda};
        REQUIRE_THROWS(backend.LoadModel(rejected_path, rejected_options));
        REQUIRE(cudaGetDevice(&current_device) == cudaSuccess);
        REQUIRE(current_device == caller_device);
        REQUIRE(backend.GetModelMetadata().backend_detail == metadata.backend_detail);
        REQUIRE(backend.GetModelMetadata().inputs.front().name == metadata.inputs.front().name);
        const auto result = backend.Infer(inputs);
        REQUIRE(cudaGetDevice(&current_device) == cudaSuccess);
        REQUIRE(current_device == caller_device);
        REQUIRE(result.size() == reference.size());
        for (size_t index = 0; index < result.size(); ++index)
        {
            REQUIRE(result[index].descriptor.shape == reference[index].descriptor.shape);
            REQUIRE(result[index].bytes() == reference[index].bytes());
            REQUIRE(std::memcmp(result[index].data(), reference[index].data(),
                                result[index].bytes()) == 0);
        }
    }

    options.allow_fallback = true;
    options.execution_target_priority = {EExecutionTarget::cpu, EExecutionTarget::cuda};
    REQUIRE_NOTHROW(backend.LoadModel(fixture, options));
    REQUIRE_THAT(backend.GetModelMetadata().backend_detail,
                 Catch::Matchers::ContainsSubstring("selected_target=cuda;skipped_target_count=1"));
    REQUIRE_NOTHROW(backend.Infer(inputs));
    options.allow_fallback = false;
    options.execution_target_priority = {EExecutionTarget::tensorrt};
    REQUIRE_NOTHROW(backend.LoadModel(fixture, options));
    REQUIRE_NOTHROW(backend.Infer(inputs));
    options.execution_target_priority.clear();
    REQUIRE_NOTHROW(backend.LoadModel(fixture, options));
    REQUIRE_NOTHROW(backend.Infer(inputs));
}

namespace
{
    namespace infer = ptafdeploy::inference;

    // trtexec recipe for the dynamic-batch engine of the batch tests (profile 1/1/4, FP32
    // without TF32); README.md documents the same command.
    constexpr const char* kDynamicEngineRecipe =
        "trtexec --onnx=tests/matlab/testSamples/tracedSampleModel.onnx "
        "--minShapes=input:1x11 --optShapes=input:1x11 --maxShapes=input:4x11 --noTF32 "
        "--saveEngine=tracedSampleModel_dynamic.engine --skipInference";

    // Absolute bound for FP32 engines built without TF32 against the ORT reference.
    constexpr float kReferenceMargin = 1.0e-4F;

    [[nodiscard]] std::vector<float> MakeSequentialRow()
    {
        std::vector<float> row(11);
        std::iota(row.begin(), row.end(), 1.0F);
        return row;
    }

    // tracedSampleModel.onnx maps MakeSequentialRow() to this row in the ORT reference tests.
    void RequireReferenceRow(const std::span<const float> row)
    {
        REQUIRE(row.size() == 2U);
        REQUIRE(row[0] == Catch::Approx(1.686690331F).margin(kReferenceMargin));
        REQUIRE(row[1] == Catch::Approx(4.697796822F).margin(kReferenceMargin));
    }

    /**
     * @brief Run rows of 11 features and check the per-call contract.
     * @return Row-major [rows, 2] output values.
     */
    [[nodiscard]] std::vector<float>
    InferRows(const infer::tensorrt::CInferenceManager_TensorRT_Engine& backend,
              const std::vector<float>& values)
    {
        infer::STensorDescriptor descriptor = backend.GetModelMetadata().inputs.front();
        descriptor.shape = {static_cast<int64_t>(values.size() / 11U), 11};
        const std::vector<infer::STensorView> inputs{
            {descriptor, values.data(), values.size() * sizeof(float)}};
        int caller_device = -1;
        REQUIRE(cudaGetDevice(&caller_device) == cudaSuccess);

        const auto outputs = backend.Infer(inputs);
        int current_device = -1;
        REQUIRE(cudaGetDevice(&current_device) == cudaSuccess);
        REQUIRE(current_device == caller_device);
        REQUIRE(outputs.size() == 1U);
        REQUIRE(outputs.front().descriptor.shape == std::vector<int64_t>{descriptor.shape[0], 2});
        const std::span<const float> output_values = infer::GetTensorValues<float>(outputs.front());
        return std::vector<float>(output_values.begin(), output_values.end());
    }

    /**
     * @brief Load PTAFDEPLOY_TENSORRT_TEST_ENGINE for a batch test, or skip the test with the
     *        recipe when the variable is unset or the engine's input batch is static.
     */
    [[nodiscard]] std::unique_ptr<infer::tensorrt::CInferenceManager_TensorRT_Engine>
    LoadDynamicBatchEngine()
    {
        const char* fixture = std::getenv("PTAFDEPLOY_TENSORRT_TEST_ENGINE");
        if (fixture == nullptr || std::string(fixture).empty())
        {
            SKIP("Set PTAFDEPLOY_TENSORRT_TEST_ENGINE to a dynamic-batch engine built with: "
                 << kDynamicEngineRecipe);
        }

        infer::SInferenceOptions options;
        options.device_id = GetTensorRtTestDevice();
        auto backend =
            std::make_unique<infer::tensorrt::CInferenceManager_TensorRT_Engine>(fixture, options);
        if (backend->GetModelMetadata().inputs.front().shape.front() >= 0)
        {
            SKIP("PTAFDEPLOY_TENSORRT_TEST_ENGINE has a static input batch; build a dynamic-batch "
                 "engine with: "
                 << kDynamicEngineRecipe);
        }
        return backend;
    }
} // namespace

TEST_CASE("TensorRT repeated calls keep the ONNX reference after a rejected call",
          "[inference][tensorrt]")
{
    using namespace ptafdeploy::inference;
    const char* fixture = std::getenv("PTAFDEPLOY_TENSORRT_TEST_ENGINE");
    if (fixture == nullptr || std::string(fixture).empty())
    {
        SKIP("Set PTAFDEPLOY_TENSORRT_TEST_ENGINE to a compatible engine");
    }

    SInferenceOptions options;
    options.device_id = GetTensorRtTestDevice();
    const tensorrt::CInferenceManager_TensorRT_Engine backend(fixture, options);
    const std::vector<float> sequential = MakeSequentialRow();
    const std::vector<float> zeros(11, 0.0F);

    // Alternate two rows whose outputs differ, so a call that skipped the input copy or the
    // inference would return the previous call's output instead of its own.
    const std::vector<float> sequential_output = InferRows(backend, sequential);
    RequireReferenceRow(sequential_output);
    const std::vector<float> zero_output = InferRows(backend, zeros);
    REQUIRE(zero_output[0] != Catch::Approx(sequential_output[0]).margin(kReferenceMargin));
    REQUIRE(zero_output[1] != Catch::Approx(sequential_output[1]).margin(kReferenceMargin));
    for (int call = 0; call < 2; ++call)
    {
        RequireReferenceRow(InferRows(backend, sequential));
        const std::vector<float> zero_again = InferRows(backend, zeros);
        REQUIRE(zero_again[0] == Catch::Approx(zero_output[0]).margin(kReferenceMargin));
        REQUIRE(zero_again[1] == Catch::Approx(zero_output[1]).margin(kReferenceMargin));
    }

    // A call rejected inside Infer must leave the backend usable. The next call follows a zero
    // row, so a retained output would fail the reference check.
    STensorDescriptor descriptor = backend.GetModelMetadata().inputs.front();
    descriptor.shape = {1, 11};
    const std::vector<STensorView> truncated{{descriptor, sequential.data(), sizeof(float)}};
    REQUIRE_THROWS_WITH(backend.Infer(truncated),
                        Catch::Matchers::ContainsSubstring("Input byte count mismatch"));
    RequireReferenceRow(InferRows(backend, sequential));
}

/**
 * Batch changes need an engine with a dynamic input batch: build one with kDynamicEngineRecipe
 * and export its path as PTAFDEPLOY_TENSORRT_TEST_ENGINE.
 */
TEST_CASE("TensorRT batch changes between calls keep the ONNX reference", "[inference][tensorrt]")
{
    INFO("Dynamic-batch engine recipe: " << kDynamicEngineRecipe);
    const auto backend = LoadDynamicBatchEngine();

    // Two rows grow the device buffers and change the bound shape. Rows are independent, so
    // each must match its single-row result, and returning to one row must rebind again.
    const std::vector<float> sequential = MakeSequentialRow();
    RequireReferenceRow(InferRows(*backend, sequential));
    const std::vector<float> zero_row = InferRows(*backend, std::vector<float>(11, 0.0F));
    std::vector<float> two_rows(11, 0.0F);
    two_rows.insert(two_rows.end(), sequential.begin(), sequential.end());
    const std::vector<float> two_row_outputs = InferRows(*backend, two_rows);
    REQUIRE(two_row_outputs[0] == Catch::Approx(zero_row[0]).margin(kReferenceMargin));
    REQUIRE(two_row_outputs[1] == Catch::Approx(zero_row[1]).margin(kReferenceMargin));
    RequireReferenceRow(std::span<const float>(two_row_outputs).subspan(2));
    RequireReferenceRow(InferRows(*backend, sequential));
}

TEST_CASE("TensorRT refuses an engine file above the allocation limit",
          "[inference][tensorrt][allocation_limit]")
{
    using namespace ptafdeploy::inference;
    const char* fixture = std::getenv("PTAFDEPLOY_TENSORRT_TEST_ENGINE");
    if (fixture == nullptr || std::string(fixture).empty())
    {
        SKIP("Set PTAFDEPLOY_TENSORRT_TEST_ENGINE to a compatible engine");
    }

    // Any engine file is larger than one byte, so loading stops before reading it.
    SInferenceOptions options;
    options.device_id = GetTensorRtTestDevice();
    options.max_allocation_bytes = 1;
    REQUIRE_THROWS_WITH(tensorrt::CInferenceManager_TensorRT_Engine(fixture, options),
                        Catch::Matchers::ContainsSubstring("TensorRT engine file") &&
                            Catch::Matchers::ContainsSubstring("max_allocation_bytes=1"));
}

#endif
