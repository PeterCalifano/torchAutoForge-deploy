/**
 * @file onnxruntime_inference_tools.cpp
 * @brief ONNX Runtime session management behind the generic inference API.
 */

#include "onnxruntime_inference_tools.hpp"

#if defined(PTAFDEPLOY_ENABLE_ORT)
#include <onnxruntime_cxx_api.h>
#endif

#include <inference/inference_build_info.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <cstddef>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <utility>
#include <utils/logging/CLogger.h>
#include <utils/filesystem.h>

namespace ptafdeploy::inference::onnxruntime
{
#if defined(PTAFDEPLOY_ENABLE_ORT)
    namespace
    {
        constexpr auto kOrtLoggingLevel = ORT_LOGGING_LEVEL_ERROR;

        [[nodiscard]] ptafdeploy::logging::CLogger& GetLogger()
        {
            static ptafdeploy::logging::CLogger logger(
                "onnxruntime", ptafdeploy::logging::ELogLevel::Warning,
                ptafdeploy::logging::ELogColorMode::Disabled, std::clog, std::clog);
            static const bool environment_applied = logger.setLevelFromEnvironment();
            static_cast<void>(environment_applied);
            return logger;
        }

        [[nodiscard]] ptafdeploy::inference::ETensorElementType
        ConvertOrtType(const ONNXTensorElementDataType dtype)
        {
            switch (dtype)
            {
            case ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL:
                return ptafdeploy::inference::ETensorElementType::boolean;
            case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8:
                return ptafdeploy::inference::ETensorElementType::uint8;
            case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8:
                return ptafdeploy::inference::ETensorElementType::int8;
            case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT16:
                return ptafdeploy::inference::ETensorElementType::uint16;
            case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT16:
                return ptafdeploy::inference::ETensorElementType::int16;
            case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT32:
                return ptafdeploy::inference::ETensorElementType::uint32;
            case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32:
                return ptafdeploy::inference::ETensorElementType::int32;
            case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT64:
                return ptafdeploy::inference::ETensorElementType::uint64;
            case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64:
                return ptafdeploy::inference::ETensorElementType::int64;
            case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16:
                return ptafdeploy::inference::ETensorElementType::float16;
            case ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16:
                return ptafdeploy::inference::ETensorElementType::bfloat16;
            case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT:
                return ptafdeploy::inference::ETensorElementType::float32;
            case ONNX_TENSOR_ELEMENT_DATA_TYPE_DOUBLE:
                return ptafdeploy::inference::ETensorElementType::float64;
            default:
                throw std::runtime_error("Unsupported ONNX Runtime tensor element type.");
            }
        }

        [[nodiscard]] ONNXTensorElementDataType
        ConvertToOrtType(const ptafdeploy::inference::ETensorElementType dtype)
        {
            switch (dtype)
            {
            case ptafdeploy::inference::ETensorElementType::boolean:
                return ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL;
            case ptafdeploy::inference::ETensorElementType::uint8:
                return ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8;
            case ptafdeploy::inference::ETensorElementType::int8:
                return ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8;
            case ptafdeploy::inference::ETensorElementType::uint16:
                return ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT16;
            case ptafdeploy::inference::ETensorElementType::int16:
                return ONNX_TENSOR_ELEMENT_DATA_TYPE_INT16;
            case ptafdeploy::inference::ETensorElementType::uint32:
                return ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT32;
            case ptafdeploy::inference::ETensorElementType::int32:
                return ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32;
            case ptafdeploy::inference::ETensorElementType::uint64:
                return ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT64;
            case ptafdeploy::inference::ETensorElementType::int64:
                return ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64;
            case ptafdeploy::inference::ETensorElementType::float16:
                return ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16;
            case ptafdeploy::inference::ETensorElementType::bfloat16:
                return ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16;
            case ptafdeploy::inference::ETensorElementType::float32:
                return ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
            case ptafdeploy::inference::ETensorElementType::float64:
                return ONNX_TENSOR_ELEMENT_DATA_TYPE_DOUBLE;
            }

            throw std::runtime_error("Unsupported generic tensor element type.");
        }

        [[nodiscard]] std::string NormalizeProviderName(std::string provider_name)
        {
            std::transform(provider_name.begin(), provider_name.end(), provider_name.begin(),
                           [](const unsigned char c)
                           { return static_cast<char>(std::tolower(c)); });

            return provider_name;
        }

        [[nodiscard]] std::vector<ptafdeploy::inference::EExecutionTarget>
        ResolveExecutionTargetPriority(const ptafdeploy::inference::SInferenceOptions& options)
        {
            return options.execution_target_priority.empty()
                       ? std::vector<
                             ptafdeploy::inference::
                                 EExecutionTarget>{ptafdeploy::inference::EExecutionTarget::
                                                       tensorrt,
                                                   ptafdeploy::inference::EExecutionTarget::cuda,
                                                   ptafdeploy::inference::EExecutionTarget::cpu}
                       : options.execution_target_priority;
        }

        [[nodiscard]] bool IsProviderAvailable(const std::vector<std::string>& available_providers,
                                               const std::string& provider_name)
        {
            const std::string normalized_target = NormalizeProviderName(provider_name);
            return std::any_of(
                available_providers.begin(), available_providers.end(),
                [&](const std::string& available_provider) {
                    return NormalizeProviderName(available_provider).find(normalized_target) !=
                           std::string::npos;
                });
        }

        // The CUDA provider exposes use_tf32 through its V2 options.
        void AppendCudaProviderWithoutTf32(Ort::SessionOptions& session_options,
                                           const int device_id)
        {
            const OrtApi& api = Ort::GetApi();
            OrtCUDAProviderOptionsV2* raw_options = nullptr;
            Ort::ThrowOnError(api.CreateCUDAProviderOptions(&raw_options));
            const std::unique_ptr<OrtCUDAProviderOptionsV2,
                                  decltype(api.ReleaseCUDAProviderOptions)>
                cuda_options(raw_options, api.ReleaseCUDAProviderOptions);

            const std::string device = std::to_string(device_id);
            const std::array<const char*, 2> keys{"device_id", "use_tf32"};
            const std::array<const char*, 2> values{device.c_str(), "0"};
            Ort::ThrowOnError(api.UpdateCUDAProviderOptions(cuda_options.get(), keys.data(),
                                                            values.data(), keys.size()));
            session_options.AppendExecutionProvider_CUDA_V2(*cuda_options);
        }

        [[nodiscard]] std::vector<std::string>
        ApplyOrtProviders(Ort::SessionOptions& session_options,
                          const ptafdeploy::inference::SInferenceOptions& options,
                          const std::vector<std::string>& available_providers)
        {
            const std::vector<ptafdeploy::inference::EExecutionTarget> target_priority =
                ResolveExecutionTargetPriority(options);
            std::vector<std::string> applied_providers;

            for (const ptafdeploy::inference::EExecutionTarget target : target_priority)
            {
                const std::string normalized_provider = ptafdeploy::inference::ToString(target);
                if (normalized_provider == "cpu")
                {
                    applied_providers.push_back("cpu");
                    break;
                }

                if (!IsProviderAvailable(available_providers, normalized_provider))
                {
                    if (!options.allow_fallback)
                    {
                        throw std::runtime_error(
                            "Requested execution target is not available through ONNX Runtime: " +
                            normalized_provider);
                    }
                    continue;
                }

                if (normalized_provider == "cuda")
                {
                    if (options.ort_cuda_disable_tf32)
                    {
                        AppendCudaProviderWithoutTf32(session_options, options.device_id);
                    }
                    else
                    {
                        OrtCUDAProviderOptions cuda_options{};
                        cuda_options.device_id = options.device_id;
                        session_options.AppendExecutionProvider_CUDA(cuda_options);
                    }
                    applied_providers.push_back("cuda");
                    continue;
                }

                if (normalized_provider == "tensorrt")
                {
                    OrtTensorRTProviderOptions tensorrt_options{};
                    tensorrt_options.device_id = options.device_id;
                    if (!options.ort_tensorrt_engine_cache_path.empty())
                    {
                        tensorrt_options.trt_engine_cache_enable = 1;
                        tensorrt_options.trt_engine_cache_path =
                            options.ort_tensorrt_engine_cache_path.c_str();
                    }
                    session_options.AppendExecutionProvider_TensorRT(tensorrt_options);
                    applied_providers.push_back("tensorrt");
                    continue;
                }

                if (!options.allow_fallback)
                {
                    throw std::runtime_error("Unsupported ONNX Runtime execution target request: " +
                                             normalized_provider);
                }
            }

            if (applied_providers.empty())
            {
                applied_providers.push_back("cpu");
            }

            return applied_providers;
        }

        [[nodiscard]] Ort::SessionOptions
        MakeSessionOptions(const ptafdeploy::inference::SInferenceOptions& options,
                           const std::vector<std::string>& available_providers,
                           const bool apply_requested_providers,
                           std::vector<std::string>* applied_providers)
        {
            if (options.device_id < 0)
            {
                throw std::invalid_argument("ORT device_id must be non-negative.");
            }

            Ort::SessionOptions session_options;
            if (options.intra_op_num_threads > 0)
            {
                session_options.SetIntraOpNumThreads(options.intra_op_num_threads);
            }
            if (options.inter_op_num_threads > 0)
            {
                session_options.SetInterOpNumThreads(options.inter_op_num_threads);
            }
            if (options.enable_profiling)
            {
                session_options.EnableProfiling(options.log_id.c_str());
            }
            if (apply_requested_providers)
            {
                std::vector<std::string> providers =
                    ApplyOrtProviders(session_options, options, available_providers);

                // CPU remains valid when explicitly present in the requested chain.
                // Accelerator-only strict runs must also reject implicit node placement.
                if (!options.allow_fallback &&
                    std::find(providers.begin(), providers.end(), "cpu") == providers.end())
                {
                    session_options.AddConfigEntry("session.disable_cpu_ep_fallback", "1");
                }
                if (applied_providers != nullptr)
                {
                    *applied_providers = std::move(providers);
                }
            }
            else if (applied_providers != nullptr)
            {
                *applied_providers = {"cpu"};
            }

            return session_options;
        }

        [[nodiscard]] ptafdeploy::inference::STensorDescriptor
        ExtractTensorDescriptor(Ort::Session& session, Ort::AllocatorWithDefaultOptions& allocator,
                                const size_t index, const bool is_input)
        {
            Ort::AllocatedStringPtr name_ptr =
                is_input ? session.GetInputNameAllocated(index, allocator)
                         : session.GetOutputNameAllocated(index, allocator);
            const Ort::TypeInfo type_info =
                is_input ? session.GetInputTypeInfo(index) : session.GetOutputTypeInfo(index);
            // ORT can return null tensor info for sequences and valid tensor info for sparse ports.
            if (type_info.GetONNXType() != ONNX_TYPE_TENSOR)
            {
                throw std::runtime_error(std::string("ONNX Runtime ") +
                                         (is_input ? "input" : "output") + " '" + name_ptr.get() +
                                         "': only dense tensors are supported");
            }
            const auto tensor_info = type_info.GetTensorTypeAndShapeInfo();

            ptafdeploy::inference::STensorDescriptor descriptor;
            descriptor.name = name_ptr.get();
            descriptor.dtype = ConvertOrtType(tensor_info.GetElementType());
            descriptor.shape = tensor_info.GetShape();
            descriptor.location = ptafdeploy::inference::EMemoryLocation::host;
            return descriptor;
        }

        [[nodiscard]] std::vector<const char*>
        BuildNamePointers(const std::vector<ptafdeploy::inference::STensorDescriptor>& descriptors)
        {
            std::vector<const char*> names;
            names.reserve(descriptors.size());
            for (const auto& descriptor : descriptors)
            {
                names.push_back(descriptor.name.c_str());
            }
            return names;
        }

        [[nodiscard]] std::vector<Ort::Value> BuildOrderedOrtInputs(
            const std::vector<ptafdeploy::inference::STensorDescriptor>& expected_inputs,
            const std::vector<ptafdeploy::inference::STensorView>& provided_inputs)
        {
            Ort::MemoryInfo memory_info =
                Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
            std::vector<Ort::Value> ordered_inputs;
            ordered_inputs.reserve(expected_inputs.size());
            const std::vector<const ptafdeploy::inference::STensorView*> ordered_input_views =
                ptafdeploy::inference::OrderInputViews(expected_inputs, provided_inputs);

            for (size_t i = 0; i < expected_inputs.size(); ++i)
            {
                const auto& expected_descriptor = expected_inputs[i];
                const ptafdeploy::inference::STensorView& input_view = *ordered_input_views[i];

                ptafdeploy::inference::ValidateHostTensorView(expected_descriptor, input_view,
                                                              "ONNX Runtime");

                ordered_inputs.emplace_back(Ort::Value::CreateTensor(
                    memory_info, const_cast<void*>(input_view.data), input_view.bytes,
                    input_view.descriptor.shape.data(), input_view.descriptor.shape.size(),
                    ConvertToOrtType(input_view.descriptor.dtype)));
            }

            return ordered_inputs;
        }

        [[nodiscard]] ptafdeploy::inference::STensorBuffer
        CopyOrtTensorToOwnedBuffer(const ptafdeploy::inference::STensorDescriptor& base_descriptor,
                                   const Ort::Value& tensor_value,
                                   const std::uint64_t max_allocation_bytes)
        {
            if (!tensor_value.IsTensor())
            {
                throw std::runtime_error("Only dense tensor outputs are supported.");
            }

            auto tensor_info = tensor_value.GetTensorTypeAndShapeInfo();
            ptafdeploy::inference::STensorBuffer output_buffer;
            ptafdeploy::inference::STensorDescriptor& descriptor = output_buffer.descriptor;
            descriptor.name = base_descriptor.name;
            descriptor.dtype = ConvertOrtType(tensor_info.GetElementType());
            descriptor.shape = tensor_info.GetShape();
            descriptor.location = ptafdeploy::inference::EMemoryLocation::host;

            // Copy the output in one pass: allocating the storage first would zero-fill every byte
            // before the copy overwrote it. An empty tensor may have no data pointer to read.
            const size_t byte_count = ptafdeploy::inference::ComputeByteCount(descriptor);
            ptafdeploy::inference::CheckAllocationRequest(byte_count, max_allocation_bytes,
                                                          "ONNX Runtime output copy");
            if (byte_count > 0U)
            {
                const auto* const first =
                    static_cast<const std::byte*>(tensor_value.GetTensorRawData());
                output_buffer.storage.assign(first, first + byte_count);
            }

            return output_buffer;
        }

        [[nodiscard]] std::string JoinProviders(const std::vector<std::string>& providers)
        {
            if (providers.empty())
            {
                return "none";
            }

            std::ostringstream stream;
            for (size_t i = 0; i < providers.size(); ++i)
            {
                if (i != 0U)
                {
                    stream << ",";
                }
                stream << providers[i];
            }

            return stream.str();
        }

        [[nodiscard]] std::string MakeBackendDetail(
            const std::vector<ptafdeploy::inference::EExecutionTarget>& requested_targets,
            const std::vector<std::string>& applied_providers,
            const std::vector<std::string>& available_providers, const int device_id)
        {
            std::ostringstream stream;
            stream << "requested_targets="
                   << ptafdeploy::inference::JoinExecutionTargets(requested_targets)
                   << ";applied_ort_providers=" << JoinProviders(applied_providers)
                   << ";available_ort_providers=" << JoinProviders(available_providers)
                   << ";device_id=" << device_id;
            return stream.str();
        }
    } // namespace

    /** @brief ORT handles of one successful load; members destroy session before environment. */
    struct SOrtState
    {
        Ort::Env environment;
        Ort::SessionOptions session_options;
        std::unique_ptr<Ort::Session> session;
    };
#else
    namespace
    {
        [[noreturn]] void ThrowOrtNotBuilt()
        {
            throw std::runtime_error("ONNX Runtime backend was not built: " +
                                     std::string(kOrtNotBuiltHint) + ".");
        }
    } // namespace

    struct SOrtState
    {
    };
#endif

    CInferenceManager_ORT::CInferenceManager_ORT() = default;

    CInferenceManager_ORT::~CInferenceManager_ORT() = default;

    CInferenceManager_ORT::CInferenceManager_ORT(CInferenceManager_ORT&& other) noexcept = default;

    CInferenceManager_ORT&
    CInferenceManager_ORT::operator=(CInferenceManager_ORT&& other) noexcept = default;

    CInferenceManager_ORT::CInferenceManager_ORT(
        const fs::path& model_path, const ptafdeploy::inference::SInferenceOptions& options)
    {
        LoadModel(model_path, options);
    }

    const ptafdeploy::inference::SModelMetadata&
    CInferenceManager_ORT::GetModelMetadata() const noexcept
    {
        return model_metadata_;
    }

#if defined(PTAFDEPLOY_ENABLE_ORT)
    void CInferenceManager_ORT::LoadModel(const fs::path& model_path,
                                          const ptafdeploy::inference::SInferenceOptions& options)
    {
        ptafdeploy::utils::CheckFileExistsWithExt(model_path, "onnx", true);

        // Build the complete replacement before changing the last successful load.
        fs::path replacement_path = model_path;
        auto replacement_options = options;
        ptafdeploy::inference::SModelMetadata replacement_metadata;

        const std::vector<std::string> available_providers = GetAvailableProviders();
        Ort::Env replacement_environment(kOrtLoggingLevel, replacement_options.log_id.c_str());

        std::vector<std::string> applied_providers;
        Ort::SessionOptions replacement_session_options =
            MakeSessionOptions(replacement_options, available_providers, true, &applied_providers);
        std::unique_ptr<Ort::Session> replacement_session;
        try
        {
            replacement_session = std::make_unique<Ort::Session>(
                replacement_environment, replacement_path.string().c_str(),
                replacement_session_options);
        }
        catch (const Ort::Exception& error)
        {
            if (!replacement_options.allow_fallback)
            {
                throw;
            }

            GetLogger().warning("Requested ORT provider session failed; retrying on CPU: ",
                                error.what());
            applied_providers = {"cpu_fallback"};
            replacement_session_options =
                MakeSessionOptions(replacement_options, available_providers, false, nullptr);
            replacement_session = std::make_unique<Ort::Session>(
                replacement_environment, replacement_path.string().c_str(),
                replacement_session_options);
        }

        Ort::AllocatorWithDefaultOptions allocator;
        const size_t num_inputs = replacement_session->GetInputCount();
        const size_t num_outputs = replacement_session->GetOutputCount();

        replacement_metadata.inputs.reserve(num_inputs);
        replacement_metadata.outputs.reserve(num_outputs);
        for (size_t i = 0; i < num_inputs; ++i)
        {
            replacement_metadata.inputs.push_back(
                ExtractTensorDescriptor(*replacement_session, allocator, i, true));
        }
        for (size_t i = 0; i < num_outputs; ++i)
        {
            replacement_metadata.outputs.push_back(
                ExtractTensorDescriptor(*replacement_session, allocator, i, false));
        }

        replacement_metadata.backend = ptafdeploy::inference::EInferenceBackend::onnxruntime;
        replacement_metadata.backend_detail =
            MakeBackendDetail(ResolveExecutionTargetPriority(replacement_options), applied_providers,
                              available_providers, replacement_options.device_id);

        // Allocate before the exchange so a failure leaves the last load intact.
        auto replacement_state = std::make_unique<SOrtState>(
            SOrtState{std::move(replacement_environment), std::move(replacement_session_options),
                      std::move(replacement_session)});

        // Keep the old session alive with its environment until all state is exchanged.
        using std::swap;
        swap(model_path_, replacement_path);
        swap(options_, replacement_options);
        swap(model_metadata_, replacement_metadata);
        swap(state_, replacement_state);

        GetLogger().info("Loaded ONNX model: ", model_path_.string());
        GetLogger().debug(model_metadata_.backend_detail, ";inputs=", model_metadata_.inputs.size(),
                          ";outputs=", model_metadata_.outputs.size());
    }

    std::vector<std::string> CInferenceManager_ORT::GetAvailableProviders()
    {
        auto providers = Ort::GetAvailableProviders();
        std::vector<std::string> available_providers;
        available_providers.reserve(providers.size());

        for (const auto& provider_name : providers)
        {
            available_providers.push_back(static_cast<std::string>(provider_name));
        }

        return available_providers;
    }

    std::string CInferenceManager_ORT::GetRuntimeVersion()
    {
        return OrtGetApiBase()->GetVersionString();
    }

    bool CInferenceManager_ORT::IsExecutionTargetAvailable(
        const ptafdeploy::inference::EExecutionTarget target)
    {
        return IsProviderAvailable(GetAvailableProviders(),
                                   ptafdeploy::inference::ToString(target));
    }

    std::vector<ptafdeploy::inference::STensorBuffer> CInferenceManager_ORT::Infer(
        const std::vector<ptafdeploy::inference::STensorView>& inputs) const
    {
        if (state_ == nullptr)
        {
            throw std::runtime_error("ONNX Runtime session has not been initialized.");
        }

        GetLogger().trace("Running ORT inference with ", inputs.size(), " input(s) and ",
                          model_metadata_.outputs.size(), " requested output(s).");

        const std::vector<const char*> input_names = BuildNamePointers(model_metadata_.inputs);
        const std::vector<const char*> output_names = BuildNamePointers(model_metadata_.outputs);
        std::vector<Ort::Value> ordered_inputs =
            BuildOrderedOrtInputs(model_metadata_.inputs, inputs);

        Ort::RunOptions run_options;
        run_options.SetRunTag(options_.log_id.c_str());
        std::vector<Ort::Value> ort_outputs =
            state_->session->Run(run_options, input_names.data(), ordered_inputs.data(),
                                 ordered_inputs.size(), output_names.data(), output_names.size());

        std::vector<ptafdeploy::inference::STensorBuffer> outputs;
        outputs.reserve(ort_outputs.size());
        for (size_t i = 0; i < ort_outputs.size(); ++i)
        {
            outputs.push_back(CopyOrtTensorToOwnedBuffer(model_metadata_.outputs[i], ort_outputs[i],
                                                         options_.max_allocation_bytes));
        }

        return outputs;
    }
#else
    void CInferenceManager_ORT::LoadModel(const fs::path&,
                                          const ptafdeploy::inference::SInferenceOptions&)
    {
        ThrowOrtNotBuilt();
    }

    std::vector<std::string> CInferenceManager_ORT::GetAvailableProviders()
    {
        return {};
    }

    std::string CInferenceManager_ORT::GetRuntimeVersion()
    {
        return {};
    }

    bool CInferenceManager_ORT::IsExecutionTargetAvailable(
        const ptafdeploy::inference::EExecutionTarget)
    {
        return false;
    }

    std::vector<ptafdeploy::inference::STensorBuffer> CInferenceManager_ORT::Infer(
        const std::vector<ptafdeploy::inference::STensorView>&) const
    {
        ThrowOrtNotBuilt();
    }
#endif // PTAFDEPLOY_ENABLE_ORT
} // namespace ptafdeploy::inference::onnxruntime
