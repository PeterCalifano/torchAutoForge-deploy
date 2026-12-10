/**
 * @file inference_manager.cpp
 * @brief Backend-neutral artifact dispatch and wrapper-safe inference facade.
 */

#include "inference_manager.h"
#include <inference/inference_config_parsing.h>

#include <iostream>
#include <stdexcept>
#include <type_traits>
#include <utils/logging/CLogger.h>

namespace ptafdeploy::inference
{
    namespace
    {
        [[nodiscard]] ptafdeploy::logging::CLogger& GetLogger()
        {
            static ptafdeploy::logging::CLogger logger(
                "inference_manager", ptafdeploy::logging::ELogLevel::Warning,
                ptafdeploy::logging::ELogColorMode::Disabled, std::clog, std::clog);
            static const bool environment_applied = logger.setLevelFromEnvironment();
            static_cast<void>(environment_applied);
            return logger;
        }

        [[nodiscard]] SInferenceOptions MakeInferenceOptions(const SRuntimeConfig& runtime_config)
        {
            SInferenceOptions options;
            options.backend = runtime_config.backend;
            options.artifact = runtime_config.artifact;
            options.allow_fallback = runtime_config.allow_fallback;
            options.execution_target_priority = runtime_config.execution_target_priority;
            options.device_id = runtime_config.device_id;
            options.intra_op_num_threads = runtime_config.intra_op_num_threads;
            options.inter_op_num_threads = runtime_config.inter_op_num_threads;
            options.enable_profiling = runtime_config.enable_profiling;
            options.log_id = runtime_config.log_id;
            options.tensorrt_optimization_profile_index =
                runtime_config.tensorrt_optimization_profile_index;
            options.max_allocation_bytes = runtime_config.max_allocation_bytes;
            options.ort_tensorrt_engine_cache_path = runtime_config.ort_tensorrt_engine_cache_path;
            options.ort_cuda_disable_tf32 = runtime_config.ort_cuda_disable_tf32;
            options.tensorrt_input_shapes = runtime_config.tensorrt_input_shapes;
            return options;
        }

        void ValidateInferenceOptions(const SInferenceOptions& options)
        {
            if (options.device_id < 0)
            {
                throw std::invalid_argument("Runtime device_id must be non-negative.");
            }
            if (options.intra_op_num_threads < 0 || options.inter_op_num_threads < 0)
            {
                throw std::invalid_argument("Runtime thread counts must be non-negative.");
            }
            if (options.tensorrt_optimization_profile_index < 0)
            {
                throw std::invalid_argument(
                    "TensorRT optimization profile index must be non-negative.");
            }
        }

        [[nodiscard]] EModelArtifact ResolveArtifactType(const fs::path& model_path,
                                                         const SInferenceOptions& options)
        {
            const EModelArtifact detected_artifact = DetectModelArtifact(model_path);
            if (options.artifact != EModelArtifact::auto_artifact &&
                options.artifact != detected_artifact)
            {
                throw std::invalid_argument(
                    "artifact selection does not match file extension: selected=" +
                    ToString(options.artifact) + ", detected=" + ToString(detected_artifact));
            }

            return detected_artifact;
        }

        [[nodiscard]] const STensorDescriptor&
        GetTensorDescriptorAt(const std::vector<STensorDescriptor>& descriptors, const size_t index,
                              const char* kind)
        {
            if (index >= descriptors.size())
            {
                throw std::out_of_range(std::string(kind) + " tensor index is out of range.");
            }

            return descriptors[index];
        }

        [[nodiscard]] std::vector<STensorInfo>
        MakeTensorInfos(const std::vector<STensorDescriptor>& descriptors)
        {
            std::vector<STensorInfo> infos;
            infos.reserve(descriptors.size());
            for (const STensorDescriptor& descriptor : descriptors)
            {
                infos.push_back(MakeTensorInfo(descriptor));
            }

            return infos;
        }

        [[nodiscard]] std::vector<SFloatTensor>
        MakeFloatOutputs(const std::vector<STensorBuffer>& output_buffers)
        {
            std::vector<SFloatTensor> outputs;
            outputs.reserve(output_buffers.size());
            for (const STensorBuffer& buffer : output_buffers)
            {
                const STensorDescriptor& descriptor = buffer.descriptor;
                // runtime_error, not invalid_argument: the inputs are valid, but the model has an
                // output these helpers cannot return.
                if (descriptor.dtype != ETensorElementType::float32)
                {
                    throw std::runtime_error("Output '" + descriptor.name + "' is " +
                                             ToString(descriptor.dtype) +
                                             "; the float helpers return float32 only. Use "
                                             "InferTensors for mixed-dtype models.");
                }
                outputs.push_back(MakeFloatTensor(buffer));
            }

            return outputs;
        }

        // The single-input helpers run one view that borrows the caller's values; packing them
        // into an SFloatTensor list for InferFloatTensors would copy every input value.
        [[nodiscard]] SFloatTensor InferSingleFloatView(const CInferenceManager& manager,
                                                        STensorView input)
        {
            std::vector<STensorView> input_views;
            input_views.push_back(std::move(input));
            std::vector<SFloatTensor> outputs = MakeFloatOutputs(manager.Infer(input_views));
            if (outputs.size() != 1U)
            {
                throw std::runtime_error("Expected exactly one model output tensor.");
            }

            return std::move(outputs.front());
        }

        // The view MakeTensorView builds for SFloatTensor{"", shape, values}, borrowed straight
        // from the caller's vector so the values are not first copied into a tensor.
        [[nodiscard]] STensorView MakeUnnamedFloatView(const std::vector<float>& values,
                                                       const std::vector<int64_t>& shape)
        {
            return STensorView{
                STensorDescriptor{"", ETensorElementType::float32, shape, EMemoryLocation::host},
                values.empty() ? nullptr : values.data(), values.size() * sizeof(float)};
        }
    } // namespace

    void ValidateBackendArtifactCompatibility(const EInferenceBackend backend,
                                              const EModelArtifact artifact)
    {
        const bool incompatible_onnx = backend == EInferenceBackend::onnxruntime && artifact != EModelArtifact::onnx;
        const bool incompatible_tensorrt = backend == EInferenceBackend::tensorrt_engine &&
                                           artifact != EModelArtifact::tensorrt_engine;
        if (incompatible_onnx || incompatible_tensorrt)
        {
            throw std::invalid_argument("incompatible backend and artifact: backend=" +
                                        ToString(backend) + ", artifact=" + ToString(artifact));
        }
    }

    CInferenceManager::CInferenceManager(const fs::path& model_path,
                                         const SInferenceOptions& options)
    {
        LoadModel(model_path, options);
    }

    CInferenceManager::CInferenceManager(const std::string& model_path)
    {
        LoadModel(model_path);
    }

    void CInferenceManager::LoadModel(const fs::path& model_path, const SInferenceOptions& options)
    {
        ValidateInferenceOptions(options);
        const EModelArtifact artifact = ResolveArtifactType(model_path, options);
        ValidateBackendArtifactCompatibility(options.backend, artifact);
        GetLogger().debug(
            "Loading artifact=", model_path.string(), ", detected_type=", ToString(artifact),
            ", requested_backend=", ToString(options.backend), ", device_id=", options.device_id,
            ", allow_fallback=", options.allow_fallback);

        // A failed reload must not destroy the currently usable backend.
        auto replacement_backend = std::make_unique<TBackendVariant>();
        switch (options.backend)
        {
        case EInferenceBackend::auto_backend:
            if (artifact == EModelArtifact::onnx)
            {
                replacement_backend->emplace<onnxruntime::CInferenceManager_ORT>();
            }
            else
            {
                replacement_backend->emplace<tensorrt::CInferenceManager_TensorRT_Engine>();
            }
            break;
        case EInferenceBackend::onnxruntime:
            replacement_backend->emplace<onnxruntime::CInferenceManager_ORT>();
            break;
        case EInferenceBackend::tensorrt_engine:
            replacement_backend->emplace<tensorrt::CInferenceManager_TensorRT_Engine>();
            break;
        default:
            throw std::invalid_argument("Unsupported inference backend");
        }

        std::visit(
            [&](auto& backend)
            {
                using TBackend = std::decay_t<decltype(backend)>;
                if constexpr (!std::is_same_v<TBackend, std::monostate>)
                {
                    backend.LoadModel(model_path, options);
                    const auto& metadata = backend.GetModelMetadata();
                    GetLogger().info("Loaded inference artifact with ", metadata.inputs.size(),
                                     " input(s), ", metadata.outputs.size(), " output(s); ",
                                     metadata.backend_detail);
                }
            },
            *replacement_backend);

        // Loading and diagnostics have succeeded; ownership exchange cannot throw.
        backend_.swap(replacement_backend);
    }

    void CInferenceManager::LoadModel(const std::string& model_path)
    {
        LoadModel(fs::path{model_path}, SInferenceOptions{});
    }

    void CInferenceManager::LoadModelWithRuntimeConfig(const std::string& model_path,
                                                       const SRuntimeConfig& runtime_config)
    {
        LoadModel(fs::path{model_path}, MakeInferenceOptions(runtime_config));
    }

    void CInferenceManager::LoadModelWithThreadCounts(const std::string& model_path,
                                                      const int intra_op_num_threads,
                                                      const int inter_op_num_threads)
    {
        SInferenceOptions options;
        options.intra_op_num_threads = intra_op_num_threads;
        options.inter_op_num_threads = inter_op_num_threads;
        LoadModel(fs::path{model_path}, options);
    }

    const SModelMetadata& CInferenceManager::GetModelMetadata() const
    {
        return std::visit(
            [](const auto& backend) -> const SModelMetadata&
            {
                using TBackend = std::decay_t<decltype(backend)>;
                if constexpr (std::is_same_v<TBackend, std::monostate>)
                {
                    throw std::runtime_error("No inference backend has been loaded.");
                }
                else
                {
                    return backend.GetModelMetadata();
                }
            },
            *backend_);
    }

    std::string CInferenceManager::GetBackendDetail() const
    {
        return GetModelMetadata().backend_detail;
    }

    size_t CInferenceManager::GetNumInputs() const
    {
        return GetModelMetadata().inputs.size();
    }

    size_t CInferenceManager::GetNumOutputs() const
    {
        return GetModelMetadata().outputs.size();
    }

    STensorInfo CInferenceManager::GetInputInfo(const size_t index) const
    {
        return MakeTensorInfo(GetTensorDescriptorAt(GetModelMetadata().inputs, index, "Input"));
    }

    STensorInfo CInferenceManager::GetOutputInfo(const size_t index) const
    {
        return MakeTensorInfo(GetTensorDescriptorAt(GetModelMetadata().outputs, index, "Output"));
    }

    std::vector<STensorInfo> CInferenceManager::GetInputInfos() const
    {
        return MakeTensorInfos(GetModelMetadata().inputs);
    }

    std::vector<STensorInfo> CInferenceManager::GetOutputInfos() const
    {
        return MakeTensorInfos(GetModelMetadata().outputs);
    }

    std::vector<STensorBuffer>
    CInferenceManager::Infer(const std::vector<STensorView>& inputs) const
    {
        GetLogger().trace("Dispatching inference with ", inputs.size(), " input tensor(s).");
        return std::visit(
            [&](const auto& backend) -> std::vector<STensorBuffer>
            {
                using TBackend = std::decay_t<decltype(backend)>;
                if constexpr (std::is_same_v<TBackend, std::monostate>)
                {
                    throw std::runtime_error("No inference backend has been loaded.");
                }
                else
                {
                    return backend.Infer(inputs);
                }
            },
            *backend_);
    }

    CTensorTuple CInferenceManager::InferTensors(const CTensorTuple& inputs) const
    {
        std::vector<STensorView> input_views;
        input_views.reserve(inputs.size());
        for (size_t index = 0U; index < inputs.size(); ++index)
        {
            input_views.push_back(inputs.get(index)->AsView());
        }

        return CTensorTuple(Infer(input_views));
    }

    std::vector<SFloatTensor>
    CInferenceManager::InferFloatTensors(const std::vector<SFloatTensor>& inputs) const
    {
        std::vector<STensorView> input_views;
        input_views.reserve(inputs.size());
        for (const SFloatTensor& input : inputs)
        {
            input_views.push_back(MakeTensorView(input));
        }

        return MakeFloatOutputs(Infer(input_views));
    }

    SFloatTensor CInferenceManager::InferSingleFloatTensor(const SFloatTensor& input) const
    {
        return InferSingleFloatView(*this, MakeTensorView(input));
    }

    std::vector<float>
    CInferenceManager::InferSingleFloatInput(const std::vector<float>& values,
                                             const std::vector<int64_t>& shape) const
    {
        return InferSingleFloatView(*this, MakeUnnamedFloatView(values, shape)).values;
    }
} // namespace ptafdeploy::inference
