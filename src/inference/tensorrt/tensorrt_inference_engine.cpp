/**
 * @file tensorrt_inference_engine.cpp
 * @brief Optional serialized TensorRT engine execution backend.
 */

#include "tensorrt_inference_engine.h"

#include <inference/inference_build_info.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <fstream>
#include <iostream>
#include <limits>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <utility>
#include <utils/logging/CLogger.h>

#if defined(PTAFDEPLOY_ENABLE_TENSORRT)
#include <NvInfer.h>
#include <NvInferPlugin.h>
#include <cuda_runtime_api.h>
#endif

namespace ptafdeploy::inference::tensorrt
{
#if defined(PTAFDEPLOY_ENABLE_TENSORRT)
    namespace
    {
        class CTensorRtLogger final : public nvinfer1::ILogger
        {
          public:
            void log(const Severity severity, const char* message) noexcept override
            {
                if (severity <= Severity::kERROR && message != nullptr)
                {
                    try
                    {
                        std::lock_guard<std::mutex> lock(mutex_);
                        last_error_ = message;
                    }
                    catch (...)
                    {
                        // TensorRT requires a nonthrowing logging callback, even on allocation
                        // failure.
                    }
                }
            }

            [[nodiscard]] std::string LastError() const
            {
                std::lock_guard<std::mutex> lock(mutex_);
                return last_error_;
            }

          private:
            mutable std::mutex mutex_;
            std::string last_error_{};
        };

        // Plugin registration retains a logger independently of individual engine states.
        void InitializeTensorRtPlugins()
        {
            // The process-global plugin registry can outlive static backend instances.
            // Keep this single logger alive through process teardown.
            static auto* plugin_logger = new CTensorRtLogger;
            static const bool initialized = initLibNvInferPlugins(plugin_logger, "");
            if (!initialized)
                throw std::runtime_error("Failed to initialize TensorRT plugins.");
        }

        /**
         * @brief Select a device for a scope and restore the caller's device on exit.
         * @param device_id CUDA device owning the resources used in this scope.
         * @throws std::runtime_error If reading or selecting the current device fails.
         */
        class CCudaDeviceScope final
        {
          public:
            explicit CCudaDeviceScope(int device_id)
            {
                if (cudaGetDevice(&previous_device_) != cudaSuccess ||
                    cudaSetDevice(device_id) != cudaSuccess)
                    throw std::runtime_error("Cannot select CUDA device for TensorRT");
            }
            ~CCudaDeviceScope()
            {
                cudaSetDevice(previous_device_);
            }
            CCudaDeviceScope(const CCudaDeviceScope&) = delete;
            CCudaDeviceScope& operator=(const CCudaDeviceScope&) = delete;

          private:
            int previous_device_{};
        };

        class CCudaStream final
        {
          public:
            CCudaStream()
            {
                Check(cudaStreamCreate(&stream_), "create CUDA stream");
            }

            ~CCudaStream()
            {
                if (stream_ != nullptr)
                {
                    cudaStreamDestroy(stream_);
                }
            }

            CCudaStream(const CCudaStream&) = delete;
            CCudaStream& operator=(const CCudaStream&) = delete;

            [[nodiscard]] cudaStream_t Get() const noexcept
            {
                return stream_;
            }

            static void Check(const cudaError_t error, const std::string& operation)
            {
                if (error != cudaSuccess)
                {
                    throw std::runtime_error("CUDA failed to " + operation + ": " +
                                             cudaGetErrorString(error));
                }
            }

          private:
            cudaStream_t stream_{nullptr};
        };

        class CDeviceBuffer final
        {
          public:
            ~CDeviceBuffer()
            {
                if (data_ != nullptr)
                {
                    cudaFree(data_);
                }
            }

            CDeviceBuffer() = default;
            CDeviceBuffer(const CDeviceBuffer&) = delete;
            CDeviceBuffer& operator=(const CDeviceBuffer&) = delete;

            CDeviceBuffer(CDeviceBuffer&& other) noexcept
                : data_(other.data_), capacity_bytes_(other.capacity_bytes_)
            {
                other.data_ = nullptr;
                other.capacity_bytes_ = 0;
            }

            CDeviceBuffer& operator=(CDeviceBuffer&& other) noexcept
            {
                if (this != &other)
                {
                    if (data_ != nullptr)
                    {
                        cudaFree(data_);
                    }
                    data_ = other.data_;
                    capacity_bytes_ = other.capacity_bytes_;
                    other.data_ = nullptr;
                    other.capacity_bytes_ = 0;
                }
                return *this;
            }

            /** @brief Grow the buffer as needed, refusing growth above a non-zero limit. */
            void EnsureCapacity(const size_t requested_bytes,
                                const std::uint64_t max_allocation_bytes)
            {
                // TensorRT requires a device address even for an empty tensor.
                const size_t bytes = std::max(requested_bytes, size_t{1});
                if (bytes <= capacity_bytes_)
                {
                    return;
                }

                // Refuse before freeing, so a refused growth keeps the current buffer.
                CheckAllocationRequest(bytes, max_allocation_bytes, "TensorRT device buffer");
                if (data_ != nullptr)
                {
                    CCudaStream::Check(cudaFree(data_), "free TensorRT device buffer");
                    data_ = nullptr;
                    capacity_bytes_ = 0;
                }

                CCudaStream::Check(cudaMalloc(&data_, bytes), "allocate TensorRT device buffer");
                capacity_bytes_ = bytes;
            }

            [[nodiscard]] void* Data() const noexcept
            {
                return data_;
            }

            [[nodiscard]] size_t CapacityBytes() const noexcept
            {
                return capacity_bytes_;
            }

          private:
            void* data_{nullptr};
            size_t capacity_bytes_{0};
        };

        /** @brief Refuse an engine whose execution context needs more device memory than the
         *         limit, before the context allocates it. */
        void CheckContextAllocation(const nvinfer1::ICudaEngine& engine,
                                    const std::uint64_t max_allocation_bytes)
        {
#if NV_TENSORRT_MAJOR > 10 || (NV_TENSORRT_MAJOR == 10 && NV_TENSORRT_MINOR >= 1)
            const int64_t reported_bytes = engine.getDeviceMemorySizeV2();
#else
            const auto reported_bytes = static_cast<int64_t>(engine.getDeviceMemorySize());
#endif
            if (reported_bytes < 0)
            {
                throw std::runtime_error("TensorRT reported a negative execution-context size.");
            }
            CheckAllocationRequest(static_cast<std::uint64_t>(reported_bytes), max_allocation_bytes,
                                   "TensorRT execution context");
        }

        [[nodiscard]] std::vector<char> ReadBinaryFile(const fs::path& path,
                                                       const std::uint64_t max_allocation_bytes)
        {
            if (!fs::exists(path) || !fs::is_regular_file(path))
            {
                throw std::invalid_argument("Could not open TensorRT engine file: " +
                                            path.string());
            }

            const std::string extension = path.extension().string();
            if (extension != ".engine" && extension != ".plan")
            {
                throw std::invalid_argument(
                    "TensorRT standalone backend expects a .engine or .plan artifact: " +
                    path.string());
            }

            std::ifstream stream(path, std::ios::binary | std::ios::ate);
            if (!stream)
            {
                throw std::invalid_argument("Could not open TensorRT engine file: " +
                                            path.string());
            }

            const std::streamsize file_size = stream.tellg();
            if (file_size <= 0)
            {
                throw std::invalid_argument("TensorRT engine file is empty: " + path.string());
            }

            CheckAllocationRequest(static_cast<std::uint64_t>(file_size), max_allocation_bytes,
                                   "TensorRT engine file");
            std::vector<char> bytes(static_cast<size_t>(file_size));
            stream.seekg(0, std::ios::beg);
            if (!stream.read(bytes.data(), file_size))
            {
                throw std::runtime_error("Failed to read TensorRT engine file: " + path.string());
            }

            return bytes;
        }

        [[nodiscard]] ptafdeploy::inference::ETensorElementType
        ConvertTensorRtType(const nvinfer1::DataType dtype)
        {
            switch (dtype)
            {
            case nvinfer1::DataType::kFLOAT:
                return ptafdeploy::inference::ETensorElementType::float32;
            case nvinfer1::DataType::kHALF:
                return ptafdeploy::inference::ETensorElementType::float16;
            case nvinfer1::DataType::kINT8:
                return ptafdeploy::inference::ETensorElementType::int8;
            case nvinfer1::DataType::kINT32:
                return ptafdeploy::inference::ETensorElementType::int32;
            case nvinfer1::DataType::kBOOL:
                return ptafdeploy::inference::ETensorElementType::boolean;
            case nvinfer1::DataType::kUINT8:
                return ptafdeploy::inference::ETensorElementType::uint8;
            case nvinfer1::DataType::kBF16:
                return ptafdeploy::inference::ETensorElementType::bfloat16;
            case nvinfer1::DataType::kINT64:
                return ptafdeploy::inference::ETensorElementType::int64;
            default:
                throw std::runtime_error("Unsupported TensorRT tensor element type.");
            }
        }

        [[nodiscard]] std::vector<int64_t> ConvertDims(const nvinfer1::Dims& dims)
        {
            if (dims.nbDims < 0)
            {
                throw std::runtime_error("TensorRT returned invalid tensor dimensions.");
            }

            std::vector<int64_t> shape;
            shape.reserve(static_cast<size_t>(dims.nbDims));
            for (int32_t i = 0; i < dims.nbDims; ++i)
            {
                shape.push_back(static_cast<int64_t>(dims.d[i]));
            }
            return shape;
        }

        [[nodiscard]] nvinfer1::Dims MakeTensorRtDims(const std::vector<int64_t>& shape,
                                                      const std::string& tensor_name)
        {
            if (shape.size() > static_cast<size_t>(nvinfer1::Dims::MAX_DIMS))
            {
                throw std::invalid_argument(
                    "Tensor rank exceeds TensorRT Dims::MAX_DIMS for tensor: " + tensor_name);
            }

            nvinfer1::Dims dims{};
            dims.nbDims = static_cast<int32_t>(shape.size());
            for (size_t i = 0; i < shape.size(); ++i)
            {
                if (shape[i] < 0 ||
                    shape[i] > static_cast<int64_t>(std::numeric_limits<int32_t>::max()))
                {
                    throw std::invalid_argument(
                        "TensorRT runtime input shape must be concrete int32 dimensions: " +
                        tensor_name);
                }
                dims.d[i] = static_cast<int32_t>(shape[i]);
            }
            return dims;
        }

        // TensorRT 10.3 setInputShape() accepts a shape outside the selected profile when another
        // profile admits it. The caller has set the shape, so its rank is the input's rank.
        [[nodiscard]] bool IsWithinProfile(const nvinfer1::ICudaEngine& engine,
                                           const std::string& tensor_name,
                                           const int32_t profile_index,
                                           const std::vector<int64_t>& shape)
        {
            const char* name = tensor_name.c_str();
            const auto minimum =
                engine.getProfileShape(name, profile_index, nvinfer1::OptProfileSelector::kMIN);
            const auto maximum =
                engine.getProfileShape(name, profile_index, nvinfer1::OptProfileSelector::kMAX);
            for (size_t i = 0; i < shape.size(); ++i)
            {
                if (shape[i] < minimum.d[i] || shape[i] > maximum.d[i])
                {
                    return false;
                }
            }
            return true;
        }

        [[nodiscard]] bool RequiresHostAddress(const nvinfer1::ICudaEngine& engine,
                                               const std::string& tensor_name)
        {
            return engine.getTensorLocation(tensor_name.c_str()) == nvinfer1::TensorLocation::kHOST;
        }

        /** @brief Own the device storage and callback state of one data-dependent output. */
        class COutputAllocator final : public nvinfer1::IOutputAllocator
        {
          public:
            COutputAllocator(const int device_id, const std::uint64_t max_allocation_bytes)
                : device_id_(device_id), max_allocation_bytes_(max_allocation_bytes)
            {
            }

            void beginCall() noexcept
            {
                shape_.nbDims = -1;
                failure_ = nullptr;
            }

            void* reallocateOutputAsync(const char* /*tensor_name*/, void* /*current_memory*/,
                                        const uint64_t size, const uint64_t alignment,
                                        cudaStream_t /*stream*/) noexcept override
            {
                try
                {
                    // The callback may run on another thread, where the CUDA device can differ.
                    const CCudaDeviceScope device_scope(device_id_);
                    buffer_.EnsureCapacity(static_cast<size_t>(size), max_allocation_bytes_);
                    void* const address = buffer_.Data();
                    if (alignment > 1U &&
                        reinterpret_cast<std::uintptr_t>(address) % alignment != 0U)
                    {
                        throw std::runtime_error("Misaligned TensorRT output buffer.");
                    }
                    return address;
                }
                catch (...)
                {
                    failure_ = std::current_exception();
                    return nullptr;
                }
            }

            void notifyShape(const char* /*tensor_name*/,
                             const nvinfer1::Dims& dims) noexcept override
            {
                shape_ = dims;
            }

            void rethrowFailure() const
            {
                if (failure_ != nullptr)
                {
                    std::rethrow_exception(failure_);
                }
            }

            [[nodiscard]] STensorBuffer makeResult(STensorDescriptor descriptor) const
            {
                descriptor.shape = ConvertDims(shape_);
                auto result = MakeOwnedTensorBuffer(descriptor, max_allocation_bytes_);
                if (result.bytes() > buffer_.CapacityBytes())
                {
                    throw std::runtime_error("TensorRT output buffer too small: " +
                                             descriptor.name);
                }
                return result;
            }

            [[nodiscard]] const void* data() const noexcept
            {
                return buffer_.Data();
            }

          private:
            int device_id_;
            std::uint64_t max_allocation_bytes_;
            CDeviceBuffer buffer_{};
            nvinfer1::Dims shape_{-1, {}};
            std::exception_ptr failure_{};
        };

        // Map outputs at least as large as the YOLO26n-seg mask prototypes (1x32x160x160
        // float32). Mapping them cut the warmed YOLO latency on the Jetson; smaller outputs
        // were not measured.
        constexpr size_t kMappedOutputMinBytes = 3'276'800;

        /** @brief Per-engine storage for one IO tensor, reused across calls. */
        struct STensorBinding
        {
            bool host_location{false}; // Fixed per engine: getTensorLocation() == kHOST.
            CDeviceBuffer device_buffer{};
            // The context keeps the allocator's address across calls.
            std::unique_ptr<COutputAllocator> output_allocator{};
            std::unique_ptr<std::byte, decltype(&cudaFreeHost)> mapped_host{nullptr, cudaFreeHost};
            void* mapped_device{nullptr};
            size_t mapped_capacity{0};
            size_t mapped_bytes{0};

            [[nodiscard]] void* tryMapOutput(const size_t bytes)
            {
                if (bytes > mapped_capacity)
                {
                    void* host = nullptr;
                    const auto alloc_status = cudaHostAlloc(&host, bytes, cudaHostAllocMapped);
                    decltype(mapped_host) owner(
                        alloc_status == cudaSuccess ? static_cast<std::byte*>(host) : nullptr,
                        cudaFreeHost);
                    void* device = nullptr;
                    const auto status =
                        owner ? cudaHostGetDevicePointer(&device, host, 0) : alloc_status;
                    // No pinned memory left, no mapping support, or a refused pointer: return
                    // nullptr so the caller uses the ordinary device buffer.
                    if (status == cudaErrorMemoryAllocation || status == cudaErrorNotSupported ||
                        (owner && status == cudaErrorInvalidValue))
                    {
                        // Clear the handled CUDA error before the ordinary device path runs.
                        static_cast<void>(cudaGetLastError());
                        return nullptr;
                    }
                    CCudaStream::Check(status, "map TensorRT output buffer");
                    // TensorRT needs tensor addresses aligned to 256 bytes.
                    if (device == nullptr || reinterpret_cast<std::uintptr_t>(device) % 256U != 0U)
                    {
                        return nullptr;
                    }
                    mapped_host = std::move(owner);
                    mapped_device = device;
                    mapped_capacity = bytes;
                }
                mapped_bytes = bytes;
                return mapped_device;
            }
        };

        [[nodiscard]] ptafdeploy::inference::STensorDescriptor
        ExtractTensorDescriptor(const nvinfer1::ICudaEngine& engine, const std::string& tensor_name)
        {
            ptafdeploy::inference::STensorDescriptor descriptor;
            descriptor.name = tensor_name;
            descriptor.dtype = ConvertTensorRtType(engine.getTensorDataType(tensor_name.c_str()));
            descriptor.shape = ConvertDims(engine.getTensorShape(tensor_name.c_str()));
            descriptor.location = ptafdeploy::inference::EMemoryLocation::host;
            return descriptor;
        }

        [[nodiscard]] std::string
        MakeBackendDetail(const ptafdeploy::inference::SInferenceOptions& options,
                          size_t selected_target_index)
        {
            std::ostringstream stream;
            stream << "backend=tensorrt_engine" << ";requested_targets="
                   << ptafdeploy::inference::JoinExecutionTargets(options.execution_target_priority)
                   << ";selected_target="
                   << (options.execution_target_priority.empty()
                           ? "cuda"
                           : ptafdeploy::inference::ToString(
                                 options.execution_target_priority[selected_target_index]))
                   << ";skipped_target_count=" << selected_target_index
                   << ";device_id=" << options.device_id
                   << ";optimization_profile=" << options.tensorrt_optimization_profile_index
                   << ";io=host_staged" << ";tensorrt_version=" << getInferLibVersion();
            return stream.str();
        }

        [[nodiscard]] size_t
        SelectExecutionTarget(const ptafdeploy::inference::SInferenceOptions& options)
        {
            const auto& targets = options.execution_target_priority;
            if (targets.empty())
                return 0; // The standalone backend defaults to CUDA.

            for (size_t index = 0; index < targets.size(); ++index)
            {
                if (targets[index] == EExecutionTarget::cuda ||
                    targets[index] == EExecutionTarget::tensorrt)
                    return index;
                if (!options.allow_fallback)
                    break;
            }
            throw std::invalid_argument(
                "TensorRT requires cuda or tensorrt as the first target when fallback is disabled; "
                "CPU-only execution is unsupported.");
        }

        void ApplyTensorRtRuntimeOptions(const ptafdeploy::inference::SInferenceOptions& options,
                                         const nvinfer1::ICudaEngine& engine,
                                         nvinfer1::IExecutionContext& context,
                                         const cudaStream_t stream)
        {
            const int32_t num_profiles = engine.getNbOptimizationProfiles();
            if (options.tensorrt_optimization_profile_index < 0 ||
                options.tensorrt_optimization_profile_index >= num_profiles)
            {
                throw std::invalid_argument("TensorRT optimization profile index is out of range.");
            }

            if (options.tensorrt_optimization_profile_index != 0)
            {
                if (!context.setOptimizationProfileAsync(
                        options.tensorrt_optimization_profile_index, stream))
                {
                    throw std::runtime_error("TensorRT rejected optimization profile index.");
                }
                CCudaStream::Check(cudaStreamSynchronize(stream),
                                   "synchronize TensorRT optimization profile selection");
            }
        }
    } // namespace

    /**
     * @brief Loaded engine, execution context, stream, and per-tensor bindings of one model.
     *
     * The const Infer() mutates the device buffers and enqueues on the stream;
     * inference_mutex_ serializes those calls, so one stream per state suffices.
     */
    struct STensorRtState
    {
        explicit STensorRtState(int device) : device_id(device)
        {
        }

        ~STensorRtState()
        {
            // Destroy these resources on their owning device. The context holds addresses
            // owned by the bindings and may use the stream until the context is destroyed.
            int previous_device = device_id;
            cudaGetDevice(&previous_device);
            cudaSetDevice(device_id);
            context.reset();
            output_bindings.clear();
            input_bindings.clear();
            engine.reset();
            runtime.reset();
            stream.reset();
            cudaSetDevice(previous_device);
        }

        /**
         * @brief Wait for copies a failed inference call may have left queued on the stream,
         *        so none of them touches the buffers after the call has unwound.
         */
        void drainAfterFailedInference() noexcept
        {
            // The original exception is already propagating; a sticky CUDA error resurfaces
            // on the next call, so the synchronization result is deliberately ignored.
            static_cast<void>(cudaStreamSynchronize(stream->Get()));
        }

        int device_id{};
        bool can_map_large_outputs{false};
        CTensorRtLogger logger{};
        // Optional only so the destructor can release it while device_id is current.
        std::optional<CCudaStream> stream{};
        std::unique_ptr<nvinfer1::IRuntime> runtime{};
        std::unique_ptr<nvinfer1::ICudaEngine> engine{};
        std::unique_ptr<nvinfer1::IExecutionContext> context{};
        std::vector<STensorBinding> input_bindings{};  // Ordered as metadata inputs.
        std::vector<STensorBinding> output_bindings{}; // Ordered as metadata outputs.
    };
#else
    struct STensorRtState
    {
    };
#endif

#if defined(PTAFDEPLOY_ENABLE_TENSORRT)
    namespace
    {
        [[nodiscard]] ptafdeploy::logging::CLogger& GetLogger()
        {
            static ptafdeploy::logging::CLogger logger(
                "tensorrt_engine", ptafdeploy::logging::ELogLevel::Warning,
                ptafdeploy::logging::ELogColorMode::Disabled, std::clog, std::clog);
            static const bool environment_applied = logger.setLevelFromEnvironment();
            static_cast<void>(environment_applied);
            return logger;
        }

        /**
         * @brief Run STensorRtState::drainAfterFailedInference() when a scope exits by an
         *        exception, leaving the successful path free of extra CUDA calls.
         */
        class CFailedInferenceGuard final
        {
          public:
            explicit CFailedInferenceGuard(STensorRtState& state) noexcept
                : state_(state), uncaught_exceptions_(std::uncaught_exceptions())
            {
            }
            ~CFailedInferenceGuard()
            {
                if (std::uncaught_exceptions() > uncaught_exceptions_)
                {
                    state_.drainAfterFailedInference();
                }
            }
            CFailedInferenceGuard(const CFailedInferenceGuard&) = delete;
            CFailedInferenceGuard& operator=(const CFailedInferenceGuard&) = delete;

          private:
            STensorRtState& state_;
            int uncaught_exceptions_{};
        };
    } // namespace
#endif

    CInferenceManager_TensorRT_Engine::CInferenceManager_TensorRT_Engine() = default;

    CInferenceManager_TensorRT_Engine::~CInferenceManager_TensorRT_Engine() = default;

    CInferenceManager_TensorRT_Engine::CInferenceManager_TensorRT_Engine(
        const fs::path& model_path, const ptafdeploy::inference::SInferenceOptions& options)
    {
        LoadModel(model_path, options);
    }

    void CInferenceManager_TensorRT_Engine::LoadModel(
        const fs::path& model_path, const ptafdeploy::inference::SInferenceOptions& options)
    {
#if defined(PTAFDEPLOY_ENABLE_TENSORRT)
        std::lock_guard<std::mutex> lock(inference_mutex_);
        auto replacement_path = model_path;
        auto replacement_options = options;
        SModelMetadata replacement_metadata;
        replacement_metadata.backend = EInferenceBackend::tensorrt_engine;
        if (replacement_options.device_id < 0)
        {
            throw std::invalid_argument("TensorRT device_id must be non-negative.");
        }
        const auto selected_target = SelectExecutionTarget(replacement_options);

        CCudaDeviceScope device_scope(replacement_options.device_id);

        std::vector<char> engine_bytes =
            ReadBinaryFile(replacement_path, replacement_options.max_allocation_bytes);
        InitializeTensorRtPlugins();
        auto replacement_state = std::make_unique<STensorRtState>(replacement_options.device_id);
        cudaDeviceProp properties{};
        CCudaStream::Check(cudaGetDeviceProperties(&properties, replacement_options.device_id),
                           "query TensorRT CUDA device properties");
        replacement_state->can_map_large_outputs =
            properties.integrated && properties.canMapHostMemory;
        replacement_state->stream.emplace(); // Bound to the device selected by device_scope.

        replacement_state->runtime.reset(nvinfer1::createInferRuntime(replacement_state->logger));
        if (replacement_state->runtime == nullptr)
        {
            throw std::runtime_error("Failed to create TensorRT runtime.");
        }
        replacement_state->engine.reset(replacement_state->runtime->deserializeCudaEngine(
            engine_bytes.data(), engine_bytes.size()));
        if (replacement_state->engine == nullptr)
        {
            const auto last_error = replacement_state->logger.LastError();
            const std::string detail = last_error.empty() ? "" : ": " + last_error;
            throw std::runtime_error("Failed to deserialize TensorRT engine" + detail);
        }

        CheckContextAllocation(*(replacement_state->engine),
                               replacement_options.max_allocation_bytes);
        replacement_state->context.reset(replacement_state->engine->createExecutionContext());
        if (replacement_state->context == nullptr)
        {
            throw std::runtime_error("Failed to create TensorRT execution context.");
        }
        ApplyTensorRtRuntimeOptions(replacement_options, *(replacement_state->engine),
                                    *replacement_state->context, replacement_state->stream->Get());

        const auto& engine = *(replacement_state->engine);
        const int32_t profile_index = replacement_options.tensorrt_optimization_profile_index;
        const int32_t num_io_tensors = engine.getNbIOTensors();
        for (int32_t i = 0; i < num_io_tensors; ++i)
        {
            const char* tensor_name_ptr = engine.getIOTensorName(i);
            if (tensor_name_ptr == nullptr)
            {
                throw std::runtime_error("TensorRT engine returned a null IO tensor name.");
            }

            const std::string tensor_name{tensor_name_ptr};
            if (engine.getTensorFormat(tensor_name_ptr, profile_index) !=
                nvinfer1::TensorFormat::kLINEAR)
            {
                throw std::runtime_error("TensorRT requires dense LINEAR storage for tensor '" +
                                         tensor_name + "'.");
            }

            const nvinfer1::TensorIOMode io_mode = engine.getTensorIOMode(tensor_name_ptr);
            const bool requires_host_address = RequiresHostAddress(engine, tensor_name);
            if (io_mode == nvinfer1::TensorIOMode::kINPUT)
            {
                replacement_metadata.inputs.push_back(ExtractTensorDescriptor(engine, tensor_name));
                replacement_state->input_bindings.emplace_back(
                    STensorBinding{requires_host_address});
            }
            else if (io_mode == nvinfer1::TensorIOMode::kOUTPUT)
            {
                replacement_metadata.outputs.push_back(
                    ExtractTensorDescriptor(engine, tensor_name));
                replacement_state->output_bindings.emplace_back(
                    STensorBinding{requires_host_address});
            }
        }

        if (replacement_metadata.inputs.empty() || replacement_metadata.outputs.empty())
        {
            throw std::runtime_error(
                "TensorRT engine must expose at least one input and one output tensor.");
        }

        // A fixed shape replaces the engine's wildcards, so Infer() refuses any other shape.
        auto& context = *(replacement_state->context);
        std::string fixed_shapes;
        for (const auto& [name, shape] : replacement_options.tensorrt_input_shapes)
        {
            const std::string entry = name + " " + FormatShape(shape);
            const auto input =
                std::ranges::find(replacement_metadata.inputs, name, &STensorDescriptor::name);
            if (input == replacement_metadata.inputs.end())
            {
                throw std::invalid_argument("TensorRT engine has no input for the fixed shape: " +
                                            entry);
            }
            if (std::ranges::count(replacement_options.tensorrt_input_shapes, name,
                                   &std::pair<std::string, std::vector<int64_t>>::first) > 1)
            {
                throw std::invalid_argument("TensorRT fixed input shape is given twice: " + entry);
            }
            if (!context.setInputShape(name.c_str(), MakeTensorRtDims(shape, name)) ||
                (HasDynamicShape(input->shape) &&
                 !IsWithinProfile(engine, name, profile_index, shape)))
            {
                throw std::invalid_argument("TensorRT rejected the fixed input shape for "
                                            "optimization profile " +
                                            std::to_string(profile_index) + ": " + entry);
            }
            input->shape = shape;
            fixed_shapes += (fixed_shapes.empty() ? "" : ", ") + entry;
        }
        // Shapes that each fit the profile can still be incompatible with one another.
        const bool inputs_fixed = std::ranges::none_of(
            replacement_metadata.inputs,
            [&](const STensorDescriptor& input)
            {
                return engine.isShapeInferenceIO(input.name.c_str()) ||
                       HasDynamicShape(ConvertDims(context.getTensorShape(input.name.c_str())));
            });
        if (inputs_fixed && !fixed_shapes.empty() && context.inferShapes(0, nullptr) < 0)
        {
            throw std::invalid_argument("TensorRT rejected the fixed input shapes for optimization "
                                        "profile " +
                                        std::to_string(profile_index) + ": " + fixed_shapes);
        }

        replacement_metadata.backend_detail =
            MakeBackendDetail(replacement_options, selected_target);
        // Finish potentially throwing diagnostics before exchanging the loaded state.
        GetLogger().info("Loaded TensorRT engine: ", replacement_path.string());
        GetLogger().debug(replacement_metadata.backend_detail,
                          ";inputs=", replacement_metadata.inputs.size(),
                          ";outputs=", replacement_metadata.outputs.size());

        // Commit only complete state. The displaced state retains its device ownership.
        using std::swap;
        swap(model_path_, replacement_path);
        swap(options_, replacement_options);
        swap(metadata_, replacement_metadata);
        swap(state_, replacement_state);
#else
        (void)model_path;
        (void)options;
        ThrowNotImplemented();
#endif
    }

    const ptafdeploy::inference::SModelMetadata&
    CInferenceManager_TensorRT_Engine::GetModelMetadata() const noexcept
    {
        return metadata_;
    }

    std::vector<ptafdeploy::inference::STensorBuffer> CInferenceManager_TensorRT_Engine::Infer(
        const std::vector<ptafdeploy::inference::STensorView>& inputs) const
    {
#if defined(PTAFDEPLOY_ENABLE_TENSORRT)
        std::lock_guard<std::mutex> lock(inference_mutex_);
        if (state_ == nullptr || state_->engine == nullptr || state_->context == nullptr)
        {
            throw std::runtime_error("TensorRT engine has not been initialized.");
        }

        GetLogger().trace("Running TensorRT inference with ", inputs.size(), " input tensor(s).");

        CCudaDeviceScope device_scope(options_.device_id);
        const cudaStream_t stream = state_->stream->Get();
        // From here on a throw may leave copies queued on the persistent stream. The outputs
        // are declared first so the guard drains copies into them before they are released.
        std::vector<STensorBuffer> outputs(metadata_.outputs.size());
        const CFailedInferenceGuard failure_guard(*state_);

        const std::vector<const ptafdeploy::inference::STensorView*> ordered_inputs =
            ptafdeploy::inference::OrderInputViews(metadata_.inputs, inputs);
        for (size_t i = 0; i < metadata_.inputs.size(); ++i)
        {
            const ptafdeploy::inference::STensorDescriptor& expected_descriptor =
                metadata_.inputs[i];
            const ptafdeploy::inference::STensorView& input_view = *ordered_inputs[i];
            ptafdeploy::inference::ValidateHostTensorView(expected_descriptor, input_view,
                                                          "TensorRT");

            const nvinfer1::Dims input_dims =
                MakeTensorRtDims(input_view.descriptor.shape, expected_descriptor.name);
            if (!state_->context->setInputShape(expected_descriptor.name.c_str(), input_dims))
            {
                throw std::invalid_argument("TensorRT rejected runtime shape for input tensor: " +
                                            expected_descriptor.name);
            }

            STensorBinding& binding = state_->input_bindings[i];
            void* tensor_address = const_cast<void*>(input_view.data);
            if (!binding.host_location)
            {
                binding.device_buffer.EnsureCapacity(input_view.bytes,
                                                     options_.max_allocation_bytes);
                if (input_view.bytes > 0U)
                {
                    CCudaStream::Check(cudaMemcpyAsync(binding.device_buffer.Data(),
                                                       input_view.data, input_view.bytes,
                                                       cudaMemcpyHostToDevice, stream),
                                       "copy TensorRT input to device");
                }
                tensor_address = binding.device_buffer.Data();
            }

            if (!state_->context->setTensorAddress(expected_descriptor.name.c_str(),
                                                   tensor_address))
            {
                throw std::runtime_error("TensorRT rejected input tensor address: " +
                                         expected_descriptor.name);
            }
        }

        for (size_t i = 0; i < metadata_.outputs.size(); ++i)
        {
            STensorBinding& binding = state_->output_bindings[i];
            binding.mapped_bytes = 0;
            if (binding.output_allocator)
            {
                binding.output_allocator->beginCall();
                continue;
            }

            auto& descriptor = outputs[i].descriptor;
            descriptor = metadata_.outputs[i];
            descriptor.shape =
                ConvertDims(state_->context->getTensorShape(descriptor.name.c_str()));
            if (ptafdeploy::inference::HasDynamicShape(descriptor.shape))
            {
                if (binding.host_location)
                {
                    throw std::runtime_error("TensorRT output shape is unresolved for tensor: " +
                                             descriptor.name);
                }
                auto allocator = std::make_unique<COutputAllocator>(options_.device_id,
                                                                    options_.max_allocation_bytes);
                if (!state_->context->setOutputAllocator(descriptor.name.c_str(), allocator.get()))
                {
                    throw std::runtime_error("TensorRT rejected the output allocator for tensor: " +
                                             descriptor.name);
                }
                binding.output_allocator = std::move(allocator);
                continue;
            }

            const size_t bytes = ComputeByteCount(descriptor);
            CheckAllocationRequest(bytes, options_.max_allocation_bytes, "owned tensor buffer");
            const bool can_map = state_->can_map_large_outputs && !binding.host_location &&
                                 bytes >= kMappedOutputMinBytes;
            void* tensor_address = can_map ? binding.tryMapOutput(bytes) : nullptr;
            // Leave storage empty so the download loop skips mapped outputs.
            if (tensor_address == nullptr)
            {
                outputs[i].storage.resize(bytes);
                if (!binding.host_location)
                {
                    binding.device_buffer.EnsureCapacity(bytes, options_.max_allocation_bytes);
                }
                tensor_address =
                    binding.host_location ? outputs[i].data() : binding.device_buffer.Data();
            }

            if (!state_->context->setTensorAddress(descriptor.name.c_str(), tensor_address))
            {
                throw std::runtime_error("TensorRT rejected output tensor address: " +
                                         descriptor.name);
            }
            if (binding.mapped_bytes != 0U &&
                binding.device_buffer.CapacityBytes() >= kMappedOutputMinBytes)
            {
                binding.device_buffer = CDeviceBuffer{};
            }
        }

        if (!state_->context->enqueueV3(stream))
        {
            for (const STensorBinding& binding : state_->output_bindings)
            {
                if (binding.output_allocator != nullptr)
                {
                    binding.output_allocator->rethrowFailure();
                }
            }
            throw std::runtime_error("TensorRT enqueueV3 failed.");
        }

        for (size_t i = 0; i < outputs.size(); ++i)
        {
            const STensorBinding& binding = state_->output_bindings[i];
            const void* device_data = binding.device_buffer.Data();
            if (binding.output_allocator != nullptr)
            {
                outputs[i] = binding.output_allocator->makeResult(metadata_.outputs[i]);
                device_data = binding.output_allocator->data();
            }

            if (!binding.host_location && outputs[i].bytes() > 0U)
            {
                CCudaStream::Check(cudaMemcpyAsync(outputs[i].data(), device_data,
                                                   outputs[i].bytes(), cudaMemcpyDeviceToHost,
                                                   stream),
                                   "copy TensorRT output to host");
            }
        }

        CCudaStream::Check(cudaStreamSynchronize(stream), "synchronize TensorRT stream");
        for (size_t i = 0; i < outputs.size(); ++i)
        {
            if (const auto& binding = state_->output_bindings[i]; binding.mapped_bytes != 0U)
            {
                const auto* host = binding.mapped_host.get();
                outputs[i].storage.assign(host, host + binding.mapped_bytes);
            }
        }
        return outputs;
#else
        (void)inputs;
        ThrowNotImplemented();
#endif
    }

    std::string CInferenceManager_TensorRT_Engine::GetRuntimeVersion()
    {
#if defined(PTAFDEPLOY_ENABLE_TENSORRT)
        // TensorRT 10+ encodes MAJOR*10000 + MINOR*100 + PATCH; 8.x used MAJOR*1000.
        const int32_t version = getInferLibVersion();
        const int32_t major_scale = version >= 100000 ? 10000 : 1000;
        return std::to_string(version / major_scale) + "." +
               std::to_string((version % major_scale) / 100) + "." +
               std::to_string(version % 100);
#else
        return {};
#endif
    }

    bool CInferenceManager_TensorRT_Engine::IsRuntimeAvailable()
    {
#if defined(PTAFDEPLOY_ENABLE_TENSORRT)
        int device_count = 0;
        return cudaGetDeviceCount(&device_count) == cudaSuccess && device_count > 0;
#else
        return false;
#endif
    }

    void CInferenceManager_TensorRT_Engine::ThrowNotImplemented()
    {
        throw std::runtime_error("TensorRT standalone backend was not built: " +
                                 std::string(kTensorRtNotBuiltHint) + ".");
    }
} // namespace ptafdeploy::inference::tensorrt
