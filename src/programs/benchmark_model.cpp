/**
 * @file benchmark_model.cpp
 * @brief Generic model-facade inference benchmark for supported runtimes.
 *
 * The executable measures repeated `CModelFacade` inference with deterministic
 * zero-valued inputs through a selectable facade entry point. It accepts model
 * manifests or raw artifacts, keeps backend selection behind the facade's
 * runtime configuration, and reports the load time plus per-iteration latency
 * statistics.
 */

#include <inference/inference_common.h>
#include <inference/inference_config_parsing.h>
#include <inference/inference_tensor_parsing.h>
#include <inference/model_facade.h>
#include <utils/logging/CLogger.h>

#include <tclap/CmdLine.h>

#include <algorithm>
#include <chrono>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace
{
    namespace infer = ptafdeploy::inference;
    namespace logging = ptafdeploy::logging;

    /** @brief Return the process-wide logger configured from the environment once. */
    [[nodiscard]] logging::CLogger& GetLogger()
    {
        static logging::CLogger logger("benchmark_model", logging::ELogLevel::Info,
                                       logging::ELogColorMode::Disabled, std::clog, std::clog);
        static const bool environment_applied = logger.setLevelFromEnvironment();
        static_cast<void>(environment_applied);
        return logger;
    }

    /** @brief `CModelFacade` inference entry point timed by one benchmark run. */
    enum class EBenchmarkEntry
    {
        float_tensors,       ///< `InferFloatTensors` on owned float32 tensors.
        single_float_tensor, ///< `InferSingleFloatTensor` on the only float32 input.
        single_float_input,  ///< `InferSingleFloatInput` on flat values and a shape.
        tensors,             ///< `InferTensors` on a tuple of typed tensors.
        views                ///< `Infer` on non-owning views of typed tensors.
    };

    /**
     * @brief Return the command-line name of a benchmark entry point.
     * @param entry Entry point to name.
     * @return Stable `--entry` value, also printed as `entry=`.
     * @throws std::logic_error If `entry` is not a declared value.
     */
    [[nodiscard]] std::string ToString(const EBenchmarkEntry entry)
    {
        switch (entry)
        {
        case EBenchmarkEntry::float_tensors:
            return "float_tensors";
        case EBenchmarkEntry::single_float_tensor:
            return "single_float_tensor";
        case EBenchmarkEntry::single_float_input:
            return "single_float_input";
        case EBenchmarkEntry::tensors:
            return "tensors";
        case EBenchmarkEntry::views:
            return "views";
        }

        throw std::logic_error("Unsupported benchmark entry.");
    }

    /**
     * @brief Parse one `--entry` value.
     * @param name Command-line entry name.
     * @return Entry point whose name equals `name`.
     * @throws std::invalid_argument If `name` is not a supported entry name.
     */
    [[nodiscard]] EBenchmarkEntry ParseBenchmarkEntry(const std::string& name)
    {
        using enum EBenchmarkEntry;
        for (const EBenchmarkEntry entry :
             {float_tensors, single_float_tensor, single_float_input, tensors, views})
        {
            if (ToString(entry) == name)
            {
                return entry;
            }
        }

        throw std::invalid_argument("Unsupported --entry value: " + name +
                                    "; expected float_tensors, single_float_tensor, "
                                    "single_float_input, tensors or views.");
    }

    /** @brief Validated command-line state for one benchmark invocation. */
    struct SBenchmarkArgs
    {
        /** @brief Model manifest or raw supported artifact to load. */
        std::filesystem::path model_or_config_path{};

        /** @brief Backend-neutral runtime overrides. */
        infer::SRuntimeConfig runtime{};

        /** @brief Role assigned when loading a raw artifact. */
        infer::EModelRole role{infer::EModelRole::raw_tensor};

        /** @brief Optional concrete shape for the only model input. */
        std::vector<int64_t> single_input_shape_override{};

        /** @brief Facade entry point called in every iteration. */
        EBenchmarkEntry entry{EBenchmarkEntry::float_tensors};

        /** @brief Untimed iterations used to stabilize runtime state. */
        int warmup_iterations{3};

        /** @brief Timed inference iterations used for the reported statistics. */
        int iterations{20};

        /** @brief Whether explicit CLI values modify the manifest runtime policy. */
        bool runtime_overridden{false};

        /** @brief Whether an explicit CLI thread count modifies the runtime policy. */
        bool thread_counts_overridden{false};
    };

    /**
     * @brief Reject thread-count options for a model that resolves to the TensorRT backend.
     * @param runtime Runtime policy that loads, or has loaded, the model.
     * @param artifact_path Model artifact path; its extension decides an automatic artifact type.
     * @throws std::invalid_argument If the backend resolves to `tensorrt_engine`, or if an
     *         automatic artifact type meets an unsupported extension.
     */
    void RejectThreadCountsForTensorRt(const infer::SRuntimeConfig& runtime,
                                       const std::filesystem::path& artifact_path)
    {
        // Same precedence as run_inference: an explicit backend wins, then an
        // explicit artifact type, then the artifact extension.
        const infer::EModelArtifact resolved_artifact =
            runtime.artifact == infer::EModelArtifact::auto_artifact
                ? infer::DetectModelArtifact(artifact_path)
                : runtime.artifact;
        const bool uses_tensorrt = runtime.backend == infer::EInferenceBackend::tensorrt_engine ||
                                   (runtime.backend == infer::EInferenceBackend::auto_backend &&
                                    resolved_artifact == infer::EModelArtifact::tensorrt_engine);

        if (uses_tensorrt)
        {
            throw std::invalid_argument(
                "--intra-op-threads and --inter-op-threads apply to the onnxruntime backend only.");
        }
    }

    /**
     * @brief Declare, collect, and validate one benchmark command line.
     * @param argc Number of command-line arguments.
     * @param argv Command-line argument values owned by the process.
     * @return Validated benchmark state independent of TCLAP types.
     * @throws TCLAP::ExitException When help or version output requests an early exit.
     * @throws TCLAP::ArgException If TCLAP rejects an option or value.
     * @throws std::invalid_argument If iteration counts or semantic values are invalid.
     */
    [[nodiscard]] SBenchmarkArgs ParseArgs(const int argc, char** argv)
    {
        TCLAP::CmdLine command(
            "Benchmark supported model artifacts through CModelFacade with generated zero-valued "
            "inputs.",
            ' ', PTAFDEPLOY_CLI_VERSION);
        command.setExceptionHandling(false);

        // TCLAP owns collection and help text only; semantic role, runtime, and
        // tensor-shape parsing remains in installed inference APIs.
        TCLAP::UnlabeledValueArg<std::string> model_path(
            "model",
            "Path to a model manifest or supported raw artifact",
            true,
            "",
            "model.ptafmodel|model.onnx|model.engine",
            command);
        TCLAP::ValueArg<int> iterations(
            "",
            "iterations",
            "Number of timed inference iterations",
            false,
            20,
            "positive integer",
            command);
        TCLAP::ValueArg<int> warmup(
            "",
            "warmup",
            "Number of untimed warmup iterations",
            false,
            3,
            "non-negative integer",
            command);
        TCLAP::ValueArg<std::string> entry(
            "",
            "entry",
            "CModelFacade inference entry point to time",
            false,
            "float_tensors",
            "float_tensors|single_float_tensor|single_float_input|tensors|views",
            command);
        TCLAP::ValueArg<std::string> targets(
            "",
            "targets",
            "Comma-separated execution-target priority",
            false,
            "",
            "cpu,cuda,tensorrt",
            command);
        TCLAP::ValueArg<int> device(
            "",
            "device",
            "Non-negative runtime device index",
            false,
            0,
            "non-negative integer",
            command);
        TCLAP::ValueArg<int> intra_op_threads(
            "",
            "intra-op-threads",
            "Intra-operation threads; zero uses the default (onnxruntime backend only)",
            false,
            1,
            "non-negative integer",
            command);
        TCLAP::ValueArg<int> inter_op_threads(
            "",
            "inter-op-threads",
            "Inter-operation threads; zero uses the default (onnxruntime backend only)",
            false,
            1,
            "non-negative integer",
            command);
        TCLAP::SwitchArg no_fallback(
            "",
            "no-fallback",
            "Reject runtime fallback to a lower-priority target",
            command,
            false);
        TCLAP::ValueArg<int> tensor_rt_profile(
            "",
            "trt-profile",
            "TensorRT optimization-profile index",
            false,
            0,
            "non-negative integer",
            command);
        TCLAP::ValueArg<std::string> backend(
            "",
            "backend",
            "Inference backend override",
            false,
            "",
            "auto|onnxruntime|tensorrt_engine",
            command);
        TCLAP::ValueArg<std::string> artifact(
            "",
            "artifact",
            "Model artifact override",
            false,
            "",
            "auto|onnx|tensorrt_engine",
            command);
        TCLAP::ValueArg<std::string> role(
            "",
            "task",
            "Model task for raw artifacts",
            false,
            "",
            "raw_tensor|centroiding|object_detection|custom",
            command);
        TCLAP::ValueArg<std::string> input_shape(
            "",
            "input-shape",
            "Concrete shape override for a single model input",
            false,
            "",
            "d0,d1,...",
            command);

        command.parse(argc, argv);

        SBenchmarkArgs args;
        args.model_or_config_path = model_path.getValue();
        args.iterations = iterations.getValue();
        args.warmup_iterations = warmup.getValue();
        args.entry = ParseBenchmarkEntry(entry.getValue());

        if (args.iterations <= 0)
        {
            throw std::invalid_argument("--iterations must be positive.");
        }
        if (args.warmup_iterations < 0)
        {
            throw std::invalid_argument("--warmup must be non-negative.");
        }

        const bool is_manifest = args.model_or_config_path.extension() == ".ptafmodel";
        args.thread_counts_overridden = intra_op_threads.isSet() || inter_op_threads.isSet();
        args.runtime_overridden = targets.isSet() || device.isSet() || tensor_rt_profile.isSet() ||
                                  backend.isSet() || artifact.isSet() || no_fallback.getValue() ||
                                  args.thread_counts_overridden;
        if (args.runtime_overridden && is_manifest)
        {
            args.runtime = infer::ReadPtafModelRuntimeConfig(args.model_or_config_path.string());
        }

        // Apply only explicit runtime overrides so manifest defaults remain authoritative.
        if (targets.isSet())
        {
            args.runtime.execution_target_priority =
                infer::ParseExecutionTargetPriority(targets.getValue());
        }
        if (device.isSet())
        {
            args.runtime.SetDeviceId(device.getValue());
        }
        if (args.thread_counts_overridden)
        {
            // An unset thread count keeps the manifest or default value.
            const int intra_op_count = intra_op_threads.isSet()
                                           ? intra_op_threads.getValue()
                                           : args.runtime.GetIntraOpNumThreads();
            const int inter_op_count = inter_op_threads.isSet()
                                           ? inter_op_threads.getValue()
                                           : args.runtime.GetInterOpNumThreads();
            args.runtime.SetThreadCounts(intra_op_count, inter_op_count);
        }
        if (tensor_rt_profile.isSet())
        {
            args.runtime.SetTensorRtOptimizationProfileIndex(tensor_rt_profile.getValue());
        }
        if (backend.isSet())
        {
            args.runtime.backend = infer::ParseInferenceBackendName(backend.getValue());
        }
        if (artifact.isSet())
        {
            args.runtime.artifact = infer::ParseModelArtifactName(artifact.getValue());
        }
        if (no_fallback.getValue())
        {
            args.runtime.SetAllowFallback(false);
        }

        // Thread counts must not be silently ignored by the TensorRT backend. A raw
        // artifact is checked before loading; a manifest names its artifact only
        // once loaded, so main() checks it then.
        if (args.thread_counts_overridden && !is_manifest)
        {
            RejectThreadCountsForTensorRt(args.runtime, args.model_or_config_path);
        }

        if (role.isSet())
        {
            args.role = infer::ParseModelRoleName(role.getValue());
        }
        if (input_shape.isSet())
        {
            args.single_input_shape_override =
                infer::ParseTensorShape(input_shape.getValue(), "--input-shape");
        }

        return args;
    }

    /**
     * @brief Replace dynamic model dimensions with deterministic unit extents.
     * @param shape Model-declared dimensions using negative values for dynamic extents.
     * @return Concrete shape suitable for allocating a benchmark tensor.
     * @note Static dimensions are preserved exactly; each dynamic dimension becomes one.
     */
    [[nodiscard]] std::vector<int64_t> MakeConcreteShape(const std::vector<int64_t>& shape)
    {
        std::vector<int64_t> concrete_shape = shape;
        for (int64_t& dimension : concrete_shape)
        {
            if (dimension < 0)
            {
                dimension = 1;
            }
        }
        return concrete_shape;
    }

    /**
     * @brief Resolve the concrete benchmark shape of every model input.
     * @param contract Loaded role-level model contract in authoritative input order.
     * @param single_input_shape_override Optional concrete shape for a single-input model.
     * @return One concrete shape per input in model input order: the override when supplied,
     *         otherwise the model shape with unit dynamic extents.
     * @throws std::invalid_argument If an override is supplied for a multi-input model.
     */
    [[nodiscard]] std::vector<std::vector<int64_t>>
    ResolveInputShapes(const infer::SModelContract& contract,
                       const std::vector<int64_t>& single_input_shape_override)
    {
        if (single_input_shape_override.empty())
        {
            std::vector<std::vector<int64_t>> shapes;
            shapes.reserve(contract.inputs.size());
            for (const infer::STensorInfo& input_info : contract.inputs)
            {
                shapes.push_back(MakeConcreteShape(input_info.shape));
            }
            return shapes;
        }

        if (contract.inputs.size() != 1U)
        {
            throw std::invalid_argument(
                "--input-shape override is only supported for single-input models.");
        }
        return {single_input_shape_override};
    }

    /**
     * @brief Allocate deterministic zero-valued float inputs for a model contract.
     * @param contract Loaded role-level model contract in authoritative input order.
     * @param single_input_shape_override Optional concrete shape for a single-input model.
     * @param entry Float entry point the inputs are built for, named in errors.
     * @return Owned float tensors in model input order.
     * @throws std::invalid_argument If an override is supplied for a multi-input model, or if
     *         an input is not float32.
     * @throws std::overflow_error If a resolved tensor element count exceeds host capacity.
     */
    [[nodiscard]] std::vector<infer::SFloatTensor>
    MakeZeroFloatInputs(const infer::SModelContract& contract,
                        const std::vector<int64_t>& single_input_shape_override,
                        const EBenchmarkEntry entry)
    {
        std::vector<std::vector<int64_t>> shapes =
            ResolveInputShapes(contract, single_input_shape_override);

        std::vector<infer::SFloatTensor> inputs;
        inputs.reserve(contract.inputs.size());
        for (size_t input_index = 0U; input_index < contract.inputs.size(); ++input_index)
        {
            const infer::STensorInfo& input_info = contract.inputs[input_index];
            if (input_info.dtype != "float32")
            {
                throw std::invalid_argument("Input '" + input_info.name + "' is " +
                                            input_info.dtype + "; --entry " + ToString(entry) +
                                            " needs float32 inputs. Use --entry tensors or "
                                            "--entry views.");
            }

            const size_t element_count = infer::ComputeElementCount(shapes[input_index]);
            inputs.emplace_back(input_info.name, std::move(shapes[input_index]),
                                std::vector<float>(element_count, 0.0F));
        }

        return inputs;
    }

    /**
     * @brief Allocate the zero-valued float input of a single-input model.
     * @param contract Loaded role-level model contract.
     * @param single_input_shape_override Optional concrete shape for the input.
     * @param entry Single-input entry point the input is built for, named in errors.
     * @return Owned float tensor for the only model input.
     * @throws std::invalid_argument If the model does not have exactly one input, or if the
     *         input is not float32.
     * @throws std::overflow_error If the resolved element count exceeds host capacity.
     */
    [[nodiscard]] infer::SFloatTensor
    MakeSingleZeroFloatInput(const infer::SModelContract& contract,
                             const std::vector<int64_t>& single_input_shape_override,
                             const EBenchmarkEntry entry)
    {
        if (contract.inputs.size() != 1U)
        {
            throw std::invalid_argument("--entry " + ToString(entry) +
                                        " needs a model with exactly one input; this model has " +
                                        std::to_string(contract.inputs.size()) +
                                        ". Use --entry float_tensors, tensors or views.");
        }

        return std::move(MakeZeroFloatInputs(contract, single_input_shape_override, entry).front());
    }

    /**
     * @brief Map a contract dtype name to its tensor element type.
     * @param input_info Model input metadata carrying a dtype name such as `int64`.
     * @return Element type whose metadata name equals the input dtype.
     * @throws std::runtime_error If the dtype name is not a known element type.
     */
    [[nodiscard]] infer::ETensorElementType
    ParseTensorElementType(const infer::STensorInfo& input_info)
    {
        using enum infer::ETensorElementType;
        for (const infer::ETensorElementType dtype :
             {boolean, uint8, int8, uint16, int16, uint32, int32, uint64, int64, float16, bfloat16,
              float32, float64})
        {
            if (infer::ToString(dtype) == input_info.dtype)
            {
                return dtype;
            }
        }

        throw std::runtime_error("Input '" + input_info.name + "' has unknown dtype '" +
                                 input_info.dtype + "'.");
    }

    /**
     * @brief Allocate deterministic zero-valued inputs of each input's model dtype.
     * @param contract Loaded role-level model contract in authoritative input order.
     * @param single_input_shape_override Optional concrete shape for a single-input model.
     * @return Owned typed tensors in model input order.
     * @throws std::invalid_argument If an override is supplied for a multi-input model.
     * @throws std::runtime_error If an input dtype is unknown or its buffer exceeds the limit.
     * @throws std::overflow_error If a resolved tensor byte count exceeds host capacity.
     */
    [[nodiscard]] std::vector<infer::STensorBuffer>
    MakeZeroTypedInputs(const infer::SModelContract& contract,
                        const std::vector<int64_t>& single_input_shape_override)
    {
        std::vector<std::vector<int64_t>> shapes =
            ResolveInputShapes(contract, single_input_shape_override);

        // Owned buffers start zero-filled; all-zero bits encode zero, false, or +0.0 for
        // every element type, including float16 and bfloat16.
        std::vector<infer::STensorBuffer> inputs;
        inputs.reserve(contract.inputs.size());
        for (size_t input_index = 0U; input_index < contract.inputs.size(); ++input_index)
        {
            const infer::STensorInfo& input_info = contract.inputs[input_index];
            inputs.push_back(infer::MakeOwnedTensorBuffer(
                infer::STensorDescriptor{.name = input_info.name,
                                         .dtype = ParseTensorElementType(input_info),
                                         .shape = std::move(shapes[input_index]),
                                         .location = infer::EMemoryLocation::host},
                contract.runtime.max_allocation_bytes));
        }

        return inputs;
    }

    /**
     * @brief Return the time elapsed since a steady-clock instant.
     * @param start_time Earlier steady-clock instant.
     * @return Elapsed time in milliseconds.
     */
    [[nodiscard]] double ElapsedMilliseconds(const std::chrono::steady_clock::time_point start_time)
    {
        const std::chrono::duration<double, std::milli> elapsed =
            std::chrono::steady_clock::now() - start_time;
        return elapsed.count();
    }

    /**
     * @brief Run untimed warmup calls, then time each benchmark call individually.
     * @tparam TInferOnce Callable that runs one facade inference on prebuilt inputs.
     * @param infer_once Inference call to repeat.
     * @param args Validated benchmark state supplying the warmup and timed iteration counts.
     * @return Per-call latencies in milliseconds, in run order.
     * @throws std::exception Whatever `infer_once` throws.
     */
    template <std::invocable TInferOnce>
    [[nodiscard]] std::vector<double> TimeIterations(const TInferOnce& infer_once,
                                                     const SBenchmarkArgs& args)
    {
        // Keep runtime initialization and cache effects outside the timed region.
        for (int i = 0; i < args.warmup_iterations; ++i)
        {
            infer_once();
        }

        // Reserve up front so the timed loop allocates only inside inference itself.
        std::vector<double> samples_ms;
        samples_ms.reserve(static_cast<size_t>(args.iterations));
        for (int i = 0; i < args.iterations; ++i)
        {
            const auto start_time = std::chrono::steady_clock::now();
            infer_once();
            samples_ms.push_back(ElapsedMilliseconds(start_time));
        }

        return samples_ms;
    }

    /**
     * @brief Build the inputs of the selected entry point once and time its facade calls.
     * @param model Loaded model facade.
     * @param contract Loaded role-level model contract in authoritative input order.
     * @param args Validated benchmark state selecting the entry point and iteration counts.
     * @return Per-call latencies in milliseconds, in run order.
     * @throws std::invalid_argument If the model inputs do not suit the entry point.
     * @throws std::exception When input construction or facade inference fails.
     */
    [[nodiscard]] std::vector<double> BenchmarkEntry(const infer::CModelFacade& model,
                                                     const infer::SModelContract& contract,
                                                     const SBenchmarkArgs& args)
    {
        const std::vector<int64_t>& shape_override = args.single_input_shape_override;
        switch (args.entry)
        {
        case EBenchmarkEntry::float_tensors:
        {
            const std::vector<infer::SFloatTensor> inputs =
                MakeZeroFloatInputs(contract, shape_override, args.entry);
            return TimeIterations([&] { static_cast<void>(model.InferFloatTensors(inputs)); },
                                  args);
        }
        case EBenchmarkEntry::single_float_tensor:
        {
            const infer::SFloatTensor input =
                MakeSingleZeroFloatInput(contract, shape_override, args.entry);
            return TimeIterations([&] { static_cast<void>(model.InferSingleFloatTensor(input)); },
                                  args);
        }
        case EBenchmarkEntry::single_float_input:
        {
            const infer::SFloatTensor input =
                MakeSingleZeroFloatInput(contract, shape_override, args.entry);
            return TimeIterations(
                [&] { static_cast<void>(model.InferSingleFloatInput(input.values, input.shape)); },
                args);
        }
        case EBenchmarkEntry::tensors:
        {
            const infer::CTensorTuple inputs(MakeZeroTypedInputs(contract, shape_override));
            return TimeIterations([&] { static_cast<void>(model.InferTensors(inputs)); }, args);
        }
        case EBenchmarkEntry::views:
        {
            // The owned buffers outlive every timed call that borrows them through views.
            const std::vector<infer::STensorBuffer> buffers =
                MakeZeroTypedInputs(contract, shape_override);
            std::vector<infer::STensorView> views;
            views.reserve(buffers.size());
            for (const infer::STensorBuffer& buffer : buffers)
            {
                views.push_back(buffer.AsView());
            }
            return TimeIterations([&] { static_cast<void>(model.Infer(views)); }, args);
        }
        }

        throw std::logic_error("Unsupported benchmark entry.");
    }

    /** @brief Order statistics and mean of the timed iterations. */
    struct SLatencySummary
    {
        /** @brief Fastest iteration in milliseconds. */
        double min_ms{0.0};

        /** @brief Middle iteration, or the mean of the two middle ones, in milliseconds. */
        double median_ms{0.0};

        /** @brief Nearest-rank 95th-percentile iteration in milliseconds. */
        double p95_ms{0.0};

        /** @brief Slowest iteration in milliseconds. */
        double max_ms{0.0};

        /** @brief Mean iteration in milliseconds. */
        double avg_ms{0.0};
    };

    /**
     * @brief Summarize per-iteration latencies.
     * @param samples_ms Per-iteration latencies in milliseconds, consumed by sorting.
     * @return Minimum, median, 95th percentile, maximum, and mean.
     * @throws std::invalid_argument If `samples_ms` is empty.
     * @note The median averages the two middle samples of an even count; the 95th
     *       percentile is the sample at nearest rank ceil(0.95 n).
     */
    [[nodiscard]] SLatencySummary SummarizeLatencies(std::vector<double> samples_ms)
    {
        if (samples_ms.empty())
        {
            throw std::invalid_argument("A latency summary needs at least one sample.");
        }

        std::ranges::sort(samples_ms);
        const size_t count = samples_ms.size();
        const size_t middle = count / 2U;
        const double median_ms = count % 2U == 0U
                                     ? 0.5 * (samples_ms[middle - 1U] + samples_ms[middle])
                                     : samples_ms[middle];
        // Integer arithmetic keeps the nearest rank ceil(95 n / 100) exact for every count.
        const size_t p95_rank = ((95U * count) + 99U) / 100U;
        const double sum_ms = std::accumulate(samples_ms.begin(), samples_ms.end(), 0.0);

        return {.min_ms = samples_ms.front(),
                .median_ms = median_ms,
                .p95_ms = samples_ms[p95_rank - 1U],
                .max_ms = samples_ms.back(),
                .avg_ms = sum_ms / static_cast<double>(count)};
    }
} // namespace

/**
 * @brief Load a model-role configuration and report timed facade inference.
 * @param argc Number of command-line arguments.
 * @param argv Command-line argument values.
 * @return Zero on successful benchmarking, nonzero on invalid input/runtime failure.
 */
int main(const int argc, char** argv)
{
    try
    {
        const SBenchmarkArgs args = ParseArgs(argc, argv);
        GetLogger().info("Loading benchmark artifact: ", args.model_or_config_path.string());

        infer::CModelFacade model;

        // Manifests retain their runtime policy unless at least one explicit
        // command-line override was supplied. Raw artifacts always require a role.
        // The load time covers whichever facade load variant runs.
        const auto load_start_time = std::chrono::steady_clock::now();
        if (args.model_or_config_path.extension() == ".ptafmodel")
        {
            if (args.runtime_overridden)
            {
                model.LoadModelConfigWithRuntimeConfig(args.model_or_config_path.string(),
                                                       args.runtime);
            }
            else
            {
                model.LoadModelConfig(args.model_or_config_path.string());
            }
        }
        else
        {
            model.LoadModelWithRoleAndRuntimeConfig(args.model_or_config_path.string(), args.role,
                                                    args.runtime);
        }
        const double load_ms = ElapsedMilliseconds(load_start_time);

        const infer::SModelContract contract = model.GetContract();
        GetLogger().debug("Resolved task=", contract.role, ", inputs=", contract.inputs.size(),
                          ", outputs=", contract.outputs.size());

        // Manifests resolve their artifact path only through loading; raw artifacts
        // were already checked before loading, so this rejects manifests only.
        if (args.thread_counts_overridden)
        {
            RejectThreadCountsForTensorRt(contract.runtime, contract.artifact_path);
        }

        const SLatencySummary latency = SummarizeLatencies(BenchmarkEntry(model, contract, args));

        std::cout << "task=" << contract.role << '\n';
        std::cout << "backend=" << contract.backend_detail << '\n';
        std::cout << "entry=" << ToString(args.entry) << '\n';
        std::cout << "inputs=" << contract.inputs.size() << '\n';
        std::cout << "outputs=" << contract.outputs.size() << '\n';
        std::cout << "warmup_iterations=" << args.warmup_iterations << '\n';
        std::cout << "iterations=" << args.iterations << '\n';
        std::cout << "load_ms=" << load_ms << '\n';
        std::cout << "min_ms=" << latency.min_ms << '\n';
        std::cout << "median_ms=" << latency.median_ms << '\n';
        std::cout << "p95_ms=" << latency.p95_ms << '\n';
        std::cout << "max_ms=" << latency.max_ms << '\n';
        std::cout << "avg_ms=" << latency.avg_ms << '\n';
    }
    catch (const TCLAP::ExitException& exit_request)
    {
        return exit_request.getExitStatus();
    }
    catch (const TCLAP::ArgException& error)
    {
        GetLogger().error("Invalid command line: ", error.error(), " for ", error.argId());
        return 1;
    }
    catch (const std::exception& error)
    {
        GetLogger().error(error.what());
        return 1;
    }

    return 0;
}
