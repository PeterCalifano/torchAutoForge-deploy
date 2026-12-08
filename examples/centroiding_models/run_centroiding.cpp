/**
 * @file run_centroiding.cpp
 * @brief Run independent image frames through a centroiding model with optional JSON output.
 *
 * The executable owns command-line collection, sequence orchestration, and
 * stable textual output. Model execution remains behind `CModelFacade`, while
 * example-side helpers own the selected model's grayscale and coordinate
 * semantics.
 */

#include "centroiding_adapter.h"
#include <chrono>
#include <memory>
#include <utils/filesystem.h>
#include <utils/images/images.h>

#include <inference/inference_config_parsing.h>
#include <inference/model_facade.h>
#include <utils/inference_output/inference_output.h>
#include <utils/logging/CLogger.h>

#include <opencv2/imgcodecs.hpp>
#include <tclap/CmdLine.h>

#include <exception>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace
{
    namespace demo = ptafdeploy::examples::centroiding_models;
    namespace fs = std::filesystem;
    namespace infer = ptafdeploy::inference;
    namespace out = ptafdeploy::utils::inference_output;
    namespace logging = ptafdeploy::logging;

    /** @brief Return the process-wide logger configured from the environment once. */
    [[nodiscard]] logging::CLogger& GetLogger()
    {
        // Diagnostics go to std::clog, so stdout carries only the key=value result lines.
        static logging::CLogger logger("run_centroiding", logging::ELogLevel::Info,
                                       logging::ELogColorMode::Disabled, std::clog, std::clog);
        static const bool environment_applied = logger.setLevelFromEnvironment();
        static_cast<void>(environment_applied);
        return logger;
    }

    /** @brief Validated command-line state for one image or sequence invocation. */
    struct SArguments
    {
        /** @brief Centroiding `.ptafmodel` manifest or raw `.onnx` artifact. */
        fs::path model_path{};

        /** @brief One image or directory, decoded frame by frame into uint8 grayscale. */
        fs::path image_path{};
        /** @brief Optional new or empty output directory. */
        fs::path output_path{};
        /** @brief Whether annotated images accompany the JSON report. */
        bool overlays{false};

        /** @brief Backend-neutral runtime used for raw models or explicit overrides. */
        infer::SRuntimeConfig runtime{};

        /** @brief Whether explicit CLI runtime values modify the manifest policy. */
        bool runtime_overridden{false};
    };

    /**
     * @brief Declare, collect, and validate one centroiding command line.
     * @param argc Number of command-line arguments.
     * @param argv Command-line argument values owned by the process.
     * @return Validated invocation state independent of TCLAP types.
     * @throws TCLAP::ExitException When help or version output requests an early exit.
     * @throws TCLAP::ArgException If TCLAP rejects an option or value.
     * @throws std::invalid_argument If a runtime value violates the public contract.
     */
    [[nodiscard]] SArguments ParseArguments(const int argc, char** argv)
    {
        TCLAP::CmdLine command(
            "Run an image or directory through an image-only centroiding model. The model may be a "
            "role manifest or a raw ONNX artifact; image decoding, grayscale conversion, "
            "resize, and unit scaling are handled by this integration.",
            ' ', PTAFDEPLOY_CLI_VERSION);
        // TCLAP throws instead of printing and calling exit(), so main() chooses the exit code.
        command.setExceptionHandling(false);

        // TCLAP remains private to argument collection. Runtime target parsing
        // uses the same backend-neutral API as manifests and other programs.
        TCLAP::UnlabeledValueArg<std::string> model_path(
            "model", "Path to a centroiding manifest or raw ONNX artifact", true, "",
            "model.ptafmodel|model.onnx", command);
        TCLAP::UnlabeledValueArg<std::string> image_path(
            "input_path", "Path to one image or a directory of images", true, "", "image.png",
            command);
        TCLAP::ValueArg<std::string> targets("", "targets",
                                             "Comma-separated execution-target priority override",
                                             false, "", "cpu,cuda,tensorrt", command);
        TCLAP::ValueArg<int> device("", "device", "Non-negative runtime device index override",
                                    false, 0, "non-negative integer", command);
        TCLAP::ValueArg<int> intra_op_threads(
            "", "intra-op-threads", "Runtime intra-operation threads; zero uses its default", false,
            1, "non-negative integer", command);
        TCLAP::ValueArg<int> inter_op_threads(
            "", "inter-op-threads", "Runtime inter-operation threads; zero uses its default", false,
            1, "non-negative integer", command);
        TCLAP::SwitchArg no_fallback("", "no-fallback",
                                     "Reject fallback below the requested execution targets",
                                     command, false);

        TCLAP::ValueArg<std::string> output_path("", "output", "New or empty results directory",
                                                 false, "", "PATH", command);
        TCLAP::SwitchArg overlays("", "overlays", "Save original-resolution crosshairs", command,
                                  false);
        command.parse(argc, argv);
        // Overlays are written under the output directory, so they need --output.
        if (overlays.getValue() && output_path.getValue().empty())
            throw std::invalid_argument("--overlays requires --output");

        SArguments arguments;
        arguments.model_path = model_path.getValue();
        arguments.image_path = image_path.getValue();
        arguments.output_path = output_path.getValue();
        arguments.overlays = overlays.getValue();
        // Any runtime option switches loading to an explicit runtime configuration. Without
        // one, a manifest keeps its own runtime policy.
        arguments.runtime_overridden = targets.isSet() || device.isSet() ||
                                       intra_op_threads.isSet() || inter_op_threads.isSet() ||
                                       no_fallback.getValue();

        // Build the runtime configuration that LoadModel passes to the facade. A raw ONNX
        // model has no manifest, so it starts from the defaults with one intra-op and one
        // inter-op thread. A manifest with overrides starts from its own runtime policy,
        // because the facade replaces the whole policy. Then only explicitly supplied fields
        // change. A manifest without overrides leaves this value unused.
        if (arguments.model_path.extension() != ".ptafmodel")
        {
            arguments.runtime.SetThreadCounts(1, 1);
            arguments.runtime.SetLogId("run_centroiding");
        }
        else if (arguments.runtime_overridden)
        {
            arguments.runtime = infer::ReadPtafModelRuntimeConfig(arguments.model_path.string());
        }
        if (device.isSet())
        {
            arguments.runtime.SetDeviceId(device.getValue());
        }
        if (intra_op_threads.isSet() || inter_op_threads.isSet())
        {
            arguments.runtime.SetThreadCounts(
                intra_op_threads.isSet() ? intra_op_threads.getValue()
                                        : arguments.runtime.intra_op_num_threads,
                inter_op_threads.isSet() ? inter_op_threads.getValue()
                                        : arguments.runtime.inter_op_num_threads);
        }
        if (no_fallback.getValue())
        {
            arguments.runtime.SetAllowFallback(false);
        }
        if (targets.isSet())
        {
            arguments.runtime.execution_target_priority =
                infer::ParseExecutionTargetPriority(targets.getValue());
        }

        return arguments;
    }

    /**
     * @brief Load a manifest or raw ONNX through the role-level facade.
     * @param arguments Validated model path and runtime policy.
     * @param model Facade populated only if model loading succeeds.
     * @throws std::exception If the artifact, manifest, or runtime is invalid.
     */
    void LoadModel(const SArguments& arguments, infer::CModelFacade& model)
    {
        const std::string extension = arguments.model_path.extension().string();
        if (extension == ".ptafmodel")
        {
            // A manifest declares the role, the artifact and the runtime policy. With CLI
            // overrides, the merged configuration from ParseArguments replaces that policy.
            if (arguments.runtime_overridden)
            {
                model.LoadModelConfigWithRuntimeConfig(arguments.model_path.string(),
                                                       arguments.runtime);
            }
            else
            {
                model.LoadModelConfig(arguments.model_path.string());
            }
            return;
        }
        // A raw ONNX file has no manifest, so the caller states the role and the runtime.
        if (extension == ".onnx")
        {
            model.LoadModelWithRoleAndRuntimeConfig(
                arguments.model_path.string(), infer::EModelRole::centroiding, arguments.runtime);
            return;
        }

        throw std::invalid_argument("Centroiding expects a .ptafmodel manifest or .onnx artifact.");
    }

    /**
     * @brief Format tensor dimensions as a stable bracketed list.
     * @param shape Dimensions in logical tensor order.
     * @return Text such as `[1,1,1536,2048]`.
     */
    [[nodiscard]] std::string FormatShape(const std::vector<int64_t>& shape)
    {
        std::ostringstream stream;
        stream << '[';
        for (size_t index = 0U; index < shape.size(); ++index)
        {
            if (index != 0U)
            {
                stream << ',';
            }
            stream << shape[index];
        }
        stream << ']';
        return stream.str();
    }

    /**
     * @brief Print stable model, image, and centroid result fields to stdout.
     * @param model Loaded centroiding facade.
     * @param input Prepared model input tensor.
     * @param output Raw normalized centroid output.
     * @param image_size Original decoded image extent.
     * @param result Validated centroid in all supported coordinate spaces.
     */
    void PrintResult(const infer::CModelFacade& model, const infer::SFloatTensor& input,
                     const infer::SFloatTensor& output, const cv::Size image_size,
                     const demo::SCentroidResult& result)
    {
        // One key=value pair per line. The README documents these names; keep them stable.
        std::cout << std::setprecision(9) << "task=" << model.GetRole() << '\n'
                  << "backend=" << model.GetBackendDetail() << '\n'
                  << "input_name=" << input.name << '\n'
                  << "input_shape=" << FormatShape(input.shape) << '\n'
                  << "image_size=[" << image_size.width << ',' << image_size.height << "]\n"
                  << "output_name=" << output.name << '\n'
                  << "output_shape=" << FormatShape(output.shape) << '\n'
                  << "centroid.normalized_x=" << result.normalized.x << '\n'
                  << "centroid.normalized_y=" << result.normalized.y << '\n'
                  << "centroid.model_input_x_px=" << result.model_input_pixels.x << '\n'
                  << "centroid.model_input_y_px=" << result.model_input_pixels.y << '\n'
                  << "centroid.original_x_px=" << result.original_image_pixels.x << '\n'
                  << "centroid.original_y_px=" << result.original_image_pixels.y << '\n';
    }
} // namespace

/**
 * @brief Run independent frames through a facade-backed centroiding model.
 * @param argc Number of command-line arguments.
 * @param argv Command-line argument values.
 * @return Zero on success or after --help or --version. One when TCLAP rejects the command
 *         line or std::invalid_argument is thrown before the model has loaded. Two for any other
 *         failure, including every failure after the model has loaded.
 */
int main(const int argc, char** argv)
{
    // The inner try records a failure in the report. The handlers at the end of main map
    // exception types to the exit codes listed above.
    try
    {
        const SArguments arguments = ParseArguments(argc, argv);
        // Select the frames once, before any output is written. A directory is read
        // non-recursively in natural filename order. An empty selection throws
        // std::invalid_argument.
        const auto frames = ptafdeploy::utils::SelectFramePaths(arguments.image_path);
        // The report exists only with --output. It is declared outside the inner try so the
        // inner catch block can still publish a failure.
        std::unique_ptr<out::CReport> report;
        if (!arguments.output_path.empty())
        {
            // PrepareOutput reserves a new or empty directory that does not contain the input.
            // The CReport constructor then publishes an initial incomplete predictions.json,
            // so a valid report exists even if the model fails to load.
            out::PrepareOutput(arguments.output_path, arguments.image_path);
            report = std::make_unique<out::CReport>(
                arguments.output_path,
                demo::RunMetadata(arguments.image_path, frames.size(), arguments.model_path));
        }
        // The catch block reads these three values. index equals frames.size() outside the
        // frame loop, which marks a failure that belongs to no frame. stage is set before each
        // step, so an exception from that step is reported under its name. model_loaded
        // selects the exit-code path.
        size_t index = frames.size();
        auto stage = infer::EReportStage::model_load;
        bool model_loaded = false;
        try
        {
            // The facade owns the backend session and the model contract. It lives in this block
            // only, so it is destroyed before the catch block runs.
            infer::CModelFacade model;
            LoadModel(arguments, model);
            model_loaded = true;
            stage = infer::EReportStage::metadata;
            // GetContract returns a copy of the role, runtime, backend and tensor descriptors.
            // The report stores it before the centroiding checks below, so a report for a
            // rejected model still shows what the model declared. ParseJson turns the serialized
            // text into a JSON tree that replaces the null "model" field from RunMetadata.
            const auto contract = model.GetContract();
            if (report)
            {
                report->metadata.fields.at("model") =
                    out::ParseJson(infer::SerializeModelContractJson(contract));
            }
            // This demo supports image-only models. Models with a prior-vector input need a
            // separate adapter. The model is already loaded, so this failure exits with 2.
            if (contract.role != infer::EModelRole::centroiding || contract.inputs.size() != 1U ||
                contract.outputs.size() != 1U)
            {
                throw std::invalid_argument("Centroiding requires one image input and one output");
            }
            // input_info refers into the local contract copy, which lives until this try block
            // ends. PrepareImageTensor checks its dtype and shape.
            const auto& input_info = contract.inputs.front();
            if (arguments.overlays)
            {
                // The overlay directory is created once, before the first frame. A failure here
                // records a null frame index.
                stage = infer::EReportStage::output_directory;
                fs::create_directory(arguments.output_path / "overlays");
            }
            // Each frame is an independent batch-one inference. The first failure stops the run;
            // frames appended before it stay in the report.
            for (index = 0; index < frames.size(); ++index)
            {
                // Decode to unsigned 8-bit grayscale, the format PrepareImageTensor accepts. Decode
                // throws std::runtime_error when the file cannot be decoded.
                stage = infer::EReportStage::decode;
                const auto& source = frames[index];
                const cv::Mat image =
                    ptafdeploy::utils::images::Decode(source, cv::IMREAD_GRAYSCALE);
                if (image.empty())
                    throw std::runtime_error("Cannot decode image: " + source.string());
                // Resize to the model input H x W, scale samples by 1/255 and build an owned
                // [1,1,H,W] float32 tensor named after the model input.
                stage = infer::EReportStage::preprocessing;
                const auto input = demo::PrepareImageTensor(image, input_info);
                // inference_ms times only the facade call, including facade overhead.
                // Preprocessing, overlays and report IO are excluded. The first frame may include
                // runtime initialization.
                stage = infer::EReportStage::inference;
                const auto start = std::chrono::steady_clock::now();
                const auto output = model.InferSingleFloatTensor(input);
                const double duration = std::chrono::duration<double, std::milli>(
                                            std::chrono::steady_clock::now() - start)
                                            .count();
                // The prepared tensor has the concrete shape [1,1,H,W]: shape[3] is the model input
                // width and shape[2] its height. DecodeCentroid maps the normalized output into
                // model-input pixels and original-image pixels.
                stage = infer::EReportStage::decoding_output;
                const auto result = demo::DecodeCentroid(
                    output,
                    cv::Size{static_cast<int>(input.shape[3]), static_cast<int>(input.shape[2])},
                    image.size());
                // The console result is printed for every frame, with or without --output.
                std::cout << "frame.index=" << index
                          << "\nframe.source=" << source.filename().string()
                          << "\ninference_ms=" << duration << '\n';
                PrintResult(model, input, output, image.size(), result);
                std::string overlay;
                if (arguments.overlays)
                {
                    // Overlay names start with the zero-padded frame index, so they sort in
                    // frame order and stay unique when two sources share a stem. The report
                    // stores the path relative to the output directory.
                    stage = infer::EReportStage::overlay;
                    std::ostringstream name;
                    name << "overlays/" << std::setfill('0') << std::setw(6) << index << '_'
                         << source.stem().string() << ".png";
                    overlay = name.str();
                    demo::SaveOverlay(source, arguments.output_path / overlay, result,
                                      image.size());
                }
                // Append writes the record to the report's disk spool. Only committed records
                // appear in the published report.
                stage = infer::EReportStage::report;
                if (report)
                    report->Append(demo::FrameRecord(index, source.filename(), image.size(), output,
                                                     result, duration, overlay));
            }
            // Every frame succeeded: replace predictions.json atomically with status complete.
            if (report)
                report->Publish(true);
        }
        catch (const std::exception& error)
        {
            // Publish the report as incomplete so a reader can tell a partial run from a full one.
            // It keeps the frames appended so far and adds an error object with the stage, the
            // message, and the frame index and source when a frame failed.
            const auto stage_name = infer::ReportStageName(stage);
            if (report)
            {
                const bool frame_failed = index < frames.size();
                const out::SJsonValue failure = out::SJsonValue::Object{
                    {"stage", stage_name},
                    {"message", error.what()},
                    {"frame_index", frame_failed ? out::SJsonValue(index) : out::SJsonValue{}},
                    {"source", frame_failed ? out::SJsonValue(frames[index].filename().string())
                                            : out::SJsonValue{}}};
                try
                {
                    // Publication can fail too, for example on a disk error. Log it and keep
                    // the original error for the exit code. The previous incomplete report and
                    // the spool files stay in the output directory.
                    report->Publish(false, failure);
                }
                catch (const std::exception& publication)
                {
                    GetLogger().error("Report publication failed: ", publication.what(),
                                      "; retained report/spool under ",
                                      arguments.output_path.string());
                }
            }
            // Before the model loads, rethrow so the outer handlers choose the exit code from the
            // exception type, as for argument errors: std::invalid_argument gives 1, anything
            // else 2. After loading, every failure returns 2, including std::invalid_argument from
            // the contract check or preprocessing.
            if (!model_loaded)
            {
                throw;
            }
            GetLogger().error("Centroiding failed at ", stage_name, ": ", error.what());
            return 2;
        }
        return 0;
    }
    catch (const TCLAP::ExitException& exit_request)
    {
        // --help and --version end parsing early; TCLAP supplies the exit status.
        return exit_request.getExitStatus();
    }
    catch (const TCLAP::ArgException& error)
    {
        GetLogger().error("Invalid command line: ", error.error(), " for ", error.argId());
        return 1;
    }
    catch (const std::invalid_argument& error)
    {
        // Invalid user input: option values, paths, manifests, or an empty frame selection.
        GetLogger().error("Invalid input: ", error.what());
        return 1;
    }
    catch (const std::exception& error)
    {
        GetLogger().error("Centroiding failed: ", error.what());
        return 2;
    }
}
