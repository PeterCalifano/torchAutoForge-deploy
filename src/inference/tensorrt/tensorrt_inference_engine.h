/**
 * @file tensorrt_inference_engine.h
 * @brief Optional serialized TensorRT engine runtime interface.
 */

#pragma once

#include <filesystem>
#include <inference/inference_common.h>

#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace ptafdeploy::inference::tensorrt
{
    namespace fs = std::filesystem;
    struct STensorRtState;

    /**
     * @brief Standalone TensorRT serialized-engine backend.
     *
     * Supports `.engine`/`.plan` artifacts when `ENABLE_TENSORRT=ON`. The
     * backend intentionally stays separate from ORT TensorRT Execution Provider
     * support; ORT provider selection remains inside the ORT backend.
     *
     * Runtime options cover CUDA device id and TensorRT optimization-profile
     * selection. DLA and engine-build precision policy are outside the qualified
     * contract. Host-staged I/O uses reusable CUDA buffers. Device outputs whose
     * shape depends on input values are returned with their per-call shape.
     *
     * Load requires dense scalar LINEAR storage for every port in the selected
     * profile. Device bindings support empty tensors.
     */
    class CInferenceManager_TensorRT_Engine
    {
      public:
        /** @brief Construct an unloaded TensorRT backend. */
        CInferenceManager_TensorRT_Engine();
        /**
         * @brief Construct the backend and load a serialized TensorRT engine.
         * @param model_path Existing serialized TensorRT engine path.
         * @param options Device and optimization-profile selections.
         * @throws std::exception When TensorRT support is unavailable or engine
         *         validation/deserialization fails.
         */
        explicit CInferenceManager_TensorRT_Engine(
            const fs::path& model_path,
            const ptafdeploy::inference::SInferenceOptions& options = {});
        /** @brief Release the TensorRT execution state and CUDA buffers. */
        ~CInferenceManager_TensorRT_Engine();

        /**
         * @brief Load a serialized `.engine` or `.plan` artifact.
         * @note Failure preserves the previous model, metadata, and inference state.
         * An empty target list uses CUDA. With fallback disabled, the first target
         * must be CUDA or TensorRT. With fallback enabled, incompatible leading
         * targets may be skipped; backend metadata reports the selected target.
         * Load and inference restore the calling thread's CUDA device on exit.
         * Load is serialized with inference; callers must synchronize metadata reads.
         * @param model_path Existing serialized TensorRT engine path.
         * @param options Device and optimization-profile selections.
         * @throws std::exception When TensorRT is not built or loading fails.
         */
        void LoadModel(const fs::path& model_path,
                       const ptafdeploy::inference::SInferenceOptions& options = {});

        /** @brief Return metadata extracted during the latest successful load. */
        [[nodiscard]] const ptafdeploy::inference::SModelMetadata&
        GetModelMetadata() const noexcept;

        /**
         * @brief Run inference through the TensorRT execution context.
         * @param inputs Dense host tensor views matching the selected profile.
         * @return Host-owned dense output tensors.
         * @throws std::exception When TensorRT is unavailable, no engine is
         *         loaded, validation fails, or execution fails.
         */
        [[nodiscard]] std::vector<ptafdeploy::inference::STensorBuffer>
        Infer(const std::vector<ptafdeploy::inference::STensorView>& inputs) const;

        /** @brief Return the linked TensorRT version, or empty when not built. */
        [[nodiscard]] static std::string GetRuntimeVersion();

        /** @brief Return true when TensorRT is built and a CUDA device is visible. */
        [[nodiscard]] static bool IsRuntimeAvailable();

      private:
        [[noreturn]] static void ThrowNotImplemented();

      private:
        fs::path model_path_{};
        ptafdeploy::inference::SInferenceOptions options_{};
        ptafdeploy::inference::SModelMetadata metadata_{};
        std::unique_ptr<STensorRtState> state_{};
        mutable std::mutex inference_mutex_{};
    };
} // namespace ptafdeploy::inference::tensorrt
