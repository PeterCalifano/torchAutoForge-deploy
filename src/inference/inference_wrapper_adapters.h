/**
 * @file inference_wrapper_adapters.h
 * @brief Python- and MATLAB-safe conversions and facade helper entry points.
 * @details Both generated wrappers include this header. Bulk data crosses the wrapper boundary as
 *          Eigen column vectors and matrices; definitions live in inference_wrapper_adapters.cpp.
 */

#pragma once

#include <inference/inference_manager.h>
#include <inference/model_facade.h>
#include <inference/task_adapters.h>

#include <Eigen/Core>

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

namespace ptafdeploy::inference
{
    // gtwrap recognizes these names as MATLAB numeric arrays. Keep their storage
    // types identical to Eigen's dynamic column vector and column-major matrix.
    /** @brief Dynamic double column vector exposed as a MATLAB numeric array. */
    using Vector = Eigen::VectorXd;

    /** @brief Dynamic double matrix exposed as a MATLAB numeric array. */
    using Matrix = Eigen::MatrixXd;

    /**
     * @brief Convert a MATLAB-compatible shape vector to runtime dimensions.
     * @param shape Shape entries represented as MATLAB doubles.
     * @return Non-negative dimensions represented as signed 64-bit integers.
     * @throws std::invalid_argument If an entry is non-finite, fractional,
     *         negative, or outside the int64_t range.
     */
    [[nodiscard]] std::vector<int64_t> ConvertShapeVector(const Eigen::VectorXd& shape);

    /**
     * @brief Convert float values to a MATLAB-compatible double vector.
     * @param values Source float values.
     * @return Values represented as an Eigen double vector.
     */
    [[nodiscard]] Eigen::VectorXd MakeVector(const std::vector<float>& values);

    /**
     * @brief Convert signed 64-bit values to a MATLAB-compatible double vector.
     * @param values Source integer values.
     * @return Values represented as an Eigen double vector.
     * @note Integers outside the exact IEEE-754 double range lose precision.
     */
    [[nodiscard]] Eigen::VectorXd MakeVector(const std::vector<int64_t>& values);

    /**
     * @brief Convert a MATLAB-compatible double vector to single-precision values.
     * @param values Source double values.
     * @return Values converted to float without additional range policy.
     */
    [[nodiscard]] std::vector<float> MakeFloatValues(const Eigen::VectorXd& values);

    /**
     * @brief Append an input shape that standalone TensorRT fixes at load.
     * @param runtime Runtime configuration to extend.
     * @param name Engine input tensor name.
     * @param shape Concrete non-negative input shape.
     */
    void AddTensorRtInputShape(SRuntimeConfig& runtime, const std::string& name,
                               const Eigen::VectorXd& shape);

    /**
     * @brief Return an inference-manager input shape in wrapper-safe form.
     * @param manager Non-owning loaded manager pointer.
     * @param index Input index.
     * @return Model input dimensions as MATLAB-compatible doubles.
     * @throws std::invalid_argument If `manager` is null.
     */
    [[nodiscard]] Eigen::VectorXd GetInputShapeVector(CInferenceManager* manager, size_t index);

    /**
     * @brief Return an inference-manager output shape in wrapper-safe form.
     * @param manager Non-owning loaded manager pointer.
     * @param index Output index.
     * @return Model output dimensions as MATLAB-compatible doubles.
     * @throws std::invalid_argument If `manager` is null.
     */
    [[nodiscard]] Eigen::VectorXd GetOutputShapeVector(CInferenceManager* manager, size_t index);

    /**
     * @brief Run one float input through an inference manager using wrapper-safe values.
     * @param manager Non-owning loaded manager pointer.
     * @param values Flattened input values.
     * @param shape Concrete non-negative input shape.
     * @return Flattened sole-output values as MATLAB-compatible doubles.
     * @throws std::exception If the pointer, shape, model contract, or execution is invalid.
     */
    [[nodiscard]] Eigen::VectorXd InferSingleFloatInputVector(CInferenceManager* manager,
                                                              const Eigen::VectorXd& values,
                                                              const Eigen::VectorXd& shape);

    /**
     * @brief Return a model-facade input shape in wrapper-safe form.
     * @param model Non-owning loaded model-facade pointer.
     * @param index Input index.
     * @return Model input dimensions as MATLAB-compatible doubles.
     * @throws std::invalid_argument If `model` is null.
     */
    [[nodiscard]] Eigen::VectorXd GetModelInputShapeVector(CModelFacade* model, size_t index);

    /**
     * @brief Return a model-facade output shape in wrapper-safe form.
     * @param model Non-owning loaded model-facade pointer.
     * @param index Output index.
     * @return Model output dimensions as MATLAB-compatible doubles.
     * @throws std::invalid_argument If `model` is null.
     */
    [[nodiscard]] Eigen::VectorXd GetModelOutputShapeVector(CModelFacade* model, size_t index);

    /**
     * @brief Run one float input through a model facade using wrapper-safe values.
     * @param model Non-owning loaded model-facade pointer.
     * @param values Flattened input values.
     * @param shape Concrete non-negative input shape.
     * @return Flattened sole-output values as MATLAB-compatible doubles.
     * @throws std::exception If the pointer, shape, model contract, or execution is invalid.
     */
    [[nodiscard]] Eigen::VectorXd InferModelSingleFloatInputVector(CModelFacade* model,
                                                                   const Eigen::VectorXd& values,
                                                                   const Eigen::VectorXd& shape);

    /**
     * @brief Construct an owned float tensor from MATLAB-compatible vectors.
     * @param tensor_name Optional model tensor name.
     * @param values Flattened double input values.
     * @param shape Concrete non-negative input shape.
     * @return Wrapper-safe owned float32 tensor.
     */
    [[nodiscard]] SFloatTensor MakeFloatTensorFromVector(const std::string& tensor_name,
                                                         const Eigen::VectorXd& values,
                                                         const Eigen::VectorXd& shape);

    /**
     * @brief Return an owned float tensor shape in wrapper-safe form.
     * @param tensor Source tensor.
     * @return Tensor dimensions as MATLAB-compatible doubles.
     */
    [[nodiscard]] Eigen::VectorXd GetFloatTensorShapeVector(const SFloatTensor& tensor);

    /**
     * @brief Return owned float tensor values in wrapper-safe form.
     * @param tensor Source tensor.
     * @return Flattened values as MATLAB-compatible doubles.
     */
    [[nodiscard]] Eigen::VectorXd GetFloatTensorValuesVector(const SFloatTensor& tensor);

    /**
     * @brief Copy float32 values into an owned float32 tensor.
     * @param tensor_name Optional model tensor name.
     * @param values Flattened row-major values.
     * @param shape Concrete non-negative shape whose element count matches `values`.
     * @return Owned float32 tensor.
     * @throws std::invalid_argument If the shape is invalid or does not match the value count.
     */
    [[nodiscard]] STensorBuffer
    MakeTensorFromFloat32Vector(const std::string& tensor_name,
                                const Eigen::Matrix<float, Eigen::Dynamic, 1>& values,
                                const Eigen::VectorXd& shape);

    /**
     * @brief Copy int64 values into an owned int64 tensor.
     * @param tensor_name Optional model tensor name.
     * @param values Flattened row-major values.
     * @param shape Concrete non-negative shape whose element count matches `values`.
     * @return Owned int64 tensor.
     * @throws std::invalid_argument If the shape is invalid or does not match the value count.
     */
    [[nodiscard]] STensorBuffer
    MakeTensorFromInt64Vector(const std::string& tensor_name,
                              const Eigen::Matrix<int64_t, Eigen::Dynamic, 1>& values,
                              const Eigen::VectorXd& shape);

    /**
     * @brief Copy int32 values into an owned int32 tensor.
     * @param tensor_name Optional model tensor name.
     * @param values Flattened row-major values.
     * @param shape Concrete non-negative shape whose element count matches `values`.
     * @return Owned int32 tensor.
     * @throws std::invalid_argument If the shape is invalid or does not match the value count.
     */
    [[nodiscard]] STensorBuffer
    MakeTensorFromInt32Vector(const std::string& tensor_name,
                              const Eigen::Matrix<int32_t, Eigen::Dynamic, 1>& values,
                              const Eigen::VectorXd& shape);

    /**
     * @brief Copy uint8 values into an owned uint8 tensor.
     * @param tensor_name Optional model tensor name.
     * @param values Flattened row-major values.
     * @param shape Concrete non-negative shape whose element count matches `values`.
     * @return Owned uint8 tensor.
     * @throws std::invalid_argument If the shape is invalid or does not match the value count.
     */
    [[nodiscard]] STensorBuffer
    MakeTensorFromUint8Vector(const std::string& tensor_name,
                              const Eigen::Matrix<uint8_t, Eigen::Dynamic, 1>& values,
                              const Eigen::VectorXd& shape);

    /**
     * @brief Return a tensor name.
     * @param tensor Source tensor.
     * @return Tensor name; empty for position-ordered tensors.
     */
    [[nodiscard]] std::string GetTensorName(const STensorBuffer& tensor);

    /**
     * @brief Return a tensor dtype name, such as `float32` or `int64`.
     * @param tensor Source tensor.
     * @return Dtype name, spelled like STensorInfo::dtype.
     */
    [[nodiscard]] std::string GetTensorDtypeName(const STensorBuffer& tensor);

    /**
     * @brief Return tensor dimensions without loss of int64 precision.
     * @param tensor Source tensor.
     * @return Dimensions as an int64 column vector.
     */
    [[nodiscard]] Eigen::Matrix<int64_t, Eigen::Dynamic, 1>
    GetTensorShapeInt64Vector(const STensorBuffer& tensor);

    /**
     * @brief Copy float32 tensor values without conversion.
     * @param tensor Source float32 tensor.
     * @return Flattened row-major values.
     * @throws std::invalid_argument If the tensor is not float32.
     */
    [[nodiscard]] Eigen::Matrix<float, Eigen::Dynamic, 1>
    GetTensorValuesFloat32Vector(const STensorBuffer& tensor);

    /**
     * @brief Copy int64 tensor values without conversion.
     * @param tensor Source int64 tensor.
     * @return Flattened row-major values.
     * @throws std::invalid_argument If the tensor is not int64.
     */
    [[nodiscard]] Eigen::Matrix<int64_t, Eigen::Dynamic, 1>
    GetTensorValuesInt64Vector(const STensorBuffer& tensor);

    /**
     * @brief Copy int32 tensor values without conversion.
     * @param tensor Source int32 tensor.
     * @return Flattened row-major values.
     * @throws std::invalid_argument If the tensor is not int32.
     */
    [[nodiscard]] Eigen::Matrix<int32_t, Eigen::Dynamic, 1>
    GetTensorValuesInt32Vector(const STensorBuffer& tensor);

    /**
     * @brief Copy uint8 tensor values without conversion.
     * @param tensor Source uint8 tensor.
     * @return Flattened row-major values.
     * @throws std::invalid_argument If the tensor is not uint8.
     */
    [[nodiscard]] Eigen::Matrix<uint8_t, Eigen::Dynamic, 1>
    GetTensorValuesUint8Vector(const STensorBuffer& tensor);

    /**
     * @brief Copy a float32 tensor into the float convenience type used by the decoders.
     * @param tensor Source float32 tensor.
     * @return Float tensor with the same name, shape and values.
     * @throws std::invalid_argument If the tensor is not float32.
     */
    [[nodiscard]] SFloatTensor MakeFloatTensorFromTensor(const STensorBuffer& tensor);

    /**
     * @brief Convert a flattened HWC image into an owned NCHW float tensor.
     * @param tensor_name Model input name.
     * @param hwc_values Flattened HWC double values.
     * @param height Image height.
     * @param width Image width.
     * @param channels Image channel count.
     * @param scale Multiplicative normalization scale, finite and within the float32 range.
     * @param swap_rb Whether to exchange channels zero and two.
     * @return Owned float32 tensor shaped `[1,C,H,W]`.
     * @throws std::invalid_argument If the flattened image cardinality or scale is invalid.
     * @throws std::overflow_error If the image cardinality overflows size_t.
     */
    [[nodiscard]] SFloatTensor MakeNchwFloatTensorFromHwcVector(const std::string& tensor_name,
                                                                const Eigen::VectorXd& hwc_values,
                                                                size_t height, size_t width,
                                                                size_t channels, double scale,
                                                                bool swap_rb);

    /**
     * @brief Decode generic feature rows into a MATLAB-compatible numeric matrix.
     * @param output Concrete tensor whose configured axis contains row attributes.
     * @param schema Generic coordinate and optional score-column mapping.
     * @return One feature per row as `[x, y, score]`.
     * @throws std::exception If the tensor, schema, or decoded values are invalid.
     */
    [[nodiscard]] Eigen::MatrixXd DecodeFeatureRowsMatrix(const SFloatTensor& output,
                                                          const SFeatureRowSchema& schema);

    /**
     * @brief Decode generic detections into a MATLAB-compatible numeric matrix.
     * @param output Concrete tensor whose configured axis contains row attributes.
     * @param schema Generic attribute, box, objectness, and class-score mapping.
     * @param score_threshold Inclusive minimum final score as a MATLAB double.
     * @param max_detections Maximum score-sorted rows; zero keeps all.
     * @return One detection per row as `[center_x, center_y, width, height, score, class_id]`.
     * @throws std::exception If the threshold, tensor, schema, values, or boxes are invalid.
     * @note Class identifiers outside the exact IEEE-754 double range lose precision.
     */
    [[nodiscard]] Eigen::MatrixXd DecodeDetectionRowsMatrix(const SFloatTensor& output,
                                                            const SDetectionRowSchema& schema,
                                                            double score_threshold,
                                                            size_t max_detections);

    /** @brief Own a snapshot of selected frame paths for wrapper access. */
    class CSelectedFramePaths
    {
      public:
        /** @brief Select paths with utils::SelectFramePaths.
         * @param input File or directory as UTF-8 text.
         */
        explicit CSelectedFramePaths(const std::string& input);

        /** @brief Return the number of selected paths. */
        [[nodiscard]] size_t size() const noexcept;

        /** @brief Return one selected path as UTF-8 text by zero-based index.
         * @throws std::invalid_argument If the index is outside the snapshot.
         */
        [[nodiscard]] std::string get(size_t index) const;

      private:
        std::vector<std::filesystem::path> paths_;
    };

    /**
     * @brief Shared-pointer overload of GetInputShapeVector().
     * @param manager Shared loaded manager.
     * @param index Input index.
     * @return Model input dimensions as MATLAB-compatible doubles.
     */
    [[nodiscard]] Eigen::VectorXd
    GetInputShapeVector(const std::shared_ptr<CInferenceManager>& manager, size_t index);

    /**
     * @brief Shared-pointer overload of GetOutputShapeVector().
     * @param manager Shared loaded manager.
     * @param index Output index.
     * @return Model output dimensions as MATLAB-compatible doubles.
     */
    [[nodiscard]] Eigen::VectorXd
    GetOutputShapeVector(const std::shared_ptr<CInferenceManager>& manager, size_t index);

    /**
     * @brief Shared-pointer overload of InferSingleFloatInputVector().
     * @param manager Shared loaded manager.
     * @param values Flattened input values.
     * @param shape Concrete input shape.
     * @return Flattened sole-output values.
     */
    [[nodiscard]] Eigen::VectorXd
    InferSingleFloatInputVector(const std::shared_ptr<CInferenceManager>& manager,
                                const Eigen::VectorXd& values, const Eigen::VectorXd& shape);

    /**
     * @brief Shared-pointer overload of GetModelInputShapeVector().
     * @param model Shared loaded model facade.
     * @param index Input index.
     * @return Model input dimensions as MATLAB-compatible doubles.
     */
    [[nodiscard]] Eigen::VectorXd
    GetModelInputShapeVector(const std::shared_ptr<CModelFacade>& model, size_t index);

    /**
     * @brief Shared-pointer overload of GetModelOutputShapeVector().
     * @param model Shared loaded model facade.
     * @param index Output index.
     * @return Model output dimensions as MATLAB-compatible doubles.
     */
    [[nodiscard]] Eigen::VectorXd
    GetModelOutputShapeVector(const std::shared_ptr<CModelFacade>& model, size_t index);

    /**
     * @brief Shared-pointer overload of InferModelSingleFloatInputVector().
     * @param model Shared loaded model facade.
     * @param values Flattened input values.
     * @param shape Concrete input shape.
     * @return Flattened sole-output values.
     */
    [[nodiscard]] Eigen::VectorXd
    InferModelSingleFloatInputVector(const std::shared_ptr<CModelFacade>& model,
                                     const Eigen::VectorXd& values, const Eigen::VectorXd& shape);
} // namespace ptafdeploy::inference
