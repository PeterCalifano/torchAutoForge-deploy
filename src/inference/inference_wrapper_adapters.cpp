/**
 * @file inference_wrapper_adapters.cpp
 * @brief Python- and MATLAB-safe conversions and facade helper entry points.
 */

#include "inference_wrapper_adapters.h"

#include <utils/filesystem.h>

#include <cmath>
#include <limits>
#include <span>
#include <stdexcept>

namespace ptafdeploy::inference
{
    namespace
    {
        template <TensorElement T>
        [[nodiscard]] STensorBuffer
        MakeTensorFromEigenVector(const std::string& tensor_name,
                                  const Eigen::Matrix<T, Eigen::Dynamic, 1>& values,
                                  const Eigen::VectorXd& shape)
        {
            return MakeTensorBuffer<T>(
                tensor_name, ConvertShapeVector(shape),
                std::span<const T>(values.data(), static_cast<size_t>(values.size())));
        }

        template <TensorElement T>
        [[nodiscard]] Eigen::Matrix<T, Eigen::Dynamic, 1>
        GetTensorValuesEigenVector(const STensorBuffer& tensor)
        {
            const std::span<const T> values = GetTensorValues<T>(tensor);
            return Eigen::Map<const Eigen::Matrix<T, Eigen::Dynamic, 1>>(
                values.data(), static_cast<Eigen::Index>(values.size()));
        }
    } // namespace

    std::vector<int64_t> ConvertShapeVector(const Eigen::VectorXd& shape)
    {
        std::vector<int64_t> converted_shape;
        converted_shape.reserve(static_cast<size_t>(shape.size()));
        for (Eigen::Index i = 0; i < shape.size(); ++i)
        {
            const double value = shape(i);
            double integer_value = 0.0;
            const double fractional_value = std::modf(value, &integer_value);
            constexpr double kMinimumInt64 =
                static_cast<double>(std::numeric_limits<int64_t>::min());
            constexpr double kMaximumInt64Exclusive = -kMinimumInt64;
            if (!std::isfinite(value) || std::fpclassify(fractional_value) != FP_ZERO ||
                integer_value < kMinimumInt64 || integer_value >= kMaximumInt64Exclusive)
            {
                throw std::invalid_argument(
                    "Shape vector entries must be finite integer values representable as int64.");
            }
            if (integer_value < 0.0)
            {
                throw std::invalid_argument("Runtime shape vector entries must be non-negative.");
            }
            converted_shape.push_back(static_cast<int64_t>(integer_value));
        }

        return converted_shape;
    }

    Eigen::VectorXd MakeVector(const std::vector<float>& values)
    {
        Eigen::VectorXd vector_values(static_cast<Eigen::Index>(values.size()));
        for (size_t i = 0; i < values.size(); ++i)
        {
            vector_values(static_cast<Eigen::Index>(i)) = static_cast<double>(values[i]);
        }

        return vector_values;
    }

    Eigen::VectorXd MakeVector(const std::vector<int64_t>& values)
    {
        Eigen::VectorXd vector_values(static_cast<Eigen::Index>(values.size()));
        for (size_t i = 0; i < values.size(); ++i)
        {
            vector_values(static_cast<Eigen::Index>(i)) = static_cast<double>(values[i]);
        }

        return vector_values;
    }

    std::vector<float> MakeFloatValues(const Eigen::VectorXd& values)
    {
        std::vector<float> float_values;
        float_values.reserve(static_cast<size_t>(values.size()));
        for (Eigen::Index i = 0; i < values.size(); ++i)
        {
            float_values.push_back(static_cast<float>(values(i)));
        }

        return float_values;
    }

    Eigen::VectorXd GetInputShapeVector(CInferenceManager* manager, const size_t index)
    {
        if (manager == nullptr)
        {
            throw std::invalid_argument("Inference manager pointer is null.");
        }

        return MakeVector(manager->GetInputInfo(index).shape);
    }

    Eigen::VectorXd GetOutputShapeVector(CInferenceManager* manager, const size_t index)
    {
        if (manager == nullptr)
        {
            throw std::invalid_argument("Inference manager pointer is null.");
        }

        return MakeVector(manager->GetOutputInfo(index).shape);
    }

    Eigen::VectorXd InferSingleFloatInputVector(CInferenceManager* manager,
                                                const Eigen::VectorXd& values,
                                                const Eigen::VectorXd& shape)
    {
        if (manager == nullptr)
        {
            throw std::invalid_argument("Inference manager pointer is null.");
        }

        return MakeVector(
            manager->InferSingleFloatInput(MakeFloatValues(values), ConvertShapeVector(shape)));
    }

    void AddTensorRtInputShape(SRuntimeConfig& runtime, const std::string& name,
                               const Eigen::VectorXd& shape)
    {
        runtime.tensorrt_input_shapes.emplace_back(name, ConvertShapeVector(shape));
    }

    Eigen::VectorXd GetModelInputShapeVector(CModelFacade* model, const size_t index)
    {
        if (model == nullptr)
        {
            throw std::invalid_argument("Model facade pointer is null.");
        }

        return MakeVector(model->GetInputInfo(index).shape);
    }

    Eigen::VectorXd GetModelOutputShapeVector(CModelFacade* model, const size_t index)
    {
        if (model == nullptr)
        {
            throw std::invalid_argument("Model facade pointer is null.");
        }

        return MakeVector(model->GetOutputInfo(index).shape);
    }

    Eigen::VectorXd InferModelSingleFloatInputVector(CModelFacade* model,
                                                     const Eigen::VectorXd& values,
                                                     const Eigen::VectorXd& shape)
    {
        if (model == nullptr)
        {
            throw std::invalid_argument("Model facade pointer is null.");
        }

        return MakeVector(
            model->InferSingleFloatInput(MakeFloatValues(values), ConvertShapeVector(shape)));
    }

    SFloatTensor MakeFloatTensorFromVector(const std::string& tensor_name,
                                           const Eigen::VectorXd& values,
                                           const Eigen::VectorXd& shape)
    {
        return SFloatTensor{tensor_name, ConvertShapeVector(shape), MakeFloatValues(values)};
    }

    Eigen::VectorXd GetFloatTensorShapeVector(const SFloatTensor& tensor)
    {
        return MakeVector(tensor.shape);
    }

    Eigen::VectorXd GetFloatTensorValuesVector(const SFloatTensor& tensor)
    {
        return MakeVector(tensor.values);
    }

    STensorBuffer MakeTensorFromFloat32Vector(const std::string& tensor_name,
                                              const Eigen::Matrix<float, Eigen::Dynamic, 1>& values,
                                              const Eigen::VectorXd& shape)
    {
        return MakeTensorFromEigenVector<float>(tensor_name, values, shape);
    }

    STensorBuffer MakeTensorFromInt64Vector(const std::string& tensor_name,
                                            const Eigen::Matrix<int64_t, Eigen::Dynamic, 1>& values,
                                            const Eigen::VectorXd& shape)
    {
        return MakeTensorFromEigenVector<int64_t>(tensor_name, values, shape);
    }

    STensorBuffer MakeTensorFromInt32Vector(const std::string& tensor_name,
                                            const Eigen::Matrix<int32_t, Eigen::Dynamic, 1>& values,
                                            const Eigen::VectorXd& shape)
    {
        return MakeTensorFromEigenVector<int32_t>(tensor_name, values, shape);
    }

    STensorBuffer MakeTensorFromUint8Vector(const std::string& tensor_name,
                                            const Eigen::Matrix<uint8_t, Eigen::Dynamic, 1>& values,
                                            const Eigen::VectorXd& shape)
    {
        return MakeTensorFromEigenVector<uint8_t>(tensor_name, values, shape);
    }

    std::string GetTensorName(const STensorBuffer& tensor)
    {
        return tensor.descriptor.name;
    }

    std::string GetTensorDtypeName(const STensorBuffer& tensor)
    {
        return ToString(tensor.descriptor.dtype);
    }

    Eigen::Matrix<int64_t, Eigen::Dynamic, 1> GetTensorShapeInt64Vector(const STensorBuffer& tensor)
    {
        const std::vector<int64_t>& shape = tensor.descriptor.shape;
        return Eigen::Map<const Eigen::Matrix<int64_t, Eigen::Dynamic, 1>>(
            shape.data(), static_cast<Eigen::Index>(shape.size()));
    }

    Eigen::Matrix<float, Eigen::Dynamic, 1>
    GetTensorValuesFloat32Vector(const STensorBuffer& tensor)
    {
        return GetTensorValuesEigenVector<float>(tensor);
    }

    Eigen::Matrix<int64_t, Eigen::Dynamic, 1>
    GetTensorValuesInt64Vector(const STensorBuffer& tensor)
    {
        return GetTensorValuesEigenVector<int64_t>(tensor);
    }

    Eigen::Matrix<int32_t, Eigen::Dynamic, 1>
    GetTensorValuesInt32Vector(const STensorBuffer& tensor)
    {
        return GetTensorValuesEigenVector<int32_t>(tensor);
    }

    Eigen::Matrix<uint8_t, Eigen::Dynamic, 1>
    GetTensorValuesUint8Vector(const STensorBuffer& tensor)
    {
        return GetTensorValuesEigenVector<uint8_t>(tensor);
    }

    SFloatTensor MakeFloatTensorFromTensor(const STensorBuffer& tensor)
    {
        return MakeFloatTensor(tensor);
    }

    SFloatTensor MakeNchwFloatTensorFromHwcVector(const std::string& tensor_name,
                                                  const Eigen::VectorXd& hwc_values,
                                                  const size_t height, const size_t width,
                                                  const size_t channels, const double scale,
                                                  const bool swap_rb)
    {
        const size_t expected_values =
            CheckedMultiply(CheckedMultiply(height, width, "Image pixel count overflows size_t."),
                            channels, "Image value count overflows size_t.");
        if (static_cast<size_t>(hwc_values.size()) != expected_values)
        {
            throw std::invalid_argument(
                "HWC image value count does not match height*width*channels.");
        }

        return MakeNchwFloatTensorFromHwcAccessor(
            tensor_name, height, width, channels, scale, swap_rb,
            [&](const size_t index) { return hwc_values(static_cast<Eigen::Index>(index)); });
    }

    Eigen::MatrixXd DecodeFeatureRowsMatrix(const SFloatTensor& output,
                                            const SFeatureRowSchema& schema)
    {
        const std::vector<SFeature2D> features = DecodeFeatureRows(output, schema);
        Eigen::MatrixXd matrix(static_cast<Eigen::Index>(features.size()), 3);
        for (size_t row = 0U; row < features.size(); ++row)
        {
            const SFeature2D& feature = features[row];
            const Eigen::Index matrix_row = static_cast<Eigen::Index>(row);
            matrix(matrix_row, 0) = static_cast<double>(feature.position.x);
            matrix(matrix_row, 1) = static_cast<double>(feature.position.y);
            matrix(matrix_row, 2) = static_cast<double>(feature.score);
        }

        return matrix;
    }

    Eigen::MatrixXd DecodeDetectionRowsMatrix(const SFloatTensor& output,
                                              const SDetectionRowSchema& schema,
                                              const double score_threshold,
                                              const size_t max_detections)
    {
        if (!std::isfinite(score_threshold) || score_threshold < 0.0 ||
            score_threshold > static_cast<double>(std::numeric_limits<float>::max()))
        {
            throw std::invalid_argument("Detection score threshold must be finite, non-negative, "
                                        "and representable as float.");
        }

        const std::vector<SDetection2D> detections = DecodeDetectionRows(
            output, schema, static_cast<float>(score_threshold), max_detections);
        Eigen::MatrixXd matrix(static_cast<Eigen::Index>(detections.size()), 6);
        for (size_t row = 0U; row < detections.size(); ++row)
        {
            const SDetection2D& detection = detections[row];
            const Eigen::Index matrix_row = static_cast<Eigen::Index>(row);
            matrix(matrix_row, 0) = static_cast<double>(detection.bounds.center.x);
            matrix(matrix_row, 1) = static_cast<double>(detection.bounds.center.y);
            matrix(matrix_row, 2) = static_cast<double>(detection.bounds.size.width);
            matrix(matrix_row, 3) = static_cast<double>(detection.bounds.size.height);
            matrix(matrix_row, 4) = static_cast<double>(detection.classification.score);
            matrix(matrix_row, 5) = static_cast<double>(detection.classification.class_id);
        }

        return matrix;
    }

    CSelectedFramePaths::CSelectedFramePaths(const std::string& input)
        : paths_(utils::SelectFramePaths(input))
    {
    }

    size_t CSelectedFramePaths::size() const noexcept
    {
        return paths_.size();
    }

    std::string CSelectedFramePaths::get(const size_t index) const
    {
        if (index >= paths_.size())
        {
            throw std::invalid_argument("Selected frame index is out of range");
        }
        return paths_[index].string();
    }

    Eigen::VectorXd GetInputShapeVector(const std::shared_ptr<CInferenceManager>& manager,
                                        const size_t index)
    {
        return GetInputShapeVector(manager.get(), index);
    }

    Eigen::VectorXd GetOutputShapeVector(const std::shared_ptr<CInferenceManager>& manager,
                                         const size_t index)
    {
        return GetOutputShapeVector(manager.get(), index);
    }

    Eigen::VectorXd InferSingleFloatInputVector(const std::shared_ptr<CInferenceManager>& manager,
                                                const Eigen::VectorXd& values,
                                                const Eigen::VectorXd& shape)
    {
        return InferSingleFloatInputVector(manager.get(), values, shape);
    }

    Eigen::VectorXd GetModelInputShapeVector(const std::shared_ptr<CModelFacade>& model,
                                             const size_t index)
    {
        return GetModelInputShapeVector(model.get(), index);
    }

    Eigen::VectorXd GetModelOutputShapeVector(const std::shared_ptr<CModelFacade>& model,
                                              const size_t index)
    {
        return GetModelOutputShapeVector(model.get(), index);
    }

    Eigen::VectorXd InferModelSingleFloatInputVector(const std::shared_ptr<CModelFacade>& model,
                                                     const Eigen::VectorXd& values,
                                                     const Eigen::VectorXd& shape)
    {
        return InferModelSingleFloatInputVector(model.get(), values, shape);
    }
} // namespace ptafdeploy::inference
