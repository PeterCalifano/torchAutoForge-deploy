/**
 * @file task_adapters.h
 * @brief Generic preprocessing and schema-driven tensor row decoding.
 */

#pragma once

#include <inference/inference_common.h>
#include <inference/task_value_types.h>

#include <concepts>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <span>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace ptafdeploy::inference
{
    /**
     * @brief Clamp a positive value to fixed bounds and gamma-normalize its logarithm.
     * @param value Finite positive source value.
     * @param min_value Finite positive lower bound mapped to zero.
     * @param max_value Finite upper bound greater than min_value, mapped to one.
     * @param gamma Finite positive exponent applied after logarithmic normalization.
     * @return Normalized value in [0, 1], clamped outside the supplied bounds.
     * @throws std::invalid_argument If an argument is non-finite or violates the bounds.
     */
    [[nodiscard]] double NormalizeLogFixedBounds(double value, double min_value, double max_value,
                                                 double gamma);

    /** @brief Attribute-axis and column mapping for generic 2D feature rows. */
    struct SFeatureRowSchema
    {
        /** @brief Tensor axis containing row attributes; negative values count from the end. */
        int64_t attribute_axis{-1};
        /** @brief Zero-based x-coordinate index on the attribute axis. */
        size_t x_index{0U};
        /** @brief Zero-based y-coordinate index on the attribute axis. */
        size_t y_index{1U};
        /** @brief Optional score index, with `-1` selecting the default score of one. */
        int64_t score_index{-1};
    };

    /**
     * @brief Attribute-axis and column mapping for dense detection rows.
     *
     * Box-coordinate fields map to `[cx, cy, width, height]` for
     * `center_xywh` and `[min_x, min_y, max_x, max_y]` for `corners_xyxy`.
     */
    struct SDetectionRowSchema
    {
        /** @brief Tensor axis containing row attributes; negative values count from the end. */
        int64_t attribute_axis{-1};
        /** @brief Interpretation of the four configured box coordinates. */
        EBoundingBoxEncoding box_encoding{EBoundingBoxEncoding::center_xywh};
        /** @brief First box-coordinate index on the attribute axis. */
        size_t box_coordinate_0_index{0U};
        /** @brief Second box-coordinate index on the attribute axis. */
        size_t box_coordinate_1_index{1U};
        /** @brief Third box-coordinate index on the attribute axis. */
        size_t box_coordinate_2_index{2U};
        /** @brief Fourth box-coordinate index on the attribute axis. */
        size_t box_coordinate_3_index{3U};
        /** @brief Optional objectness index, with `-1` selecting an implicit value of one. */
        int64_t objectness_index{-1};
        /** @brief First index in the contiguous class-score range. */
        size_t first_class_score_index{4U};
        /** @brief Number of contiguous class scores; must be positive for decoding. */
        size_t class_score_count{0U};
    };

    /**
     * @brief Convert an owned HWC float image buffer to an NCHW tensor.
     * @param tensor_name Name assigned to the returned tensor.
     * @param hwc_values Flat HWC source values.
     * @param height Image height.
     * @param width Image width.
     * @param channels Channel count.
     * @param scale Finite multiplicative value scale.
     * @param swap_rb Swap channels zero and two when true.
     * @return Owned float tensor with shape `[1,C,H,W]`.
     * @throws std::invalid_argument If dimensions, channel policy, cardinality or scale is invalid.
     * @throws std::overflow_error If the image cardinality overflows `size_t`.
     */
    [[nodiscard]] SFloatTensor MakeNchwFloatTensorFromHwcFloat(const std::string& tensor_name,
                                                               const std::vector<float>& hwc_values,
                                                               size_t height, size_t width,
                                                               size_t channels, float scale,
                                                               bool swap_rb);

    // Non-template pieces of the HWC to NCHW conversion; not part of the public API.
    namespace detail
    {
        /**
         * @brief Validate an HWC image layout and return its value count.
         * @param height Image height.
         * @param width Image width.
         * @param channels Channel count.
         * @param swap_rb Whether channels zero and two will be swapped.
         * @return Number of values, `height * width * channels`.
         * @throws std::invalid_argument If dimensions or channel policy is invalid.
         * @throws std::overflow_error If the image cardinality overflows `size_t`.
         */
        [[nodiscard]] size_t CheckHwcImageLayout(size_t height, size_t width, size_t channels,
                                                 bool swap_rb);

        /** @brief Reject invalid image scales before narrowing to float32. */
        [[nodiscard]] float CheckHwcImageScale(double scale);

        /**
         * @brief Write HWC samples from a non-owning accessor into caller-owned NCHW storage.
         * @tparam TValueAt Callable accepting a flat HWC index and returning a float-like value.
         * @tparam TChannels `size_t`, or `std::integral_constant<size_t, C>` to compile a
         *         specialization with a constant channel stride, which the vectorizer needs.
         * @param height Image height.
         * @param width Image width.
         * @param channels Channel count.
         * @param scale Multiplicative value scale.
         * @param swap_rb Swap channels zero and two when true.
         * @param value_at Source accessor invoked once per output value.
         * @param nchw_values Destination holding exactly `height * width * channels` values.
         * @throws std::invalid_argument If dimensions, channel policy, or destination size is
         *         invalid.
         * @throws std::overflow_error If the image cardinality overflows `size_t`.
         */
        template <typename TValueAt, typename TChannels>
            requires std::invocable<TValueAt, size_t> &&
                     std::convertible_to<std::invoke_result_t<TValueAt, size_t>, float> &&
                     std::convertible_to<TChannels, size_t>
        void WriteNchwFloatValuesFromHwcAccessor(const size_t height, const size_t width,
                                                 const TChannels channels, const float scale,
                                                 const bool swap_rb, TValueAt&& value_at,
                                                 const std::span<float> nchw_values)
        {
            const size_t value_count = CheckHwcImageLayout(height, width, channels, swap_rb);
            if (nchw_values.size() != value_count)
            {
                throw std::invalid_argument(
                    "NCHW destination size does not match height*width*channels.");
            }

            for (size_t channel = 0U; channel < channels; ++channel)
            {
                size_t source_channel = channel;
                if (swap_rb && channel == 0U)
                {
                    source_channel = 2U;
                }
                else if (swap_rb && channel == 2U)
                {
                    source_channel = 0U;
                }

                for (size_t y = 0U; y < height; ++y)
                {
                    for (size_t x = 0U; x < width; ++x)
                    {
                        const size_t hwc_index = ((y * width + x) * channels) + source_channel;
                        const size_t nchw_index = ((channel * height + y) * width) + x;
                        nchw_values[nchw_index] =
                            static_cast<float>(std::invoke(value_at, hwc_index)) * scale;
                    }
                }
            }
        }
    } // namespace detail

    /**
     * @brief Convert HWC samples from a non-owning accessor into NCHW storage.
     * @tparam TValueAt Callable accepting a flat HWC index and returning a float-like value.
     * @param tensor_name Name assigned to the returned tensor.
     * @param height Image height.
     * @param width Image width.
     * @param channels Channel count.
     * @param scale Multiplicative value scale, finite and within the float32 range.
     * @param swap_rb Swap channels zero and two when true.
     * @param value_at Source accessor invoked once per output value.
     * @return Owned float tensor with shape `[1,C,H,W]`.
     * @throws std::invalid_argument If dimensions, channel policy or scale is invalid.
     * @throws std::overflow_error If the image cardinality overflows `size_t`.
     */
    template <typename TValueAt>
        requires std::invocable<TValueAt, size_t> &&
                 std::convertible_to<std::invoke_result_t<TValueAt, size_t>, float>
    [[nodiscard]] SFloatTensor
    MakeNchwFloatTensorFromHwcAccessor(const std::string& tensor_name, const size_t height,
                                       const size_t width, const size_t channels,
                                       const double scale, const bool swap_rb, TValueAt&& value_at)
    {
        const float checked_scale = detail::CheckHwcImageScale(scale);
        std::vector<float> nchw_values(
            detail::CheckHwcImageLayout(height, width, channels, swap_rb));
        detail::WriteNchwFloatValuesFromHwcAccessor(height, width, channels, checked_scale, swap_rb,
                                                    std::forward<TValueAt>(value_at), nchw_values);

        return SFloatTensor{tensor_name,
                            {1, static_cast<int64_t>(channels), static_cast<int64_t>(height),
                             static_cast<int64_t>(width)},
                            std::move(nchw_values)};
    }

    /**
     * @brief Convert an HWC image tensor into an owned float32 NCHW tensor.
     *
     * Writes straight into the result storage, so a large image is converted without an
     * intermediate float copy.
     * @param tensor_name Name assigned to the returned tensor.
     * @param hwc_tensor Image shaped `[H,W,C]`, or `[H,W]` for one channel; dtype uint8 or float32.
     * @param scale Multiplicative value scale, finite and representable as float32.
     * @param swap_rb Swap channels zero and two when true.
     * @return Owned float32 tensor shaped `[1,C,H,W]`.
     * @throws std::invalid_argument If the rank, dtype, dimensions, channel policy or scale is
     *         invalid, or if scaled uint8 samples would not fit float32.
     * @throws std::overflow_error If the image cardinality overflows `size_t`.
     */
    [[nodiscard]] STensorBuffer MakeNchwFloat32TensorFromHwcTensor(const std::string& tensor_name,
                                                                   const STensorBuffer& hwc_tensor,
                                                                   double scale, bool swap_rb);

    /**
     * @brief Decode unit-agnostic feature points from a dense float tensor.
     * @param output Concrete tensor whose configured axis contains row attributes.
     * @param schema Attribute-axis and distinct coordinate/score columns.
     * @return Feature rows in tensor traversal order; absent scores default to one.
     * @throws std::exception If shape, cardinality, schema, or values are invalid.
     */
    [[nodiscard]] std::vector<SFeature2D> DecodeFeatureRows(const SFloatTensor& output,
                                                            const SFeatureRowSchema& schema);

    /**
     * @brief Decode scored geometric detections from a dense float tensor.
     * @param output Concrete tensor whose configured axis contains row attributes.
     * @param schema Attribute, box, objectness, and class-score mapping.
     * @param score_threshold Inclusive minimum final score; must be finite and non-negative.
     * @param max_detections Maximum results after stable score sorting; zero keeps all.
     * @return Detections sorted by descending score.
     * @throws std::exception If shape, cardinality, schema, values, or boxes are invalid.
     */
    [[nodiscard]] std::vector<SDetection2D> DecodeDetectionRows(const SFloatTensor& output,
                                                                const SDetectionRowSchema& schema,
                                                                float score_threshold,
                                                                size_t max_detections);
} // namespace ptafdeploy::inference
