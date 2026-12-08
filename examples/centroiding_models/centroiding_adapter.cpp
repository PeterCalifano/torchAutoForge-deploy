/** @file centroiding_adapter.cpp
 * @brief Image-only model policy and centroiding-specific output interpretation.
 */
#include "centroiding_adapter.h"
#include <cmath>
#include <inference/task_adapters.h>
#include <limits>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <stdexcept>
#include <utils/images/images.h>
namespace ptafdeploy::examples::centroiding_models
{
    namespace images = ptafdeploy::utils::images;
    namespace out = ptafdeploy::utils::inference_output;
    using J = out::SJsonValue;
    namespace fs = std::filesystem;
    infer::SFloatTensor PrepareImageTensor(const cv::Mat& grayscale_image,
                                           const infer::STensorDescriptor& input_info)
    {
        // The 1/255 scale below assumes unsigned 8-bit samples, so other image types are
        // rejected instead of being scaled to the wrong range.
        if (grayscale_image.empty() || grayscale_image.type() != CV_8UC1)
        {
            throw std::invalid_argument(
                "Centroiding requires a non-empty unsigned 8-bit grayscale image.");
        }

        if (input_info.name.empty() || input_info.dtype != infer::ETensorElementType::float32 ||
            input_info.shape.size() != 4U)
        {
            throw std::invalid_argument(
                "Centroiding expects one named float32 input with shape [N,1,H,W].");
        }

        // The batch may be dynamic (-1) or 1; this adapter always sends one image. The channel
        // count must be 1, and H and W must be concrete and fit in int, the type cv::Size uses.
        const bool supported_batch = input_info.shape[0] == -1 || input_info.shape[0] == 1;
        const bool supported_spatial_shape =
            input_info.shape[1] == 1 && input_info.shape[2] > 0 && input_info.shape[3] > 0 &&
            input_info.shape[2] <= std::numeric_limits<int>::max() &&
            input_info.shape[3] <= std::numeric_limits<int>::max();
        if (!supported_batch || !supported_spatial_shape)
        {
            throw std::invalid_argument(
                "Centroiding expects one named float32 input with shape [N,1,H,W].");
        }

        const int height = static_cast<int>(input_info.shape[2]);
        const int width = static_cast<int>(input_info.shape[3]);

        // Avoid a resize allocation when the decoded image already has the
        // model extent, while retaining contiguous storage for flat access.
        cv::Mat resized_image =
            images::Resize(grayscale_image, cv::Size{width, height}, cv::INTER_LINEAR);
        if (!resized_image.isContinuous())
        {
            resized_image = resized_image.clone();
        }

        // With one channel, accessor index i is pixel (i / width, i % width) of the continuous
        // buffer. The adapter copies every value into the returned tensor during the call, so
        // the pointer does not outlive resized_image. Values become sample / 255 in [0, 1];
        // swap_rb is false because there is one channel.
        const auto* pixels = resized_image.ptr<uint8_t>(0);
        return infer::MakeNchwFloatTensorFromHwcAccessor(
            input_info.name, static_cast<size_t>(height), static_cast<size_t>(width), 1U,
            1.0F / 255.0F, false, [pixels](const size_t index) { return pixels[index]; });
    }

    SCentroidResult DecodeCentroid(const infer::SFloatTensor& output,
                                   const cv::Size model_input_size,
                                   const cv::Size original_image_size)
    {
        // The model returns one row [x, y] of normalized coordinates.
        if (output.shape != std::vector<int64_t>{1, 2})
        {
            throw std::invalid_argument(
                "Centroiding expects one output with concrete shape [1,2].");
        }
        if (model_input_size.width <= 0 || model_input_size.height <= 0 ||
            original_image_size.width <= 0 || original_image_size.height <= 0)
        {
            throw std::invalid_argument("Centroid coordinate extents must be positive.");
        }

        // Axis 1 holds the attributes; the default schema reads x from column 0 and y from
        // column 1, with a score of one. The generic decoder returns one feature per row.
        infer::SFeatureRowSchema schema;
        schema.attribute_axis = 1;
        const std::vector<infer::SFeature2D> features = infer::DecodeFeatureRows(output, schema);
        if (features.size() != 1U)
        {
            throw std::invalid_argument("Centroiding must produce exactly one feature.");
        }

        const infer::SPoint2D normalized = features.front().position;
        if (!std::isfinite(normalized.x) || !std::isfinite(normalized.y))
            throw std::invalid_argument("Centroid coordinates must be finite.");

        // Coordinates have their origin at the upper-left image corner, x to the right and y
        // down. A normalized value multiplies the full width or height, not width - 1, so
        // (0.5, 0.5) maps to (160, 120) in a 320 x 240 image. Values outside [0, 1] are kept,
        // not clamped. The three entries follow SCentroidResult: normalized, model-input
        // pixels, original-image pixels.
        return {
            {normalized.x, normalized.y},
            {normalized.x * static_cast<double>(model_input_size.width),
             normalized.y * static_cast<double>(model_input_size.height)},
            {normalized.x * static_cast<double>(original_image_size.width),
             normalized.y * static_cast<double>(original_image_size.height)},
        };
    }
    bool Inside(const SCentroidResult& p, cv::Size size)
    {
        // Half-open bounds in original-image pixels: x == width is outside, so a normalized
        // value of 1 lies outside the image.
        return p.original_image_pixels.x >= 0 && p.original_image_pixels.y >= 0 &&
               p.original_image_pixels.x < size.width && p.original_image_pixels.y < size.height;
    }
    out::SFrameRecord FrameRecord(size_t index, const fs::path& source, cv::Size size,
                                  const infer::SFloatTensor& output, const SCentroidResult& result,
                                  double duration, const std::string& overlay)
    {
        const auto point = [](const SCoordinate& p) -> J {
            return J::Object{{"x", p.x}, {"y", p.y}};
        };
        // The first three members of SFrameRecord are index, source and inference_ms. The
        // fields below are the centroiding part of the record; the Python and MATLAB demos
        // write the same field names.
        auto raw = out::TensorValue(output);
        // Preserve the existing centroiding schema; the generic tensor API also includes dtype.
        std::get<J::Object>(raw.value).erase("dtype");
        // generic_string writes forward slashes on every platform. An empty overlay path
        // becomes JSON null.
        return {index,
                source.generic_string(),
                duration,
                {{"image_size", J::Object{{"width", size.width}, {"height", size.height}}},
                 {"raw_output", std::move(raw)},
                 {"centroid", J::Object{{"normalized", point(result.normalized)},
                                        {"model_pixels", point(result.model_input_pixels)},
                                        {"image_pixels", point(result.original_image_pixels)},
                                        {"inside_image", Inside(result, size)}}},
                 {"overlay", overlay.empty() ? J{} : J{overlay}}}};
    }
    out::SRunMetadata RunMetadata(const fs::path& input, size_t count,
                                  const fs::path& requested_model)
    {
        out::SRunMetadata metadata;
        // Built before the model loads. "model" stays null until main stores the loaded
        // contract. The "preprocessing" entry describes PrepareImageTensor and must change
        // with it.
        metadata.fields = {
            {"requested_model_path", requested_model.string()},
            {"input", J::Object{{"path", input.string()},
                                {"kind", fs::is_directory(input) ? "directory" : "image"},
                                {"ordering", "natural_filename"},
                                {"selected_frame_count", count}}},
            {"model", J{}},
            {"preprocessing", J::Object{{"library", "OpenCV " CV_VERSION},
                                        {"grayscale", "IMREAD_GRAYSCALE uint8"},
                                        {"resize", "bilinear"},
                                        {"scale", 1.0 / 255.0}}}};
        return metadata;
    }
    void SaveOverlay(const fs::path& source, const fs::path& destination,
                     const SCentroidResult& result, cv::Size expected_size)
    {
        // Decode the source again with its original samples instead of reusing the 8-bit
        // grayscale inference image, so pixels outside the strokes keep their values. JPEG
        // EXIF orientation follows the inference decoder.
        auto overlay = images::DecodeForOverlay(source);
        // The centroid was mapped with the extent of the inference decode, so this decode
        // must have the same extent.
        if (expected_size.width > 0 && expected_size.height > 0 && overlay.size() != expected_size)
            throw std::runtime_error("Overlay and inference image extents differ: " +
                                     source.string());
        // SavePng writes 8-bit and 16-bit samples without conversion. Other depths fail
        // instead of losing range.
        if (overlay.depth() != CV_8U && overlay.depth() != CV_16U)
            throw std::runtime_error("PNG overlays require uint8 or uint16 images");
        if (overlay.channels() == 1)
            overlay = images::Convert(overlay, cv::COLOR_GRAY2BGR);
        // The crosshair uses the unclamped original-image coordinate. DrawCrosshair clips the
        // strokes to the image, so a crosshair fully outside the image draws nothing.
        const cv::Point2d point{result.original_image_pixels.x, result.original_image_pixels.y};
        // White is the maximum sample value for the depth. A wide black stroke under a narrow
        // white stroke stays visible on dark and bright backgrounds. The fourth scalar entry
        // is alpha, opaque for four-channel images.
        const double white = overlay.depth() == CV_16U ? 65535.0 : 255.0;
        images::DrawCrosshair(overlay, point, cv::Scalar(0, 0, 0, white), 19, 3);
        images::DrawCrosshair(overlay, point, cv::Scalar(white, white, white, white), 17, 1);
        images::SavePng(destination, overlay);
    }
} // namespace ptafdeploy::examples::centroiding_models
