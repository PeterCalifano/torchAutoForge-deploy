/** @file images.cpp
 * @brief OpenCV image utilities.
 */
#include "images.h"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <limits>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <stdexcept>

namespace ptafdeploy::utils::images
{
    namespace fs = std::filesystem;

    cv::Mat Decode(const fs::path& source, int flags)
    {
        auto image = cv::imread(source.string(), flags);
        if (image.empty())
            throw std::runtime_error("Cannot decode image: " + source.string());
        return image;
    }
    cv::Mat DecodeForOverlay(const fs::path& source)
    {
        std::ifstream header(source, std::ios::binary);
        unsigned char signature[2]{};
        header.read(reinterpret_cast<char*>(signature), sizeof(signature));
        const bool jpeg = signature[0] == 0xff && signature[1] == 0xd8;
        return Decode(source,
                      jpeg ? cv::IMREAD_ANYDEPTH | cv::IMREAD_ANYCOLOR : cv::IMREAD_UNCHANGED);
    }
    cv::Mat Convert(const cv::Mat& source, int conversion)
    {
        cv::Mat result;
        cv::cvtColor(source, result, conversion);
        return result;
    }
    cv::Mat Resize(const cv::Mat& source, cv::Size size, int interpolation)
    {
        if (source.empty() || size.width <= 0 || size.height <= 0)
            throw std::invalid_argument("Resize requires a nonempty image and positive extent");
        if (interpolation < cv::INTER_NEAREST || interpolation > cv::INTER_NEAREST_EXACT)
            throw std::invalid_argument("Unsupported resize interpolation");
        if (source.size() == size)
            return source;
        cv::Mat result;
        cv::resize(source, result, size, 0.0, 0.0, interpolation);
        return result;
    }
    void DrawCrosshair(cv::Mat& image, cv::Point2d position, cv::Scalar color, int size,
                       int thickness)
    {
        if (image.empty() || size <= 0 || thickness <= 0 || !std::isfinite(position.x) ||
            !std::isfinite(position.y))
            throw std::invalid_argument(
                "Crosshair requires an image, finite position, and positive style");
        // Draw clipped line segments in double precision before converting to integer pixels.
        // This also supports finite predictions far beyond the integer coordinate range.
        const double x = std::round(position.x), y = std::round(position.y);
        const double radius = size / 2;
        const double margin = thickness;
        if (image.cols + margin > std::numeric_limits<int>::max() ||
            image.rows + margin > std::numeric_limits<int>::max())
            throw std::invalid_argument(
                "Image extent plus stroke exceeds drawing coordinate range");
        const auto segment = [&](double x0, double y0, double x1, double y1) {
            if (x1 < -margin || y1 < -margin || x0 > image.cols - 1.0 + margin ||
                y0 > image.rows - 1.0 + margin)
                return;
            const cv::Point begin{
                static_cast<int>(std::clamp(x0, -margin, image.cols - 1.0 + margin)),
                static_cast<int>(std::clamp(y0, -margin, image.rows - 1.0 + margin))};
            const cv::Point end{
                static_cast<int>(std::clamp(x1, -margin, image.cols - 1.0 + margin)),
                static_cast<int>(std::clamp(y1, -margin, image.rows - 1.0 + margin))};
            cv::line(image, begin, end, color, thickness);
        };
        segment(x - radius, y, x + radius, y);
        segment(x, y - radius, x, y + radius);
    }
    void SavePng(const fs::path& destination, const cv::Mat& image)
    {
        if (image.empty() || (image.depth() != CV_8U && image.depth() != CV_16U) ||
            (image.channels() != 1 && image.channels() != 3 && image.channels() != 4))
            throw std::invalid_argument(
                "PNG requires uint8/uint16 images with 1, 3, or 4 channels");
        if (destination.extension() != ".png")
            throw std::invalid_argument("PNG output requires .png extension");
        if (!cv::imwrite(destination.string(), image))
            throw std::runtime_error("Cannot write PNG: " + destination.string());
    }
} // namespace ptafdeploy::utils::images
