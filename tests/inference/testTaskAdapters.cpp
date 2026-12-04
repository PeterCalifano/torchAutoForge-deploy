/**
 * @file testTaskAdapters.cpp
 * @brief Target-owned task-adapter and wrapper-adapter tests.
 */

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>
#include <inference/inference_wrapper_adapters.h>
#include <inference/task_adapters.h>
#include <inference/task_value_types.h>

#include <cmath>
#include <cstdint>
#include <limits>
#include <span>
#include <vector>

namespace
{
    namespace infer = ptafdeploy::inference;
    using Catch::Matchers::ContainsSubstring;
    using Catch::Matchers::WithinULP;

    [[nodiscard]] infer::STensorBuffer MakeUint8Image(const std::vector<int64_t>& shape,
                                                      const std::vector<uint8_t>& values)
    {
        return infer::MakeTensorBuffer<uint8_t>("hwc", shape, values);
    }

    [[nodiscard]] std::vector<float> ReadFloatValues(const infer::STensorBuffer& tensor)
    {
        const std::span<const float> values = infer::GetTensorValues<float>(tensor);
        return {values.begin(), values.end()};
    }
} // namespace

TEST_CASE("task_value_types_convert_center_size_and_corner_boxes", "[inference][task_adapters]")
{
    const infer::SBoundingBox2D center_size =
        infer::MakeBoundingBox2DFromCenterSize(10.0F, 20.0F, 4.0F, 6.0F);

    REQUIRE(center_size.center.x == Catch::Approx(10.0F));
    REQUIRE(center_size.center.y == Catch::Approx(20.0F));
    REQUIRE(center_size.size.width == Catch::Approx(4.0F));
    REQUIRE(center_size.size.height == Catch::Approx(6.0F));
    REQUIRE(infer::GetBoundingBox2DXyxy(center_size) ==
            std::vector<float>{8.0F, 17.0F, 12.0F, 23.0F});

    const infer::SBoundingBox2D corners = infer::MakeBoundingBox2DFromXyxy(2.0F, 4.0F, 8.0F, 10.0F);
    REQUIRE(corners.center.x == Catch::Approx(5.0F));
    REQUIRE(corners.center.y == Catch::Approx(7.0F));
    REQUIRE(corners.size.width == Catch::Approx(6.0F));
    REQUIRE(corners.size.height == Catch::Approx(6.0F));
}

TEST_CASE("task_value_types_reject_invalid_boxes", "[inference][task_adapters]")
{
    REQUIRE_THROWS_WITH(infer::MakeBoundingBox2DFromCenterSize(0.0F, 0.0F, -1.0F, 1.0F),
                        ContainsSubstring("non-negative"));
    REQUIRE_THROWS_WITH(infer::MakeBoundingBox2DFromXyxy(4.0F, 0.0F, 3.0F, 1.0F),
                        ContainsSubstring("ordered"));
    REQUIRE_THROWS_WITH(infer::MakeBoundingBox2DFromCenterSize(
                            std::numeric_limits<float>::quiet_NaN(), 0.0F, 1.0F, 1.0F),
                        ContainsSubstring("finite"));

    const infer::SBoundingBox2D zero_area =
        infer::MakeBoundingBox2DFromXyxy(2.0F, 3.0F, 2.0F, 3.0F);
    REQUIRE(zero_area.size.width == Catch::Approx(0.0F));
    REQUIRE(zero_area.size.height == Catch::Approx(0.0F));

    const float maximum = std::numeric_limits<float>::max();
    const infer::SBoundingBox2D maximum_point =
        infer::MakeBoundingBox2DFromXyxy(maximum, maximum, maximum, maximum);
    REQUIRE(maximum_point.center.x == Catch::Approx(maximum));
    REQUIRE(maximum_point.center.y == Catch::Approx(maximum));
}

TEST_CASE("task_adapters_prepare_nchw_image_tensors", "[inference][task_adapters]")
{
    const infer::SFloatTensor tensor = infer::MakeNchwFloatTensorFromHwcFloat(
        "images", {1.0F, 2.0F, 3.0F, 4.0F, 5.0F, 6.0F}, 1, 2, 3, 0.5F, true);

    REQUIRE(tensor.name == "images");
    REQUIRE(tensor.shape == std::vector<int64_t>{1, 3, 1, 2});
    REQUIRE(tensor.values == std::vector<float>{1.5F, 3.0F, 1.0F, 2.5F, 0.5F, 2.0F});
    REQUIRE_THROWS_WITH(infer::MakeNchwFloatTensorFromHwcFloat("bad", {1.0F}, 1, 1, 3, 1.0F, false),
                        ContainsSubstring("HWC image value count"));
    REQUIRE_THROWS_WITH(infer::MakeNchwFloatTensorFromHwcFloat(
                            "bad", {1.0F}, 1, 1, 1, std::numeric_limits<float>::quiet_NaN(), false),
                        ContainsSubstring("Image scale must be finite"));
}

TEST_CASE("wrapper_adapters_reject_a_scale_above_float32_range",
          "[inference][task_adapters][wrapper]")
{
    Eigen::VectorXd pixel(1);
    pixel << 1.0;
    // This double exceeds the float32 maximum and rounding can hide the difference.
    REQUIRE_THROWS_WITH(
        infer::MakeNchwFloatTensorFromHwcVector("image", pixel, 1, 1, 1, 3.4028235e38, false),
        ContainsSubstring("Image scale must be finite and representable"));
}

TEST_CASE("task_adapters_convert_typed_hwc_images_to_nchw_float32", "[inference][task_adapters]")
{
    SECTION("A grayscale uint8 image keeps its row-major layout")
    {
        const infer::STensorBuffer image = MakeUint8Image({2, 3}, {0, 51, 102, 153, 204, 255});
        const infer::STensorBuffer tensor =
            infer::MakeNchwFloat32TensorFromHwcTensor("image", image, 1.0 / 255.0, false);

        REQUIRE(tensor.descriptor.name == "image");
        REQUIRE(tensor.descriptor.dtype == infer::ETensorElementType::float32);
        REQUIRE(tensor.descriptor.shape == std::vector<int64_t>{1, 1, 2, 3});
        const std::vector<float> values = ReadFloatValues(tensor);
        const std::vector<float> expected{0.0F, 0.2F, 0.4F, 0.6F, 0.8F, 1.0F};
        REQUIRE(values.size() == expected.size());
        for (size_t i = 0U; i < values.size(); ++i)
        {
            REQUIRE(values[i] == Catch::Approx(expected[i]));
        }
    }

    SECTION("Colour channels move to NCHW and swap red with blue")
    {
        // Pixel 0 is (10, 20, 30) and pixel 1 is (40, 50, 60) in HWC order.
        const infer::STensorBuffer image = MakeUint8Image({1, 2, 3}, {10, 20, 30, 40, 50, 60});
        const infer::STensorBuffer tensor =
            infer::MakeNchwFloat32TensorFromHwcTensor("image", image, 1.0, true);

        REQUIRE(tensor.descriptor.shape == std::vector<int64_t>{1, 3, 1, 2});
        REQUIRE(ReadFloatValues(tensor) ==
                std::vector<float>{30.0F, 60.0F, 20.0F, 50.0F, 10.0F, 40.0F});
    }

    SECTION("A float32 image is scaled without an intermediate dtype")
    {
        // Negative and fractional samples would not survive a detour through uint8.
        const std::vector<float> hwc{-1.5F, 0.25F, 2.75F, 4.0F};
        const infer::STensorBuffer image = infer::MakeTensorBuffer<float>("hwc", {2, 2, 1}, hwc);
        const infer::STensorBuffer tensor =
            infer::MakeNchwFloat32TensorFromHwcTensor("image", image, 0.5, false);

        REQUIRE(tensor.descriptor.shape == std::vector<int64_t>{1, 1, 2, 2});
        REQUIRE(ReadFloatValues(tensor) == std::vector<float>{-0.75F, 0.125F, 1.375F, 2.0F});
    }

    SECTION("Unsupported dtypes, ranks and layouts are rejected")
    {
        const std::vector<int64_t> int_values{1, 2, 3, 4};
        const infer::STensorBuffer int_image =
            infer::MakeTensorBuffer<int64_t>("hwc", {2, 2}, int_values);
        REQUIRE_THROWS_WITH(
            infer::MakeNchwFloat32TensorFromHwcTensor("image", int_image, 1.0, false),
            ContainsSubstring("is int64; expected uint8 or float32"));
        REQUIRE_THROWS_WITH(infer::MakeNchwFloat32TensorFromHwcTensor(
                                "image", MakeUint8Image({4}, {1, 2, 3, 4}), 1.0, false),
                            ContainsSubstring("[H,W] or [H,W,C]"));
        REQUIRE_THROWS_WITH(infer::MakeNchwFloat32TensorFromHwcTensor(
                                "image", MakeUint8Image({0, 3}, {}), 1.0, false),
                            ContainsSubstring("dimensions must be positive"));
        REQUIRE_THROWS_WITH(infer::MakeNchwFloat32TensorFromHwcTensor(
                                "image", MakeUint8Image({2, 1}, {1, 2}), 1.0, true),
                            ContainsSubstring("at least three channels"));
    }

    SECTION("Scales that do not fit float32 are rejected")
    {
        const infer::STensorBuffer image = MakeUint8Image({1, 1}, {255});
        const double float_max = static_cast<double>(std::numeric_limits<float>::max());
        for (const double invalid : {std::numeric_limits<double>::quiet_NaN(),
                                     std::numeric_limits<double>::infinity(), 2.0 * float_max})
        {
            REQUIRE_THROWS_WITH(
                infer::MakeNchwFloat32TensorFromHwcTensor("image", image, invalid, false),
                ContainsSubstring("finite and representable as float32"));
        }

        // 255 * scale overflows float32 for uint8 input only.
        const double large_scale = float_max / 100.0;
        REQUIRE_THROWS_WITH(
            infer::MakeNchwFloat32TensorFromHwcTensor("image", image, large_scale, false),
            ContainsSubstring("Scaled uint8 image samples must fit float32"));
        const std::vector<float> one{1.0F};
        const infer::STensorBuffer float_image = infer::MakeTensorBuffer<float>("hwc", {1, 1}, one);
        REQUIRE_NOTHROW(
            infer::MakeNchwFloat32TensorFromHwcTensor("image", float_image, large_scale, false));
    }
}

TEST_CASE("task_adapters_normalize_log_fixed_bounds", "[inference][task_adapters]")
{
    SECTION("Bounds map to zero and one, and values outside them are clamped")
    {
        REQUIRE_THAT(infer::NormalizeLogFixedBounds(1e2, 1e2, 1e7, 0.85), WithinULP(0.0, 0));
        REQUIRE_THAT(infer::NormalizeLogFixedBounds(1e7, 1e2, 1e7, 0.85), WithinULP(1.0, 0));
        REQUIRE_THAT(infer::NormalizeLogFixedBounds(1.0, 1e2, 1e7, 0.85), WithinULP(0.0, 0));
        REQUIRE_THAT(infer::NormalizeLogFixedBounds(1e9, 1e2, 1e7, 0.85), WithinULP(1.0, 0));
    }

    SECTION("An interior value follows the gamma-shaped logarithm")
    {
        // (log10(161.915) - 2) / 5 = 0.0418574 and 0.0418574^0.85 = 0.067376.
        REQUIRE(infer::NormalizeLogFixedBounds(161.915, 1e2, 1e7, 0.85) ==
                Catch::Approx(0.067376).margin(1e-6));
    }

    SECTION("Adjacent bounds keep their interval")
    {
        const double close_min = 1e200;
        const double close_max = std::nextafter(close_min, std::numeric_limits<double>::infinity());
        REQUIRE_THAT(infer::NormalizeLogFixedBounds(close_min, close_min, close_max, 0.85),
                     WithinULP(0.0, 0));
        REQUIRE_THAT(infer::NormalizeLogFixedBounds(close_max, close_min, close_max, 0.85),
                     WithinULP(1.0, 0));
    }

    SECTION("Invalid arguments are rejected")
    {
        REQUIRE_THROWS_AS(infer::NormalizeLogFixedBounds(0, 1, 10, 1), std::invalid_argument);
        REQUIRE_THROWS_AS(infer::NormalizeLogFixedBounds(-1, 1, 10, 1), std::invalid_argument);
        REQUIRE_THROWS_AS(infer::NormalizeLogFixedBounds(1, 0, 10, 1), std::invalid_argument);
        REQUIRE_THROWS_AS(infer::NormalizeLogFixedBounds(1, 10, 10, 1), std::invalid_argument);
        REQUIRE_THROWS_AS(infer::NormalizeLogFixedBounds(1, 10, 1, 1), std::invalid_argument);
        REQUIRE_THROWS_AS(infer::NormalizeLogFixedBounds(1, 1, 10, 0), std::invalid_argument);
        REQUIRE_THROWS_AS(infer::NormalizeLogFixedBounds(1, 1, 10, -1), std::invalid_argument);

        // Every argument is an external numeric boundary, including the exponent.
        for (const double invalid :
             {std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::infinity(),
              -std::numeric_limits<double>::infinity()})
        {
            REQUIRE_THROWS_AS(infer::NormalizeLogFixedBounds(invalid, 1, 10, 1),
                              std::invalid_argument);
            REQUIRE_THROWS_AS(infer::NormalizeLogFixedBounds(1, invalid, 10, 1),
                              std::invalid_argument);
            REQUIRE_THROWS_AS(infer::NormalizeLogFixedBounds(1, 1, invalid, 1),
                              std::invalid_argument);
            REQUIRE_THROWS_AS(infer::NormalizeLogFixedBounds(1, 1, 10, invalid),
                              std::invalid_argument);
        }
    }
}

TEST_CASE("task_adapters_decode_feature_rows_on_configured_axis", "[inference][task_adapters]")
{
    infer::SFeatureRowSchema schema;
    schema.attribute_axis = 1;
    schema.x_index = 0;
    schema.y_index = 1;
    schema.score_index = 2;

    const infer::SFloatTensor output{
        "features", {1, 3, 2}, {10.0F, 20.0F, 11.0F, 21.0F, 0.5F, 0.75F}};
    const std::vector<infer::SFeature2D> features = infer::DecodeFeatureRows(output, schema);

    REQUIRE(features.size() == 2);
    REQUIRE(features[0].position.x == Catch::Approx(10.0F));
    REQUIRE(features[0].position.y == Catch::Approx(11.0F));
    REQUIRE(features[0].score == Catch::Approx(0.5F));
    REQUIRE(features[1].position.x == Catch::Approx(20.0F));
    REQUIRE(features[1].position.y == Catch::Approx(21.0F));
    REQUIRE(features[1].score == Catch::Approx(0.75F));

    schema.attribute_axis = -1;
    schema.score_index = -1;
    const std::vector<infer::SFeature2D> unscored = infer::DecodeFeatureRows(
        infer::SFloatTensor{"features", {2, 2}, {1.0F, 2.0F, 3.0F, 4.0F}}, schema);
    REQUIRE(unscored.size() == 2);
    REQUIRE(unscored[1].position.x == Catch::Approx(3.0F));
    REQUIRE(unscored[1].position.y == Catch::Approx(4.0F));
    REQUIRE(unscored[1].score == Catch::Approx(1.0F));
}

TEST_CASE("task_adapters_validate_feature_row_contracts", "[inference][task_adapters]")
{
    infer::SFeatureRowSchema schema;
    schema.x_index = 0;
    schema.y_index = 1;

    REQUIRE_THROWS_WITH(
        infer::DecodeFeatureRows(infer::SFloatTensor{"bad", {2, 2}, {1.0F, 2.0F}}, schema),
        ContainsSubstring("value count"));

    schema.attribute_axis = 2;
    REQUIRE_THROWS_WITH(
        infer::DecodeFeatureRows(infer::SFloatTensor{"bad", {1, 2}, {1.0F, 2.0F}}, schema),
        ContainsSubstring("attribute axis"));

    schema.attribute_axis = -1;
    schema.y_index = 2;
    REQUIRE_THROWS_WITH(
        infer::DecodeFeatureRows(infer::SFloatTensor{"bad", {1, 2}, {1.0F, 2.0F}}, schema),
        ContainsSubstring("schema index"));

    const infer::SFloatTensor output{"features", {1, 3}, {1.0F, 2.0F, 3.0F}};
    schema.x_index = 0;
    schema.y_index = 0;
    schema.score_index = -1;
    REQUIRE_THROWS_WITH(infer::DecodeFeatureRows(output, schema),
                        ContainsSubstring("Feature schema fields must not overlap"));
    schema.y_index = 1;
    schema.score_index = 1;
    REQUIRE_THROWS_WITH(infer::DecodeFeatureRows(output, schema),
                        ContainsSubstring("Feature schema fields must not overlap"));
    schema.score_index = 0;
    REQUIRE_THROWS_WITH(infer::DecodeFeatureRows(output, schema),
                        ContainsSubstring("Feature schema fields must not overlap"));
}

TEST_CASE("task_adapters_decode_center_size_detections", "[inference][task_adapters]")
{
    infer::SDetectionRowSchema schema;
    schema.attribute_axis = -1;
    schema.box_encoding = infer::EBoundingBoxEncoding::center_xywh;
    schema.box_coordinate_0_index = 0;
    schema.box_coordinate_1_index = 1;
    schema.box_coordinate_2_index = 2;
    schema.box_coordinate_3_index = 3;
    schema.objectness_index = 4;
    schema.first_class_score_index = 5;
    schema.class_score_count = 2;

    const infer::SFloatTensor output{"detections",
                                     {1, 3, 7},
                                     {
                                         10.0F, 20.0F, 30.0F, 40.0F, 0.9F, 0.1F, 0.8F,
                                         1.0F,  2.0F,  3.0F,  4.0F,  0.5F, 0.9F, 0.1F,
                                         7.0F,  8.0F,  9.0F,  10.0F, 0.8F, 0.7F, 0.1F,
                                     }};
    const std::vector<infer::SDetection2D> detections =
        infer::DecodeDetectionRows(output, schema, 0.5F, 2);

    REQUIRE(detections.size() == 2);
    REQUIRE(detections[0].bounds.center.x == Catch::Approx(10.0F));
    REQUIRE(detections[0].bounds.size.width == Catch::Approx(30.0F));
    REQUIRE(detections[0].classification.score == Catch::Approx(0.72F));
    REQUIRE(detections[0].classification.class_id == 1);
    REQUIRE(detections[1].bounds.center.x == Catch::Approx(7.0F));
    REQUIRE(detections[1].classification.score == Catch::Approx(0.56F));
    REQUIRE(detections[1].classification.class_id == 0);
}

TEST_CASE("task_adapters_decode_corner_detections_without_objectness", "[inference][task_adapters]")
{
    infer::SDetectionRowSchema schema;
    schema.box_encoding = infer::EBoundingBoxEncoding::corners_xyxy;
    schema.box_coordinate_0_index = 0;
    schema.box_coordinate_1_index = 1;
    schema.box_coordinate_2_index = 2;
    schema.box_coordinate_3_index = 3;
    schema.objectness_index = -1;
    schema.first_class_score_index = 4;
    schema.class_score_count = 2;

    const std::vector<infer::SDetection2D> detections = infer::DecodeDetectionRows(
        infer::SFloatTensor{"detections", {1, 6}, {2.0F, 4.0F, 8.0F, 10.0F, 0.6F, 0.4F}}, schema,
        0.6F, 0);

    REQUIRE(detections.size() == 1);
    REQUIRE(detections[0].bounds.center.x == Catch::Approx(5.0F));
    REQUIRE(detections[0].bounds.center.y == Catch::Approx(7.0F));
    REQUIRE(detections[0].classification.score == Catch::Approx(0.6F));
    REQUIRE(detections[0].classification.class_id == 0);
}

TEST_CASE("task_adapters_limit_stable_channel_first_detections", "[inference][task_adapters]")
{
    const infer::SDetectionRowSchema schema{.attribute_axis = 1,
                                            .box_encoding =
                                                infer::EBoundingBoxEncoding::center_xywh,
                                            .box_coordinate_0_index = 0,
                                            .box_coordinate_1_index = 1,
                                            .box_coordinate_2_index = 2,
                                            .box_coordinate_3_index = 3,
                                            .objectness_index = -1,
                                            .first_class_score_index = 4,
                                            .class_score_count = 1};
    const infer::SFloatTensor output{"detections",
                                     {1, 5, 3},
                                     {4.0F, 8.0F, 12.0F, 4.0F, 4.0F, 4.0F, 2.0F, 2.0F, 2.0F, 2.0F,
                                      2.0F, 2.0F, 0.75F, 0.9F, 0.9F}};
    const auto detections = infer::DecodeDetectionRows(output, schema, 0.5F, 2U);
    REQUIRE(detections.size() == 2U);
    REQUIRE_THAT(detections[0].bounds.center.x, WithinULP(8.0F, 0));
    REQUIRE_THAT(detections[1].bounds.center.x, WithinULP(12.0F, 0));
}

TEST_CASE("task_adapters_validate_detection_contracts", "[inference][task_adapters]")
{
    infer::SDetectionRowSchema schema;
    schema.attribute_axis = -1;
    schema.box_encoding = infer::EBoundingBoxEncoding::center_xywh;
    schema.box_coordinate_0_index = 0;
    schema.box_coordinate_1_index = 1;
    schema.box_coordinate_2_index = 2;
    schema.box_coordinate_3_index = 3;
    schema.objectness_index = 4;
    schema.first_class_score_index = 5;
    schema.class_score_count = 1;

    const infer::SFloatTensor output{"detections", {1, 6}, {1.0F, 2.0F, 3.0F, 4.0F, 0.8F, 0.9F}};
    REQUIRE_THROWS_WITH(
        infer::DecodeDetectionRows(output, schema, std::numeric_limits<float>::quiet_NaN(), 0),
        ContainsSubstring("finite"));

    schema.class_score_count = 0;
    REQUIRE_THROWS_WITH(infer::DecodeDetectionRows(output, schema, 0.1F, 0),
                        ContainsSubstring("class score"));

    schema.class_score_count = 1;
    schema.first_class_score_index = 4;
    REQUIRE_THROWS_WITH(infer::DecodeDetectionRows(output, schema, 0.1F, 0),
                        ContainsSubstring("overlap"));

    schema.first_class_score_index = 5;
    const infer::SFloatTensor invalid_filtered_box{
        "detections", {1, 6}, {1.0F, 2.0F, -3.0F, 4.0F, 0.1F, 0.1F}};
    REQUIRE_THROWS_WITH(infer::DecodeDetectionRows(invalid_filtered_box, schema, 0.5F, 0),
                        ContainsSubstring("non-negative"));
}

TEST_CASE("wrapper_adapters_serialize_generic_detection_rows",
          "[inference][task_adapters][wrapper]")
{
    infer::SDetectionRowSchema schema;
    schema.objectness_index = 4;
    schema.first_class_score_index = 5;
    schema.class_score_count = 2;

    const Eigen::MatrixXd detections = infer::DecodeDetectionRowsMatrix(
        infer::SFloatTensor{"detections", {1, 7}, {10.0F, 20.0F, 30.0F, 40.0F, 0.5F, 0.2F, 0.8F}},
        schema, 0.1, 0);

    REQUIRE(detections.rows() == 1);
    REQUIRE(detections.cols() == 6);
    REQUIRE(detections(0, 0) == Catch::Approx(10.0));
    REQUIRE(detections(0, 1) == Catch::Approx(20.0));
    REQUIRE(detections(0, 2) == Catch::Approx(30.0));
    REQUIRE(detections(0, 3) == Catch::Approx(40.0));
    REQUIRE(detections(0, 4) == Catch::Approx(0.4));
    REQUIRE(detections(0, 5) == Catch::Approx(1.0));
}

TEST_CASE("wrapper_adapters_serialize_generic_feature_rows", "[inference][task_adapters][wrapper]")
{
    infer::SFeatureRowSchema schema;
    schema.attribute_axis = 1;
    schema.score_index = 2;

    const Eigen::MatrixXd features = infer::DecodeFeatureRowsMatrix(
        infer::SFloatTensor{"features", {1, 3, 2},
                            {10.0F, 20.0F, 11.0F, 21.0F, 0.5F, 0.75F}},
        schema);

    REQUIRE(features.rows() == 2);
    REQUIRE(features.cols() == 3);
    REQUIRE(features(0, 0) == Catch::Approx(10.0));
    REQUIRE(features(0, 1) == Catch::Approx(11.0));
    REQUIRE(features(0, 2) == Catch::Approx(0.5));
    REQUIRE(features(1, 0) == Catch::Approx(20.0));
    REQUIRE(features(1, 1) == Catch::Approx(21.0));
    REQUIRE(features(1, 2) == Catch::Approx(0.75));
}

TEST_CASE("wrapper_adapters_round_trip_typed_vectors", "[inference][task_adapters][wrapper]")
{
    Eigen::VectorXd shape(2);
    shape << 1.0, 3.0;

    SECTION("Each maker tags its dtype and each reader returns the exact values")
    {
        // Values chosen so that a detour through float32 or double would change them.
        Eigen::Matrix<int64_t, Eigen::Dynamic, 1> int64_values(3);
        int64_values << 9007199254740993LL, -7, std::numeric_limits<int64_t>::max();
        const infer::STensorBuffer int64_tensor =
            infer::MakeTensorFromInt64Vector("matches0", int64_values, shape);
        REQUIRE(infer::GetTensorName(int64_tensor) == "matches0");
        REQUIRE(infer::GetTensorDtypeName(int64_tensor) == "int64");
        REQUIRE(infer::GetTensorValuesInt64Vector(int64_tensor) == int64_values);

        Eigen::Matrix<int32_t, Eigen::Dynamic, 1> int32_values(3);
        int32_values << 16777217, -1, std::numeric_limits<int32_t>::min();
        const infer::STensorBuffer int32_tensor =
            infer::MakeTensorFromInt32Vector("ids", int32_values, shape);
        REQUIRE(infer::GetTensorDtypeName(int32_tensor) == "int32");
        REQUIRE(infer::GetTensorValuesInt32Vector(int32_tensor) == int32_values);

        Eigen::Matrix<uint8_t, Eigen::Dynamic, 1> uint8_values(3);
        uint8_values << 0, 7, 255;
        const infer::STensorBuffer uint8_tensor =
            infer::MakeTensorFromUint8Vector("mask", uint8_values, shape);
        REQUIRE(infer::GetTensorDtypeName(uint8_tensor) == "uint8");
        REQUIRE(infer::GetTensorValuesUint8Vector(uint8_tensor) == uint8_values);

        Eigen::Matrix<float, Eigen::Dynamic, 1> float_values(3);
        float_values << 16777216.0F, -0.5F, std::numeric_limits<float>::min();
        const infer::STensorBuffer float_tensor =
            infer::MakeTensorFromFloat32Vector("scores", float_values, shape);
        REQUIRE(infer::GetTensorDtypeName(float_tensor) == "float32");
        REQUIRE(infer::GetTensorValuesFloat32Vector(float_tensor) == float_values);
        REQUIRE(infer::GetTensorShapeInt64Vector(float_tensor) ==
                Eigen::Matrix<int64_t, Eigen::Dynamic, 1>{{1}, {3}});

        const infer::SFloatTensor float_copy = infer::MakeFloatTensorFromTensor(float_tensor);
        REQUIRE(float_copy.name == "scores");
        REQUIRE(float_copy.shape == std::vector<int64_t>{1, 3});
        REQUIRE(float_copy.values ==
                std::vector<float>(float_values.data(), float_values.data() + float_values.size()));
    }

    SECTION("Shapes keep int64 precision beyond the exact double range")
    {
        infer::STensorBuffer large_shape;
        large_shape.descriptor.shape = {9007199254740993LL};
        REQUIRE(infer::GetTensorShapeInt64Vector(large_shape)(0) == 9007199254740993LL);
    }

    SECTION("Readers never convert and makers check the shape")
    {
        Eigen::Matrix<int64_t, Eigen::Dynamic, 1> int64_values(3);
        int64_values << 1, 2, 3;
        const infer::STensorBuffer int64_tensor =
            infer::MakeTensorFromInt64Vector("matches0", int64_values, shape);
        REQUIRE_THROWS_WITH(infer::GetTensorValuesFloat32Vector(int64_tensor),
                            ContainsSubstring("'matches0' holds int64 values; requested float32"));
        REQUIRE_THROWS_WITH(infer::MakeFloatTensorFromTensor(int64_tensor),
                            ContainsSubstring("holds int64 values"));
        REQUIRE_THROWS_AS(infer::GetTensorValuesInt32Vector(int64_tensor), std::invalid_argument);

        Eigen::VectorXd wrong_shape(1);
        wrong_shape << 4.0;
        REQUIRE_THROWS_WITH(infer::MakeTensorFromInt64Vector("matches0", int64_values, wrong_shape),
                            ContainsSubstring("has 3 values; shape [4] needs 4"));
        wrong_shape << -3.0;
        REQUIRE_THROWS_WITH(infer::MakeTensorFromInt64Vector("matches0", int64_values, wrong_shape),
                            ContainsSubstring("non-negative"));
    }
}
