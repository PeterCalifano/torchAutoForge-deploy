/** @file report_wrapper_adapters.h
 * @brief JSON-text access to CReport for the Python and MATLAB wrappers.
 * @details Part of the optional inference_output component. The wrappers cannot pass
 * SJsonValue, so every structured argument crosses as JSON text.
 */

#pragma once

#include <string>
#include <utils/inference_output/inference_output.h>

namespace ptafdeploy::inference
{
    /** @brief Reserve a report directory using the native output policy.
     * @param output Destination directory.
     * @param input Input file or directory to protect.
     */
    void PrepareReportOutput(const std::string& output, const std::string& input);

    /** @brief Own a native report and accept structured arguments as JSON text. */
    class CJsonReport
    {
      public:
        /** @brief Create the initial incomplete report in a reserved directory.
         * @param root Existing empty directory.
         * @param metadata_json Application metadata as a JSON object.
         */
        CJsonReport(const std::string& root, const std::string& metadata_json);

        /** @brief Replace the application metadata for subsequent publications.
         * @param metadata_json Application metadata as a JSON object.
         */
        void setMetadataJson(const std::string& metadata_json);

        /** @brief Append a completed frame.
         * @param index Next consecutive zero-based index.
         * @param source Source identity.
         * @param inference_ms Finite nonnegative duration in milliseconds.
         * @param fields_json Application fields as a JSON object.
         */
        void appendFrame(size_t index, const std::string& source, double inference_ms,
                         const std::string& fields_json);

        /** @brief Publish the committed frames.
         * @param complete Whether all selected frames completed.
         * @param error_json JSON error value. Use "null" to omit the error.
         */
        void publish(bool complete, const std::string& error_json);

      private:
        utils::inference_output::CReport report_;
    };
} // namespace ptafdeploy::inference
