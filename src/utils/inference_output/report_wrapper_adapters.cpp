/** @file report_wrapper_adapters.cpp
 * @brief JSON-text access to CReport for the Python and MATLAB wrappers.
 */

#include "report_wrapper_adapters.h"
#include <stdexcept>
#include <utility>

namespace ptafdeploy::inference
{
    namespace
    {
        namespace inference_output = utils::inference_output;

        inference_output::SJsonValue::Object ParseObject(const std::string& text)
        {
            auto json = inference_output::ParseJson(text);
            if (auto* object = std::get_if<inference_output::SJsonValue::Object>(&json.value))
            {
                return std::move(*object);
            }
            throw std::invalid_argument("Report metadata and frame fields must be a JSON object");
        }
    } // namespace

    void PrepareReportOutput(const std::string& output, const std::string& input)
    {
        inference_output::PrepareOutput(output, input);
    }

    CJsonReport::CJsonReport(const std::string& root, const std::string& metadata_json)
        : report_(root, {1, ParseObject(metadata_json)})
    {
    }

    void CJsonReport::setMetadataJson(const std::string& metadata_json)
    {
        report_.metadata.fields = ParseObject(metadata_json);
    }

    void CJsonReport::appendFrame(const size_t index, const std::string& source,
                                  const double inference_ms, const std::string& fields_json)
    {
        report_.Append({index, source, inference_ms, ParseObject(fields_json)});
    }

    void CJsonReport::publish(const bool complete, const std::string& error_json)
    {
        report_.Publish(complete, inference_output::ParseJson(error_json));
    }
} // namespace ptafdeploy::inference
