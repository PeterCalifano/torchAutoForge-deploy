//*************************************************************************
// Wrapper interface of the optional inference_output component. CMake adds
// this file only when autoforge_deploy_ENABLE_INFERENCE_OUTPUT is ON.
//*************************************************************************

namespace ptafdeploy
{
namespace inference
{

#include <utils/inference_output/report_wrapper_adapters.h>

enum class EReportStage
{
    model_load,
    metadata,
    output_directory,
    decode,
    preprocessing,
    inference,
    decoding_output,
    overlay,
    report
};

void PrepareReportOutput(string output, string input);
string ReportStageName(ptafdeploy::inference::EReportStage stage);

class CJsonReport
{
    CJsonReport(string root, string metadata_json);
    void setMetadataJson(string metadata_json);
    void appendFrame(size_t index, string source, double inference_ms, string fields_json);
    void publish(bool complete, string error_json);
};

} // namespace inference
} // namespace ptafdeploy
