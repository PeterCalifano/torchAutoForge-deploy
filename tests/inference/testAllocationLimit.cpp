/**
 * @file testAllocationLimit.cpp
 * @brief Allocation limit for one native buffer request: boundaries and owned output buffers.
 */

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>
#include <inference/inference_common.h>

#include <cstdint>
#include <limits>

namespace
{
    namespace inference = ptafdeploy::inference;
    using Catch::Matchers::ContainsSubstring;
} // namespace

TEST_CASE("Allocation limits refuse larger requests and accept the boundary",
          "[inference][allocation_limit]")
{
    constexpr std::uint64_t kMaxBytes = std::numeric_limits<std::uint64_t>::max();

    REQUIRE_NOTHROW(inference::CheckAllocationRequest(16, 16, "boundary request"));
    REQUIRE_NOTHROW(inference::CheckAllocationRequest(0, 1, "empty request"));
    REQUIRE_NOTHROW(inference::CheckAllocationRequest(kMaxBytes, 0, "no limit"));
    REQUIRE_NOTHROW(inference::CheckAllocationRequest(kMaxBytes, kMaxBytes, "full range"));
    REQUIRE_THROWS_WITH(inference::CheckAllocationRequest(17, 16, "limited request"),
                        ContainsSubstring("limited request") &&
                            ContainsSubstring("requested_bytes=17") &&
                            ContainsSubstring("max_allocation_bytes=16"));
}

TEST_CASE("Owned tensor buffers are refused above the limit before allocation",
          "[inference][allocation_limit]")
{
    // Four float32 values need 16 bytes; five need 20.
    const inference::STensorDescriptor four{
        "values", inference::ETensorElementType::float32, {4}, inference::EMemoryLocation::host};
    const inference::STensorDescriptor five{
        "values", inference::ETensorElementType::float32, {5}, inference::EMemoryLocation::host};

    REQUIRE(inference::MakeOwnedTensorBuffer(four, 16).bytes() == 16U);
    REQUIRE(inference::MakeOwnedTensorBuffer(five, 0).bytes() == 20U);
    REQUIRE_THROWS_WITH(inference::MakeOwnedTensorBuffer(five, 16),
                        ContainsSubstring("owned tensor buffer") &&
                            ContainsSubstring("requested_bytes=20"));
}
